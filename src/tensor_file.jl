# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors

# The manifest indexes logical acquisition blocks. Verify physical splits on
# each cold open before using their indices with the native reader.
function physical_rows(stream)
    handle = stream.owner.scan
    count = @ccall libvortex.vx_tensor_reader_blocks(
        handle::Handle, C_NULL::Ptr{Csize_t}, 0::Csize_t)::Csize_t
    rows = Vector{Int}(undef, count)
    @ccall libvortex.vx_tensor_reader_blocks(
        handle::Handle, rows::Ptr{Int}, count::Csize_t)::Csize_t
    return rows
end

mutable struct TensorFile{T,N,R,F}
    const dims::NTuple{N,Int}
    const offsets::Vector{Int}
    const starts::Vector{Int}
    const streams::Vector{TensorStream{R}}
    const files::Vector{Int}
    const ages::Vector{UInt}
    const order::Vector{Tuple{Int,Int}}
    const opener::F
    const task::Task
    active::Bool
    busy::Bool
    opens::Int
    reads::Int
    clock::UInt
end

Base.size(a::TensorFile) = a.dims
Base.eltype(::TensorFile{T}) where {T} = T
Base.deepcopy_internal(::TensorFile, ::IdDict) = throw(ArgumentError("cannot copy a cursor"))

function check_file(a)
    a.task === current_task() && a.active || throw(ArgumentError("inactive tensor cursor"))
    a.busy && throw(ArgumentError("recursive tensor read"))
end

recording_file(s, i) = joinpath(s.path, lpad(i - 1, 20, '0') * ".vortex")

"""
    open_tensor(f, path_or_snapshot, column; max_files = 2, max_gather = 4096,
                io_depth = 1, threads = 1, direct_io = true)

Open a task-local tensor cursor for readrows!, readblock! or diskarray.
Files are immutable during the callback. Each cached file retains a native
reader, its registered buffers and the last decoded block. Opening a file
on a cache miss may allocate.
"""
function open_tensor(f, source::Union{AbstractString,Recording}, column::Symbol;
                     max_files::Int = 2, max_gather::Int = 4096,
                     io_depth::Int = 1, threads::Int = 1, direct_io::Bool = true)
    max_files > 0 && max_gather >= 0 || throw(ArgumentError("invalid cursor limits"))
    source isa Recording && source.files == 0 && throw(ArgumentError("no published schema"))
    return with_session() do session, err
        function opener(i)
            path = source isa Recording ? recording_file(source, i) : abspath(source)
            return open_tensor_stream(session, path, column, io_depth, threads, direct_io, err)
        end
        stream = opener(1)
        streams = [stream]
        try
            rows = physical_rows(stream)
            starts = [1]
            if source isa Recording
                starts = findall(r -> iszero(r.offset), source.runs)
                allrows = [Int(r.rows) for r in source.runs]
                length(starts) == source.files || throw(VortexError("invalid file count"))
                rows == view(allrows, 1:(get(starts, 2, length(allrows) + 1) - 1)) ||
                    throw(VortexError("recording block mismatch"))
                rows = allrows
            end
            offsets = zeros(Int, length(rows) + 1)
            for i in eachindex(rows)
                offsets[i + 1] = Base.checked_add(offsets[i], rows[i])
            end
            return with_cursor(f, streams, opener, offsets, starts, min(max_files, length(starts)),
                               max_gather, first(stream.owner.schema.types))
        finally
            foreach(close_tensor_stream, streams)
        end
    end
end

function with_cursor(f, streams::Vector{TensorStream{R}}, opener, offsets, starts, capacity,
                     limit, ::Type{<:Tensor{T,N,S}}) where {R,T,N,S}
    files = zeros(Int, capacity)
    files[1] = 1
    a = TensorFile{T,N + 1,R,typeof(opener)}((S..., last(offsets)), offsets, starts,
        streams, files, zeros(UInt, capacity), Vector{Tuple{Int,Int}}(undef, limit),
        opener, current_task(), true, false, 1, 0, UInt(0))
    try
        return f(a)
    finally
        a.active = false
    end
end

@noinline function cache_miss!(a, file)
    i = length(a.streams) < length(a.files) ? length(a.streams) + 1 : argmin(a.ages)
    if i <= length(a.streams)
        close_tensor_stream(a.streams[i])
        a.files[i] = 0
    end
    stream = a.opener(file)
    try
        stream isa eltype(a.streams) || throw(VortexError("tensor schema changed"))
        rows = physical_rows(stream)
        start = a.starts[file]
        stop = get(a.starts, file + 1, length(a.offsets))
        length(rows) == stop - start &&
            all(j -> rows[j] == a.offsets[start + j] - a.offsets[start + j - 1], eachindex(rows)) ||
            throw(VortexError("recording block mismatch"))
        if i > length(a.streams)
            push!(a.streams, stream)
        else
            a.streams[i] = stream
        end
        a.files[i] = file
        a.opens += 1
    catch
        close_tensor_stream(stream)
        rethrow()
    end
    return i
end

function load_block!(a::TensorFile{T,N,R}, block) where {T,N,R}
    file = searchsortedlast(a.starts, block)
    slot = findfirst(==(file), a.files)
    i = isnothing(slot) ? cache_miss!(a, file) : slot
    a.clock += 1
    a.ages[i] = a.clock
    stream = a.streams[i]
    index = block - a.starts[file] + 1
    n = a.offsets[block + 1] - a.offsets[block]
    if stream.index != index
        stream.index = index - 1
        try
            next_tensor_rows!(stream) == n || throw(VortexError("invalid tensor row count"))
        catch
            a.active = false
            rethrow()
        end
        a.reads += 1
    end
    lease = Lease(stream.owner, stream.owner.epoch)
    return tensor_column(lease, fieldtype(R, 1), first(stream.outputs), n)
end

"""Copy selected samples, keeping request order and duplicates. Arbitrary
gathers use at most max_gather entries. Unit ranges have no gather limit."""
function readrows!(dest, a::TensorFile, rows::AbstractVector{<:Integer})
    spatial = map(Base.OneTo, Base.front(size(a)))
    return readblock!(a, dest, spatial..., rows)
end

function readblock!(a::TensorFile{T,N}, dest::AbstractArray{T,N},
                    ranges::Vararg{AbstractVector{<:Integer},N}) where {T,N}
    check_file(a)
    Base.require_one_based_indexing(dest, ranges...)
    size(dest) == map(length, ranges) || throw(DimensionMismatch("tensor destination"))
    all(map((n, r) -> checkindex(Bool, Base.OneTo(n), r), a.dims, ranges)) ||
        throw(BoundsError(a, ranges))
    isempty(dest) && return dest
    rows = last(ranges)
    spatial = Base.front(ranges)
    gather = !(rows isa AbstractUnitRange)
    gather && length(rows) > length(a.order) && throw(ArgumentError("gather exceeds max_gather"))
    a.busy = true
    try
        if gather
            for i in eachindex(rows)
                a.order[i] = (Int(rows[i]), i)
            end
            sort!(view(a.order, 1:length(rows)); alg = Base.Sort.QuickSort)
        end
        i = 1
        while i <= length(rows)
            row = gather ? a.order[i][1] : Int(rows[i])
            block = searchsortedfirst(a.offsets, row) - 1
            column = load_block!(a, block)
            while i <= length(rows)
                src, dst = gather ? a.order[i] : (Int(rows[i]), i)
                src > a.offsets[block + 1] && break
                sample = column[src - a.offsets[block]]
                copy_sample!(dest, dst, sample, spatial)
                i += 1
            end
        end
        return dest
    finally
        a.busy = false
    end
end

@inline function copy_sample!(out, j, sample::Tensor{T,N,S,A}, ranges) where {T,N,S,A}
    if out isa Array && A == ntuple(identity, N) && ranges isa NTuple{N,AbstractUnitRange} &&
            map(length, ranges) == S
        width = prod(S)
        data = sample.data
        check_live(data.lease)
        GC.@preserve out data unsafe_copyto!(pointer(out, 1 + (j - 1) * width),
            Ptr{T}(data.data) + sizeof(T) * sample.start, width)
    else
        for I in CartesianIndices(map(length, ranges))
            source = ntuple(k -> ranges[k][I[k]], Val(N))
            out[I, j] = sample[source...]
        end
    end
    return nothing
end

"""Wrap an open tensor cursor for read-only indexing. Requires DiskArrays.jl."""
function diskarray end
