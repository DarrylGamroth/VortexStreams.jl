# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors

"""Half-open exposure in nanoseconds. Phase 0 starts a pair, 1 ends it and 2 is mixed."""
struct Exposure
    start::Int64
    stop::Int64
    sequence::UInt64
    generation::UInt64
    phase::UInt64
end

"""Classify an ordered candidate pair without skipping gaps or calibration changes."""
function pair_status(a::Exposure, b::Exposure)
    status = @ccall libvortex.vx_pair_status(a::Exposure, b::Exposure)::UInt8
    return (:valid, :invalid_time, :missing, :generation, :mixed, :phase)[Int(status) + 1]
end

"""
    exposure_mean!(dest, exposure, starts, stops, values)

Average held columns of `values` over the exposure. Inputs must share a clock
and generation. Returns false for invalid intervals or incomplete coverage.
Discard the output in that case.
"""
function exposure_mean!(dest::Vector{Float64}, exposure::Exposure, starts::Vector{Int64},
                        stops::Vector{Int64}, values::Matrix{Float32})
    length(starts) == length(stops) == size(values, 2) && length(dest) == size(values, 1) ||
        throw(DimensionMismatch("expected one interval per column"))
    if Base.mightalias(dest, starts) || Base.mightalias(dest, stops) || Base.mightalias(dest, values)
        throw(ArgumentError("overlapping buffers"))
    end
    fill!(dest, 0.0)
    return @ccall libvortex.vx_exposure_mean(exposure::Exposure, starts::Ptr{Int64},
        stops::Ptr{Int64}, length(starts)::Csize_t, values::Ptr{Float32},
        length(dest)::Csize_t, dest::Ptr{Float64})::Bool
end

mutable struct BatchReader{T,N,I}
    handle::Handle
    const index::I
    const dims::NTuple{N,Int}
    const rows::Vector{Csize_t}
end

Base.eltype(::BatchReader{T}) where {T} = T
Base.size(reader::BatchReader) = reader.dims
Base.deepcopy_internal(::BatchReader, ::IdDict) = throw(ArgumentError("cannot copy a batch reader"))

"""
    batches(f, index, column; capacity, region = nothing)

Plan indexed reads of sealed rows with a fixed layout. Pass a tuple of
one-based unit ranges in logical axis order to crop each tensor.
A short final file is planned separately when already sealed. Reopen the
batch reader if a refresh adds a short file.
`size(reader)` includes the maximum batch length on its last axis.
"""
function batches(f, index::TimeIndex, column::Symbol; capacity::Int, region = nothing)
    check_index(index)
    capacity > 0 || throw(ArgumentError("expected positive batch capacity"))
    schema = Tables.schema(index.feed)
    pos = findfirst(==(column), schema.names)
    isnothing(pos) && throw(ArgumentError("unknown column"))
    T, dims, _ = projection_layout(schema.types[pos], 0)
    shape = Base.front(dims)
    axes = isnothing(region) ? map(Base.OneTo, shape) : region
    axes isa Tuple && length(axes) == length(shape) || throw(DimensionMismatch("tensor rank"))
    bounds = Csize_t[]
    for (axis, n) in zip(axes, shape)
        axis isa AbstractUnitRange{<:Integer} && 1 <= first(axis) <= last(axis) <= n ||
            throw(ArgumentError("invalid region"))
        push!(bounds, first(axis) - 1, last(axis))
    end
    output = (map(length, axes)..., capacity)
    name = String(column)
    handle = GC.@preserve name checked(index.err, @ccall libvortex.vx_batch_open(
        index.handle::Handle, index.session::Handle, View(name)::View, bounds::Ptr{Csize_t},
        length(axes)::Csize_t, capacity::Csize_t, index.err::ErrorRef)::Handle)
    try
        reader = BatchReader{T,length(output),typeof(index)}(
            handle, index, output, zeros(Csize_t, capacity))
        try
            return f(reader)
        finally
            reader.handle = C_NULL
        end
    finally
        @ccall libvortex.vx_batch_free(handle::Handle)::Cvoid
    end
end

"""Gather one-based accepted rows, preserving duplicates and order. Discard output on error."""
function readrows!(dest::Array{T,N}, reader::BatchReader{T,N},
                   rows::AbstractVector{<:Integer}) where {T,N}
    size(dest) == (Base.front(reader.dims)..., length(rows)) ||
        throw(DimensionMismatch("batch size"))
    return read_batch_prefix!(dest, reader, rows)
end

# DiskArrays keeps a full-capacity scratch buffer for short final chunks.
function read_batch_prefix!(dest::Array{T,N}, reader::BatchReader{T,N},
                            rows::AbstractVector{<:Integer}) where {T,N}
    index = reader.index
    check_index(index)
    reader.handle == C_NULL && throw(ArgumentError("inactive batch reader"))
    Base.front(size(dest)) == Base.front(reader.dims) &&
        length(rows) <= min(size(dest, N), length(reader.rows)) ||
        throw(DimensionMismatch("batch size"))
    isempty(rows) && return dest
    Base.mightalias(dest, reader.rows) && throw(ArgumentError("overlapping buffers"))
    for (i, row) in enumerate(rows)
        1 <= row <= length(index) || throw(BoundsError(index, row))
        reader.rows[i] = row - 1
    end
    bytes = sizeof(T) * prod(Base.front(reader.dims)) * length(rows)
    checked(index.err, @ccall libvortex.vx_batch_read(
        reader.handle::Handle, index.handle::Handle, reader.rows::Ptr{Csize_t},
        length(rows)::Csize_t, dest::Ptr{Cvoid}, bytes::Csize_t, index.err::ErrorRef)::Cint)
    return dest
end

"""Prepare a reusable pinned staging buffer for indexed reads into a CuArray."""
function gpu_batches end

struct FeedCatalog{F}
    clock_id::UInt64
    feeds::F
end

"""Discover feeds on mounted volumes. Reject duplicate names and incompatible clocks."""
function catalog(volumes::Dataset...)
    isempty(volumes) && throw(ArgumentError("no volumes"))
    paths = [View(d.path) for d in volumes]
    clock = Ref{UInt64}()
    return with_session() do session, err
        dtype = GC.@preserve volumes checked(err, @ccall libvortex.vx_catalog_schema(
            session::Handle, paths::Ptr{View}, length(paths)::Csize_t,
            clock::Ref{UInt64}, err::ErrorRef)::Handle)
        schemas = fieldtypes(julia_type(dtype; raw_timestamps = true))
        return FeedCatalog(clock[], merge(map(feed_handles, volumes, schemas)...))
    end
end

mutable struct Archive
    handle::Handle
    const task::Task
    const err::Base.RefValue{Handle}
    const free::Base.RefValue{NTuple{2,UInt64}}
end

Base.deepcopy_internal(::Archive, ::IdDict) = throw(ArgumentError("cannot copy an archive"))

"""
    archive(f, source::Feed, destination::Dataset; capacity, keep = nothing, reserve_bytes = 0)

Open a verified local replica on a dedicated dataset with the same clock.
Call `poll!` on a separate worker until finished. Capacity counts all session
blocks. Explicit `keep ≥ 2` authorizes replacing older source files with links
to verified replicas. Both directories must stay in place.
"""
function archive(f, source::Feed, destination::Dataset; capacity::Integer,
                 keep::Union{Nothing,Integer} = nothing, reserve_bytes::Integer = 0)
    capacity > 0 && reserve_bytes >= 0 && (isnothing(keep) || keep >= 2) ||
        throw(ArgumentError("invalid archive policy"))
    name = String(source.name)
    return with_session() do session, err
        handle = GC.@preserve source destination name checked(err, @ccall libvortex.vx_archive_open(
            session::Handle, View(source.dataset.path)::View, View(destination.path)::View,
            View(name)::View, capacity::Csize_t, something(keep, 0)::Csize_t,
            reserve_bytes::UInt64, err::ErrorRef)::Handle)
        try
            cursor = Archive(handle, current_task(), err, Ref{NTuple{2,UInt64}}())
            try
                return f(cursor)
            finally
                cursor.handle = C_NULL
            end
        finally
            @ccall libvortex.vx_archive_free(handle::Handle)::Cvoid
        end
    end
end

"""Replicate newly sealed files, returning completion and available bytes on each volume."""
function poll!(cursor::Archive)
    check_index(cursor)
    result = checked(cursor.err, @ccall libvortex.vx_archive_poll(
        cursor.handle::Handle, cursor.free::Ref{NTuple{2,UInt64}}, cursor.err::ErrorRef)::Cint)
    source, destination = cursor.free[]
    return (; finished = !iszero(result), source, destination)
end

const SourceRef = NamedTuple{(:clock, :bytes, :generation, :first, :stop, :calibration, :transform),
                             NTuple{7,UInt64}}

"""Pin a one-based range as seven UInt64 columns, with zero-based half-open stored bounds."""
function provenance(index::TimeIndex, rows::UnitRange{Int}; calibration::Integer, transform::Integer)
    check_index(index)
    1 <= first(rows) <= last(rows) <= length(index) || throw(BoundsError(index, rows))
    data = Ref{NTuple{7,UInt64}}()
    checked(index.err, @ccall libvortex.vx_provenance(
        index.handle::Handle, (first(rows) - 1)::Csize_t, last(rows)::Csize_t,
        calibration::UInt64, transform::UInt64, data::Ref{NTuple{7,UInt64}},
        index.err::ErrorRef)::Cint)
    return SourceRef(data[])
end

"""Validate a stored dependency against a source feed and return its one-based row range."""
function resolve_source(feed::Feed, ref::SourceRef)
    name = String(feed.name)
    with_session() do session, err
        GC.@preserve feed name checked(err, @ccall libvortex.vx_resolve_source(
            session::Handle, View(feed.dataset.path)::View, View(name)::View,
            Tuple(ref)::Ref{NTuple{7,UInt64}}, err::ErrorRef)::Cint)
    end
    return (Int(ref.first) + 1):Int(ref.stop)
end

"""Open scoped, independently refreshable indices for every feed on a common clock."""
function timeindex(f, catalog::FeedCatalog; capacity::Integer)
    return open_indices(f, catalog.feeds, capacity, (;))
end

function open_indices(f, feeds, capacity, indices)
    isempty(feeds) && return f(indices)
    name = first(keys(feeds))
    return timeindex(first(feeds); capacity) do index
        open_indices(f, Base.tail(feeds), capacity, merge(indices, NamedTuple{(name,)}((index,))))
    end
end

"""One-based candidate file range for a half-open time window, without payload I/O."""
function candidate_files(index::TimeIndex, start, stop)
    check_index(index)
    result = Ref{NTuple{2,Csize_t}}()
    checked(index.err, @ccall libvortex.vx_candidate_files(index.handle::Handle,
        nanoseconds(start)::Int64, nanoseconds(stop)::Int64,
        result::Ref{NTuple{2,Csize_t}}, index.err::ErrorRef)::Cint)
    lo, hi = result[]
    return (Int(lo) + 1):Int(hi)
end

candidate_files(indices::NamedTuple, start, stop) =
    map(index -> candidate_files(index, start, stop), indices)
