# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors

# Experimental local multi-feed API. Time values at the acquisition and
# projection boundaries are signed nanoseconds, stored as native timestamps.
const TimestampNS = Timestamp{:ns,nothing}

struct Dataset
    path::String
end

struct Feed{R}
    dataset::Dataset
    name::Symbol
end

Tables.schema(::Feed{R}) where {R} = Tables.Schema(R)

"""Create an empty local dataset. Set a shared nonzero clock_id only for aligned clocks."""
function create(path::AbstractString; clock_id::Integer = 0)
    root = abspath(path)
    err = ErrorRef(C_NULL)
    GC.@preserve root checked(err, @ccall libvortex.vx_dataset_create(
        View(root)::View, clock_id::UInt64, err::ErrorRef)::Cint)
    return Dataset(root)
end

"""Discover the immutable table schemas, including feeds without published files."""
function tables(dataset::Dataset)
    return with_session() do session, err
        dtype = GC.@preserve dataset checked(err, @ccall libvortex.vx_dataset_schema(
            session::Handle, View(dataset.path)::View, err::ErrorRef)::Handle)
        return feed_handles(dataset, julia_type(dtype; raw_timestamps = true))
    end
end

function feed_handles(dataset, ::Type{R}) where {R}
    names = fieldnames(R)
    return NamedTuple{names}(map(name -> Feed{fieldtype(R, name)}(dataset, name), names))
end

function open_dataset(path::AbstractString)
    dataset = Dataset(abspath(path))
    tables(dataset)
    return dataset
end

Base.getindex(dataset::Dataset, name::Symbol) = tables(dataset)[name]

"""
    clock_id(dataset::Dataset)
    clock_id(feed::Feed)

Read the nonzero clock identifier assigned by Rust. Compare before aligning
feeds from separate datasets. This opens the dataset marker and belongs in setup.
"""
function clock_id(dataset::Dataset)
    Vortex.capabilities().dataset_clock ||
        throw(VortexError("the native provider does not support dataset clock discovery"))
    err = ErrorRef(C_NULL)
    return GC.@preserve dataset checked(err, @ccall libvortex.vx_dataset_clock(
        View(dataset.path)::View, err::ErrorRef)::UInt64)
end

clock_id(feed::Feed) = clock_id(feed.dataset)

function feed_buffer(spec)
    spec in PRIMITIVES && return spec[]
    spec isa Tuple && length(spec) >= 2 && first(spec) in PRIMITIVES ||
        throw(ArgumentError("expected a numeric type or (type, dimensions...)"))
    T, dims = first(spec), Base.tail(spec)
    all(d -> d isa Integer && d > 0, dims) || throw(ArgumentError("invalid shape"))
    return Array{T}(undef, dims..., 0)
end

function feed_example(spec)
    buffer = feed_buffer(spec)
    return buffer isa Vector ? buffer : tensors(buffer)
end

"""
    create_table(dataset, name; columns...)

Declare a feed with an implicit timestamp[ns] column. For example,
`create_table(ds, :camera; frame = UInt64, image = (UInt16, 128, 256))`.
"""
function create_table(dataset::Dataset, name::Symbol; columns...)
    haskey(columns, :timestamp) && throw(ArgumentError("timestamp is implicit"))
    schema = (; timestamp = TimestampNS[], map(feed_example, NamedTuple(columns))...)
    key = String(name)
    with_session() do session, err
        array = table_array(session, schema, err)
        GC.@preserve dataset key checked(err, @ccall libvortex.vx_dataset_table(
            View(dataset.path)::View, View(key)::View, array::Handle, err::ErrorRef)::Cint)
    end
    return dataset[name]
end

function empty_feed_column(name, c::WriteColumn{T,N}) where {T,N}
    name === :timestamp && return TimestampNS[]
    return N == 0 ? T[] : empty_tensors(c)
end

feed_shape(::Type{T}) where {T} = (T, ())
feed_shape(::Type{TimestampNS}) = (Int64, ())
function feed_shape(::Type{<:Tensor{T,N,S,A}}) where {T,N,S,A}
    A == ntuple(identity, N) || throw(ArgumentError("expected column-major tensor axes"))
    return T, S
end

"""
Use `acquire!(writer)` or `write(writer, batch)` with explicit Int64 timestamps.
For fixed encodings, set `live_blocks` to a positive interval to share completed
blocks with local `follow` readers. The default of zero disables sharing.
Use `history_blocks` to retain a bounded number of encoded blocks in shared
memory. Readers automatically fall back to the pinned files after eviction.
"""
function record(f, feed::Feed{R}; kwargs...) where {R}
    any(k -> haskey(kwargs, k), (:clock_id, :epoch, :ticks_per_second)) &&
        throw(ArgumentError("feed timestamps use the dataset clock"))
    path = joinpath(feed.dataset.path, String(feed.name))
    return record_impl(f, path, feed_examples(feed), true; kwargs...)
end

function feed_examples(::Feed{R}) where {R}
    examples = map(fieldtypes(R)) do field
        T, shape = feed_shape(field)
        Array{T}(undef, shape..., 0)
    end
    return NamedTuple{fieldnames(R)}(examples)
end

recording_capacity(feed::Feed; kwargs...) =
    plan_recording(feed_examples(feed), true; kwargs...)

mutable struct Timeline{F}
    handle::Handle
    const feed::F
    const session::Handle
    const task::Task
    const err::Base.RefValue{Handle}
    const info::Vector{Int}
    const scratch::Vector{Int}
end

Base.deepcopy_internal(::Timeline, ::IdDict) = throw(ArgumentError("cannot copy a time index"))
Base.length(index::Timeline) = index.info[1]
finished(index::Timeline) = !iszero(index.info[3])

function check_index(index)
    index isa TimeIndex && index.visiting &&
        throw(ArgumentError("cannot reenter a time index during a reduction"))
    index.task === current_task() && index.handle != C_NULL ||
        throw(ArgumentError("inactive or cross-task feed index"))
end

"""Index only timestamp columns of sealed files. All windows expire on callback exit."""
function timeline(f, feed::Feed)
    return with_session() do session, err
        name = String(feed.name)
        handle = GC.@preserve feed name checked(err, @ccall libvortex.vx_timeline_open(
            session::Handle, View(feed.dataset.path)::View, View(name)::View,
            err::ErrorRef)::Handle)
        try
            index = Timeline(handle, feed, session, current_task(), err, zeros(Int, 3), zeros(Int, 5))
            try
                update_info!(index, C_NULL)
                return f(index)
            finally
                index.handle = C_NULL
            end
        finally
            @ccall libvortex.vx_timeline_free(handle::Handle)::Cvoid
        end
    end
end

function update_info!(index, session)
    check_index(index)
    checked(index.err, @ccall libvortex.vx_timeline_info(
        index.handle::Handle, session::Handle, index.info::Ptr{Int}, index.err::ErrorRef)::Cint)
    return index
end

"""Extend a live time index through the latest complete file seal."""
refresh!(index::Timeline) = update_info!(index, index.session)

abstract type AbstractRecordingWindow <: Vortex.AbstractScanSource end

struct FeedWindow{I} <: AbstractRecordingWindow
    index::I
    rows::UnitRange{Int}
    blocks::UnitRange{Int}
end

Base.length(w::FeedWindow) = length(w.rows)
function window(index::Timeline)
    check_index(index)
    return FeedWindow(index, 1:length(index), 1:index.info[2])
end
const TimeBound = Union{Integer,TimestampNS,Dates.Period}

nanoseconds(t::Integer) = Int64(t)
nanoseconds(t::TimestampNS) = t.ticks
nanoseconds(t::Dates.Period) = Dates.value(convert(Dates.Nanosecond, t))

function time_window(index, start, stop, event, before, after)
    check_index(index)
    buf = index.scratch
    checked(index.err, @ccall libvortex.vx_timeline_window(
        index.handle::Handle, start::Int64, stop::Int64, event::Bool, before::UInt64,
        after::UInt64, buf::Ptr{Int}, index.err::ErrorRef)::Cint)
    return FeedWindow(index, (buf[1] + 1):buf[2], (buf[3] + 1):buf[4])
end

"""Lazy half-open timestamp window [start, stop)."""
window(index::Timeline, start, stop) =
    time_window(index, nanoseconds(start), nanoseconds(stop), false, 0, 0)

"""Lazy event-aligned window [event - before, event + after)."""
function window(index::Timeline, event; before, after)
    lo, hi = nanoseconds(before), nanoseconds(after)
    lo >= 0 && hi >= 0 || throw(ArgumentError("negative event window"))
    return time_window(index, nanoseconds(event), 0, true, lo, hi)
end

function block_info(index, block)
    check_index(index)
    buf = index.scratch
    checked(index.err, @ccall libvortex.vx_timeline_block(
        index.handle::Handle, (block - 1)::Csize_t, buf::Ptr{Int}, index.err::ErrorRef)::Cint)
    return (; file = buf[1] + 1, block = buf[2], start = buf[3], offset = buf[4], rows = buf[5])
end

function feed_path(feed, file)
    dir = joinpath(feed.dataset.path, String(feed.name), "data")
    return joinpath(dir, lpad(file - 1, 20, '0') * ".vortex")
end

"""Write one-based right row numbers for a temporal join. Zero denotes an unmatched row."""
function asofjoin!(dest::Vector{Int}, left::FeedWindow, right::Timeline;
                   direction::Symbol = :previous, tolerance = nothing)
    check_index(left.index)
    check_index(right)
    length(dest) == length(left) || throw(DimensionMismatch("join destination"))
    code = direction === :previous ? -1 : direction === :next ? 1 :
           direction === :nearest ? 0 : throw(ArgumentError("invalid join direction"))
    tol = isnothing(tolerance) ? typemax(UInt64) : nanoseconds(tolerance)
    tol >= 0 || throw(ArgumentError("negative tolerance"))
    checked(left.index.err, @ccall libvortex.vx_timeline_asof(
        left.index.handle::Handle, (first(left.rows) - 1)::Csize_t, length(dest)::Csize_t,
        right.handle::Handle, code::Cint, tol::UInt64, dest::Ptr{Int}, left.index.err::ErrorRef)::Cint)
    return dest
end

asofjoin!(dest, left::Timeline, right::Timeline; kwargs...) =
    asofjoin!(dest, window(left), right; kwargs...)
asofjoin(left, right; kwargs...) = asofjoin!(Vector{Int}(undef, length(left)), left, right; kwargs...)

function projection_layout(field, rows)
    T, shape = feed_shape(field)
    return T, (shape..., rows), nothing
end

function projection_layout(field::Type{<:Tensor{T,N,S,A}}, rows) where {T,N,S,A}
    dims = (S..., rows)
    A == ntuple(identity, N) && return T, dims, nothing
    # A physical-order read cannot fill a dense Julia array directly.
    # Allocate the staging buffer and logical view only when opening the plan.
    count = foldl(Base.checked_mul, dims; init = 1)
    return T, dims, tensor_batch(field, Vector{T}(undef, count), rows)
end

mutable struct Projection{T,N,P}
    handle::Handle
    const dims::NTuple{N,Int}
    const staging::P
    const task::Task
    const err::Base.RefValue{Handle}
end

Base.size(p::Projection) = p.dims
Base.eltype(::Projection{T}) where {T} = T
Base.deepcopy_internal(::Projection, ::IdDict) = throw(ArgumentError("cannot copy a projection"))

"""Open only the files and column intersecting a time window. Reuse with read!."""
function project(f, w::FeedWindow, column::Symbol)
    index = w.index
    check_index(index)
    schema = Tables.schema(index.feed)
    pos = findfirst(==(column), schema.names)
    isnothing(pos) && throw(ArgumentError("unknown field"))
    T, dims, staging = projection_layout(schema.types[pos], length(w))
    name = String(column)
    handle = GC.@preserve name checked(index.err, @ccall libvortex.vx_timeline_project(
        index.handle::Handle, index.session::Handle, (first(w.rows) - 1)::Csize_t,
        last(w.rows)::Csize_t, View(name)::View, index.err::ErrorRef)::Handle)
    try
        p = Projection{T,length(dims),typeof(staging)}(
            handle, dims, staging, current_task(), index.err)
        try
            return f(p)
        finally
            p.handle = C_NULL
        end
    finally
        @ccall libvortex.vx_projection_free(handle::Handle)::Cvoid
    end
end

function Base.read!(p::Projection{T,N}, dest::Array{T,N}) where {T,N}
    p.task === current_task() && p.handle != C_NULL || throw(ArgumentError("inactive projection"))
    size(dest) == size(p) || throw(DimensionMismatch("projection destination"))
    buffer = isnothing(p.staging) ? dest : parent(p.staging)
    checked(p.err, @ccall libvortex.vx_projection_read(
        p.handle::Handle, buffer::Ptr{Cvoid}, sizeof(buffer)::Csize_t, p.err::ErrorRef)::Cint)
    isnothing(p.staging) || copyto!(dest, p.staging)
    return dest
end

function read(w::FeedWindow, column::Symbol)
    return project(w, column) do p
        read!(p, Array{eltype(p)}(undef, size(p)))
    end
end

"""Read a tensor column from a feed window into a CUDA array. Requires the CUDA extension."""
function curead! end

function Vortex.with_scan_session(f, w::AbstractRecordingWindow)
    check_index(w.index)
    Vortex.capabilities().recording_source ||
        throw(VortexError("the native provider does not support recording scans"))
    return f(w.index.session, ErrorRef(C_NULL))
end

function Vortex.open_source(session, w::FeedWindow, err)
    return checked(err, @ccall libvortex.vx_timeline_source(
        w.index.handle::Handle, session::Handle, (first(w.rows) - 1)::Csize_t,
        last(w.rows)::Csize_t, err::ErrorRef)::Handle)
end

"""Visit ordered batches in a sealed window with a global post-filter limit."""
function foreachbatch(f, w::AbstractRecordingWindow; select = nothing, filter = nothing, limit = nothing)
    scan(w; select, filter, limit, raw_timestamps = true) do batches
        for batch in batches
            f(batch)
        end
    end
    return nothing
end
