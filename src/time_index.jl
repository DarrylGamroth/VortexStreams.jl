# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors

mutable struct TimeIndex{F}
    handle::Handle
    const feed::F
    const session::Handle
    const task::Task
    const err::Base.RefValue{Handle}
    const info::Vector{Int64}
    visiting::Bool
end

Base.deepcopy_internal(::TimeIndex, ::IdDict) = throw(ArgumentError("cannot copy a time index"))
Base.length(index::TimeIndex) = Int(index.info[1])
finished(index::TimeIndex) = !iszero(index.info[3])

"""Last sealed timestamp in nanoseconds, or `nothing` before the first seal."""
latest(index::TimeIndex) = isempty(index) ? nothing : index.info[2]
Base.isempty(index::TimeIndex) = iszero(length(index))

"""Extend through complete seals. A failed refresh leaves the previous prefix usable."""
function refresh!(index::TimeIndex)
    check_index(index)
    checked(index.err, @ccall libvortex.vx_time_index_refresh(
        index.handle::Handle, index.info::Ptr{Int64}, index.err::ErrorRef)::Cint)
    return index
end

"""
    timeindex(f, feed; capacity)

Open the sealed prefix of a feed recorded with `time_bounds = true`.
Reserve `capacity` blocks for the entire index, including future refreshes.
Use `refresh!` to see new seals and `latest` for the latest visible timestamp.
"""
function timeindex(f, feed::Feed; capacity::Integer)
    capacity > 0 || throw(ArgumentError("expected positive block capacity"))
    return with_session() do session, err
        name = String(feed.name)
        handle = GC.@preserve feed name checked(err, @ccall libvortex.vx_time_index_open(
            session::Handle, View(feed.dataset.path)::View, View(name)::View,
            capacity::Csize_t, err::ErrorRef)::Handle)
        try
            index = TimeIndex(handle, feed, session, current_task(), err, zeros(Int64, 3), false)
            try
                return f(refresh!(index))
            finally
                index.handle = C_NULL
            end
        finally
            @ccall libvortex.vx_time_index_free(handle::Handle)::Cvoid
        end
    end
end

struct TimeWindow{I} <: AbstractRecordingWindow
    index::I
    start::Int64
    stop::Int64
end

"""
    window(index::TimeIndex, start, stop)

Select sealed rows in the half-open nanosecond interval for `Vortex.scan` or
`Vortex.read`. The scan pins the visible prefix when opened. Use `project`
and `read!` instead for repeated reads into preallocated storage.
"""
function window(index::TimeIndex, start, stop)
    check_index(index)
    return TimeWindow(index, nanoseconds(start), nanoseconds(stop))
end

function Vortex.open_source(session, w::TimeWindow, err)
    check_index(w.index)
    return checked(err, @ccall libvortex.vx_time_index_source(
        w.index.handle::Handle, session::Handle, w.start::Int64, w.stop::Int64,
        err::ErrorRef)::Handle)
end

mutable struct FoldFailure
    exception::Any
end

mutable struct WindowReader{T,N,I,P}
    handle::Handle
    const index::I
    const dims::NTuple{N,Int}
    const staging::P
    const stats::Base.RefValue{NTuple{5,UInt64}}
    const live::Bool
    const latest_ns::Base.RefValue{Int64}
    const failure::FoldFailure
end

Base.size(r::WindowReader) = r.dims
Base.eltype(::WindowReader{T}) where {T} = T
Base.deepcopy_internal(::WindowReader, ::IdDict) =
    throw(ArgumentError("cannot copy a window reader"))

"""
    project(f, index::TimeIndex, column; max_rows = nothing, filter = nothing, live = false,
            summary_blocks = 0, sum_order = :ordered)

Plan one column from the first sealed file. Pass a symbol for the raw column
or a native tensor sum or mean expression to read a vector of Float64 values
directly from decoded tiles. Use a symbol for whole-window summaries. Numeric comparisons
joined by `&` run before reading the selected payload. Omit `max_rows` for
reductions only. With a row capacity, read changing windows with
`read!(reader, dest, start, stop)`. The destination has size `size(reader)`.
All selected files must have identical layouts. Use a timeline for mixed layouts.

With `live = true`, attach to a local shared writer after its first full file
seals. The reader has its own index with the same block capacity. Call
`refresh!(reader)` to include completed blocks through the latest contiguous
prefix of the two live files. The original index remains sealed-only.
Positive `summary_blocks` reserves a fixed cache of exact block selections for
`summarize` on sealed or live readers. Floating sums then group additions by
block and can round differently. `sum_order = :fast` allows independent Float64
lanes for Float32 summaries. The default `:ordered` preserves sequential
addition within each summary. Neither option changes custom mapped folds.
"""
function project(f, index::TimeIndex, column::Union{Symbol,Expression};
                 max_rows::Union{Nothing,Integer} = nothing,
                 filter::Union{Nothing,Expression} = nothing, live::Bool = false,
                 summary_blocks::Integer = 0, sum_order::Symbol = :ordered)
    check_index(index)
    summary_blocks >= 0 || throw(ArgumentError("expected nonnegative summary_blocks"))
    sum_order in (:ordered, :fast) || throw(ArgumentError("unknown sum_order"))
    fast = sum_order === :fast
    isnothing(max_rows) || max_rows > 0 ||
        throw(ArgumentError("expected positive row capacity"))
    schema = Tables.schema(index.feed)
    capacity = isnothing(max_rows) ? 0 : Int(max_rows)
    if column isa Expression
        iszero(summary_blocks) && capacity > 0 ||
            throw(ArgumentError("tensor expressions require max_rows and no summary cache"))
        T, dims, staging = Float64, (capacity,), nothing
    else
        pos = findfirst(==(column), schema.names)
        isnothing(pos) && throw(ArgumentError("unknown field"))
        T, dims, staging = projection_layout(schema.types[pos], capacity)
    end
    fast && (column isa Expression || T !== Float32) &&
        throw(ArgumentError("fast summation requires a Float32 column"))
    (fast || (!live && summary_blocks > 0)) && require_window_reductions()
    handle = with_expressions() do handles
        predicate = isnothing(filter) ? C_NULL : bind!(handles, filter, schema, index.err)
        if column isa Expression
            expr = bind!(handles, column, schema, index.err)
            return checked(index.err, @ccall libvortex.vx_window_reader_expression(
                index.handle::Handle, index.session::Handle, expr::Handle,
                predicate::Handle, live::Bool, index.err::ErrorRef)::Handle)
        end
        name = String(column)
        GC.@preserve name begin
            ptr = if has_window_reductions()
                @ccall libvortex.vx_window_reader_open_v2(
                    index.handle::Handle, index.session::Handle, View(name)::View,
                    predicate::Handle, live::Bool, fast::Bool, summary_blocks::Csize_t,
                    index.err::ErrorRef)::Handle
            elseif live
                @ccall libvortex.vx_window_reader_open_live(
                    index.handle::Handle, index.session::Handle, View(name)::View,
                    predicate::Handle, index.err::ErrorRef)::Handle
            else
                @ccall libvortex.vx_window_reader_open_filtered(
                    index.handle::Handle, index.session::Handle, View(name)::View,
                    predicate::Handle, index.err::ErrorRef)::Handle
            end
            checked(index.err, ptr)
        end
    end
    try
        if summary_blocks > 0 && !has_window_reductions()
            checked(index.err, @ccall libvortex.vx_window_reader_cache(
                handle::Handle, summary_blocks::Csize_t, index.err::ErrorRef)::Cint)
        end
        reader = WindowReader{T,length(dims),typeof(index),typeof(staging)}(
            handle, index, dims, staging, Ref{NTuple{5,UInt64}}(), live, Ref(Int64(0)),
            FoldFailure(nothing))
        try
            live && refresh!(reader)
            return f(reader)
        finally
            reader.handle = C_NULL
        end
    finally
        @ccall libvortex.vx_window_reader_free(handle::Handle)::Cvoid
    end
end

"""Advance a projection and return it. A live projection pins its own time window."""
function refresh!(reader::WindowReader)
    check_index(reader.index)
    reader.handle == C_NULL && throw(ArgumentError("inactive window reader"))
    if reader.live
        err = reader.index.err
        checked(err, @ccall libvortex.vx_window_reader_refresh(
            reader.handle::Handle, reader.latest_ns::Ref{Int64}, err::ErrorRef)::Cint)
    else
        refresh!(reader.index)
    end
    return reader
end

"""Return the latest visible timestamp in nanoseconds for this projection."""
function latest(reader::WindowReader)
    check_index(reader.index)
    reader.handle == C_NULL && throw(ArgumentError("inactive window reader"))
    return reader.live ? reader.latest_ns[] : latest(reader.index)
end

"""A reader-local accepted prefix. Valid only within the original project callback."""
struct WindowSnapshot{R}
    reader::R
    stop::Int
end

Base.length(cut::WindowSnapshot) = cut.stop
Base.firstindex(::WindowSnapshot) = 1
Base.lastindex(cut::WindowSnapshot) = cut.stop

"""
    snapshot(reader::WindowReader)

Capture the current accepted row count before filtering. No refresh or I/O.
Later refreshes do not advance this boundary. This is neither a durable
recording identifier nor a simultaneous cut across feeds.
"""
function snapshot(r::WindowReader)
    check_index(r.index)
    r.handle == C_NULL && throw(ArgumentError("inactive window reader"))
    n = @ccall libvortex.vx_window_reader_length(
        r.handle::Handle, r.index.handle::Handle)::Csize_t
    return WindowSnapshot(r, Int(n))
end

"""Read a one-based accepted range, applying the planned filter inside that range."""
function Base.read!(cut::WindowSnapshot, dest::Array, rows::UnitRange{Int})
    1 <= first(rows) <= length(cut) + 1 && last(rows) <= length(cut) ||
        throw(BoundsError(cut, rows))
    start = first(rows) - 1
    return read_window!(cut.reader, dest, start, start + length(rows), true)
end

"""Read the last n accepted rows before filtering. Return the number written."""
function Base.read!(cut::WindowSnapshot, dest::Array; last::Int = length(cut))
    0 <= last <= length(cut) || throw(ArgumentError("insufficient history"))
    return read!(cut, dest, (length(cut) - last + 1):length(cut))
end

"""Read [start, stop) and return the filled row count. Ignore the suffix and discard output on error."""
function Base.read!(r::WindowReader, dest::Array, start, stop)
    return read_window!(r, dest, nanoseconds(start), nanoseconds(stop), false)
end

function read_window!(r::WindowReader{T,N}, dest::Array{T,N}, start, stop, by_row) where {T,N}
    index = r.index
    check_index(index)
    r.handle == C_NULL && throw(ArgumentError("inactive window reader"))
    iszero(last(r.dims)) && throw(ArgumentError("specify max_rows to read a window"))
    size(dest) == size(r) || throw(DimensionMismatch("window destination"))
    buffer = isnothing(r.staging) ? dest : parent(r.staging)
    rows = if by_row
        checked(index.err, @ccall libvortex.vx_window_reader_rows(
            r.handle::Handle, index.handle::Handle, start::Int64, stop::Int64,
            buffer::Ptr{Cvoid}, sizeof(buffer)::Csize_t, index.err::ErrorRef)::Int64)
    else
        checked(index.err, @ccall libvortex.vx_window_reader_read(
            r.handle::Handle, index.handle::Handle, start::Int64, stop::Int64,
            buffer::Ptr{Cvoid}, sizeof(buffer)::Csize_t, index.err::ErrorRef)::Int64)
    end
    if !isnothing(r.staging)
        for i in CartesianIndices((Base.front(r.dims)..., Int(rows)))
            dest[i] = r.staging[i]
        end
    end
    return Int(rows)
end

"""
    summarize(reader::WindowReader, start, stop)

Reduce every element of the matching rows in `[start, stop)` without a dense
output array. Return `(; count, min, max, sum)` or `nothing` for no matches.
Integer sums widen to Int128 or UInt128. Floating sums accumulate in Float64
in physical order unless fast summation or block grouping was requested.
Comparisons and extrema use Vortex total ordering.
"""
function summarize(r::WindowReader{T}, start, stop) where {T}
    index = r.index
    check_index(index)
    r.handle == C_NULL && throw(ArgumentError("inactive window reader"))
    checked(index.err, @ccall libvortex.vx_window_reader_summary(
        r.handle::Handle, index.handle::Handle, nanoseconds(start)::Int64,
        nanoseconds(stop)::Int64, r.stats::Ref{NTuple{5,UInt64}},
        index.err::ErrorRef)::Cint)
    n, lo, hi, low, high = r.stats[]
    iszero(n) && return nothing
    count = Int(n)
    if T <: AbstractFloat
        return (; count, min = T(reinterpret(Float64, lo)), max = T(reinterpret(Float64, hi)),
                sum = reinterpret(Float64, low))
    end
    total = UInt128(high) << 64 | UInt128(low)
    if T <: Signed
        return (; count, min = T(reinterpret(Int64, lo)), max = T(reinterpret(Int64, hi)),
                sum = reinterpret(Int128, total))
    end
    return (; count, min = T(lo), max = T(hi), sum = total)
end

"""
    query(f, index::TimeIndex, start, stop, sql)

Run trusted DuckDB SQL on `feed`, the rows of the current sealed prefix in
[start, stop). Call `f` with each Tables.jl column table. Requires the
`duckdb` build feature. SQL execution and result conversion allocate.
"""
function query(f, index::TimeIndex, start, stop, sql::AbstractString)
    check_index(index)
    statement = String(sql)
    err = index.err
    result = GC.@preserve statement checked(err, @ccall libvortex.vx_time_query(
        index.handle::Handle, nanoseconds(start)::Int64, nanoseconds(stop)::Int64,
        View(statement)::View, err::ErrorRef)::Handle)
    return query_result(f, result, err)
end

function query_result(f, result, err)
    try
        while true
            ptr = checked(err, @ccall libvortex.vx_sql_next(
                result::Handle, err::ErrorRef)::Handle)
            ptr == C_NULL && break
            values = NativeArray(ptr)
            R = native_type(values; raw_timestamps = true)
            f(NamedTuple{fieldnames(R)}(child_arrays(R, values, err)))
        end
    finally
        @ccall libvortex.vx_sql_free(result::Handle)::Cvoid
    end
    return nothing
end

"""Report cumulative summary reuse, live history hits and live file selections.
The last two fields are zero for sealed readers."""
function block_counts(r::WindowReader)
    check_index(r.index)
    r.handle != C_NULL || throw(ArgumentError("inactive window reader"))
    counts = Ref{NTuple{3,UInt64}}()
    @ccall libvortex.vx_window_reader_counts(
        r.handle::Handle, counts::Ref{NTuple{3,UInt64}})::Cvoid
    summaries, history, files = counts[]
    return (; summaries, history, files)
end
