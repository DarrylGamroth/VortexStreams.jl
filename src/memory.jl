# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors

"""Whether the loaded provider supports planned volatile recordings."""
function has_memory_streams()
    return Libdl.dlopen(libvortex) do lib
        Libdl.dlsym_e(lib, :vx_history_open) != C_NULL
    end
end

"""
    MemoryFeed(columns; blocks, block_rows = 1, shared = false, bit_width = (;))

Bounded volatile storage for a timestamped feed. Use the same column declarations
as `create_table`, for example `(; id = UInt64, image = (UInt16, 32, 32))`.
Each recording creates a new heap ring or, with `shared = true`, a Linux memfd.
"""
struct MemoryFeed{C,B}
    examples::C
    blocks::Int
    block_rows::Int
    shared::Bool
    bit_width::B

    function MemoryFeed(columns::NamedTuple; blocks::Integer, block_rows::Integer = 1,
                        shared::Bool = false, bit_width::NamedTuple = (;))
        blocks > 0 && block_rows > 0 || throw(ArgumentError("invalid storage capacity"))
        haskey(columns, :timestamp) && throw(ArgumentError("timestamp is implicit"))
        examples = (; timestamp = Int64[], map(feed_buffer, columns)...)
        return new{typeof(examples),typeof(bit_width)}(
            examples, Int(blocks), Int(block_rows), shared, bit_width)
    end
end

"""Task-local handle for opening planned readers or sharing a descriptor."""
mutable struct History
    handle::Handle
    const task::Task
    const err::Base.RefValue{Handle}
end

Base.deepcopy_internal(::History, ::IdDict) = throw(ArgumentError("cannot copy a history"))

function history_handle(h::History)
    h.task === current_task() || throw(ArgumentError("use the opening task"))
    h.handle != C_NULL || throw(ArgumentError("closed history"))
    return h.handle
end

function with_history(f, handle, err)
    h = History(handle, current_task(), err)
    try
        return f(h)
    finally
        h.handle = C_NULL
        @ccall libvortex.vx_history_free(handle::Handle)::Cvoid
    end
end

function open_memory(f, feed, slots, fd)
    has_memory_streams() || throw(VortexError("provider lacks memory streams"))
    n = feed.block_rows
    _, _, _, names, columns, empty, bits = writer_plan(
        nothing, feed.examples, nothing, n, feed.bit_width, n, 1;
        column_schema = empty_feed_column)
    return with_session() do session, err
        schema = table_array(session, empty, err)
        writer = Ref{Handle}(C_NULL)
        handle = checked(err, @ccall libvortex.vx_history_open(
            session::Handle, schema::Handle, bits::Ptr{UInt8}, length(bits)::Csize_t,
            n::Csize_t, feed.blocks::Csize_t, slots::Csize_t, fd::Cint,
            writer::Ref{Handle}, err::ErrorRef)::Handle)
        with_history(handle, err) do h
            fd >= 0 && return f(h)
            return with_recorder(w -> f(w, h), writer[], err, names, columns, n, false)
        end
    end
end

"""
    record(f, feed::MemoryFeed; slots = 4)

Call `f(writer, history)`. Use `acquire!(writer; wait = false)` for bounded offers.
Returns final progress. Published rows are volatile, written and durable stay zero.
"""
function record(f, feed::MemoryFeed; slots::Integer = 4)
    1 <= slots <= 65536 || throw(ArgumentError("invalid input pool size"))
    return open_memory(f, feed, slots, feed.shared ? -2 : -1)
end

"""Return an owned read-only IOStream. Close it after passing the fd to a trusted reader."""
function memfd(h::History)
    handle = history_handle(h)
    fd = checked(h.err, @ccall libvortex.vx_history_export(
        handle::Handle, h.err::ErrorRef)::Cint)
    return Base.fdio(fd, true)
end

"""Attach to a trusted memfd with matching layout. The caller keeps ownership of `io`."""
function history(f, feed::MemoryFeed, io::IOStream)
    feed.shared && isopen(io) || throw(ArgumentError("expected an open shared feed"))
    # Julia 1.10 returns Int and 1.13 returns RawFD.
    raw = Base.fd(io)
    fd = raw isa Integer ? Cint(raw) : reinterpret(Cint, raw)
    fd >= 0 || throw(ArgumentError("invalid descriptor"))
    return GC.@preserve io open_memory(f, feed, 0, fd)
end

"""Open the active shared file checkpoint or hybrid ring, including before the first seal."""
function history(f, feed::Feed)
    has_memory_streams() || throw(VortexError("provider lacks memory streams"))
    key = String(feed.name)
    return with_session() do session, err
        handle = GC.@preserve feed key checked(err, @ccall libvortex.vx_history_follow(
            session::Handle, View(feed.dataset.path)::View, View(key)::View,
            err::ErrorRef)::Handle)
        with_history(f, handle, err)
    end
end

mutable struct HistoryReader{R}
    const owner::TensorCursor
    const outputs::Vector{View}
    const bounds::Vector{UInt64}
    borrowed::Bool
end

Base.deepcopy_internal(::HistoryReader, ::IdDict) =
    throw(ArgumentError("cannot copy a history reader"))
Tables.schema(reader::HistoryReader) = reader.owner.schema

"""Prepare whole columns and a single reusable output lease for at most `batch_rows`."""
function project(f, h::History, columns::Tuple{Vararg{Symbol}}; batch_rows::Integer)
    batch_rows > 0 || throw(ArgumentError("invalid row capacity"))
    source = history_handle(h)
    names = String.(collect(columns))
    fields = View.(names)
    return with_session() do session, err
        dtype = Ref{Handle}(C_NULL)
        handle = GC.@preserve names checked(err, @ccall libvortex.vx_history_project(
            session::Handle, source::Handle, fields::Ptr{View}, length(fields)::Csize_t,
            batch_rows::Csize_t, dtype::Ref{Handle}, err::ErrorRef)::Handle)
        try
            schema = julia_type(dtype[]; raw_timestamps = true)
            types = map(live_type, fieldtypes(schema))
            R = NamedTuple{fieldnames(schema),Tuple{types...}}
            owner = TensorCursor(current_task(), handle, Tables.Schema(R), err, UInt(0))
            try
                return f(HistoryReader{R}(owner, Vector{View}(undef, length(fields)),
                                          zeros(UInt64, 2), false))
            finally
                owner.scan = C_NULL
            end
        finally
            @ccall libvortex.vx_history_reader_free(handle::Handle)::Cvoid
        end
    end
end

@inline function history_owner(reader)
    check_scan(reader.owner)
    reader.borrowed && throw(ArgumentError("already borrowing a batch"))
    return reader.owner
end

@inline function history_bounds(reader, refresh, lo, hi)
    owner = history_owner(reader)
    status = checked(owner.err, @ccall libvortex.vx_history_bounds(
        owner.scan::Handle, refresh::Bool, lo::Int64, hi::Int64,
        reader.bounds::Ptr{UInt64}, owner.err::ErrorRef)::Cint)
    iszero(status) && return nothing
    return (Int(reader.bounds[1]) + 1):Int(reader.bounds[2])
end

"""Select published rows and return one-based absolute accepted row ordinals."""
refresh!(reader::HistoryReader) = history_bounds(reader, true, 0, 0)

"""Intersect [first_ns, end_ns) with the current selection. Return nothing on eviction."""
time_range(reader::HistoryReader, first_ns::Integer, end_ns::Integer) =
    history_bounds(reader, false, first_ns, end_ns)

"""
    read(f, reader::HistoryReader, rows::UnitRange)

Call `f(batch)` on the selected rows and return its result, or return `nothing`
if overwritten. Columns expire on callback exit. Refresh explicitly to advance.
"""
@inline function read(f::F, reader::HistoryReader{R}, rows::UnitRange{<:Integer}) where {F,R}
    owner = history_owner(reader)
    !isempty(rows) && first(rows) > 0 || throw(ArgumentError("invalid row range"))
    status = checked(owner.err, @ccall libvortex.vx_history_read(
        owner.scan::Handle, (first(rows) - 1)::UInt64, last(rows)::UInt64,
        reader.outputs::Ptr{View}, length(reader.outputs)::Csize_t, owner.err::ErrorRef)::Cint)
    iszero(status) && return nothing
    reader.borrowed = true
    try
        lease = Lease(owner, owner.epoch)
        columns = map_fields(R) do i, T
            live_values(lease, field_type(T), reader.outputs[i], length(rows))
        end
        return f(NamedTuple{fieldnames(R)}(columns))
    finally
        owner.epoch += 1
        reader.borrowed = false
        @ccall libvortex.vx_history_release(owner.scan::Handle)::Cvoid
    end
end
