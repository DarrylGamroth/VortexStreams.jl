# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors

"""Task-local cursor over the latest prefix and completed predecessor of a shared feed."""
struct LiveReader{R}
    owner::TensorCursor
    info::Vector{Int}
end

Base.deepcopy_internal(::LiveReader, ::IdDict) = throw(ArgumentError("cannot copy a live reader"))
Tables.schema(reader::LiveReader) = reader.owner.schema

live_type(::Type{T}) where {T<:Number} = T
live_type(::Type{TimestampNS}) = Int64
live_type(::Type{T}) where {T<:Tensor} = borrowed_tensor_type(T)

"""
    follow(f, feed; select = nothing)

Attach to a local Rust shared writer. Call `poll!` to pin the latest two files,
then `readblock` to borrow a column. Timestamps are signed nanoseconds.
Use the opening task only. The cursor and all borrowed values expire on return.
"""
function follow(f, feed::Feed{R}; select = nothing) where {R}
    Sys.islinux() || throw(ArgumentError("shared checkpoints require Linux"))
    names = isnothing(select) ? fieldnames(R) : select isa Symbol ? (select,) : Tuple(select)
    !isempty(names) && allunique(names) && all(n -> n in fieldnames(R), names) ||
        throw(ArgumentError("expected unique feed column names"))
    indices = Csize_t[Base.fieldindex(R, n) - 1 for n in names]
    types = map(n -> live_type(fieldtype(R, n)), names)
    fields = NamedTuple{names,Tuple{types...}}
    return with_session() do session, err
        key = String(feed.name)
        handle = GC.@preserve feed key checked(err, @ccall libvortex.vx_live_open(
            session::Handle, View(feed.dataset.path)::View, View(key)::View,
            indices::Ptr{Csize_t}, length(indices)::Csize_t, err::ErrorRef)::Handle)
        try
            owner = TensorCursor(current_task(), handle, Tables.Schema(names, types), err, UInt(0))
            try
                return f(LiveReader{fields}(owner, zeros(Int, 4)))
            finally
                owner.scan = C_NULL
            end
        finally
            @ccall libvortex.vx_live_free(handle::Handle)::Cvoid
        end
    end
end

"""Refresh the pinned prefix, returning true if it changed. Invalidates prior borrows."""
function poll!(reader::LiveReader)
    owner = reader.owner
    check_scan(owner)
    owner.epoch += 1
    changed = checked(owner.err, @ccall libvortex.vx_live_poll(
        owner.scan::Handle, reader.info::Ptr{Int}, owner.err::ErrorRef)::Cint)
    return !iszero(changed)
end

"""Return the last poll's one-based file number, visible rows, block size and writer presence."""
function checkpoint(reader::LiveReader)
    check_scan(reader.owner)
    info = reader.info
    return (; file = info[1], rows = info[2], block_rows = info[3], connected = !iszero(info[4]))
end

"""
    previous_checkpoint(reader::LiveReader)

Return the preceding full file pinned by `poll!`, or `nothing` before rotation.
Its one-based file number can be passed to `readblock` until the next poll.
"""
@inline function previous_checkpoint(reader::LiveReader)
    check_scan(reader.owner)
    rows = Int(@ccall libvortex.vx_live_previous_rows(reader.owner.scan::Handle)::Csize_t)
    iszero(rows) && return nothing
    state = checkpoint(reader)
    return (; file = state.file - 1, rows, state.block_rows, state.connected)
end

function live_values(lease, ::Type{T}, bytes, rows) where {T<:Number}
    bytes.len == rows * sizeof(T) || throw(VortexError("invalid live column length"))
    return BatchColumn{T,Nothing,TensorCursor}(
        lease, C_NULL, rows, bytes.ptr, 0, BoolView(C_NULL, 0, 0), false, nothing)
end
live_values(lease, ::Type{T}, bytes, rows) where {T<:Tensor} =
    tensor_column(lease, T, bytes, rows)

"""
    readblock(reader, column, [block]; file = nothing)

Borrow one column at a one-based block in either pinned file. The default is
the last complete block in the latest file. Use `file = previous.file` with
the result of `previous_checkpoint` to read the preceding file. Consume it
before another read, poll or close. Use a literal symbol or `Val(:name)`
for type-specialized access.
"""
@inline readblock(reader::LiveReader, name::Symbol, args...; file = nothing) =
    readblock(reader, Val(name), args...; file)

@inline function readblock(reader::LiveReader{R}, ::Val{name},
                           block::Union{Int,Nothing} = nothing;
                           file::Union{Int,Nothing} = nothing) where {R,name}
    owner = reader.owner
    check_scan(owner)
    state = checkpoint(reader)
    state.rows > 0 || throw(ArgumentError("no live checkpoint"))
    prior = !isnothing(file) && file != state.file
    if prior
        previous = previous_checkpoint(reader)
        !isnothing(previous) && file == previous.file ||
            throw(ArgumentError("file is outside the pinned live window"))
        state = previous
    end
    n = state.rows ÷ state.block_rows
    i = isnothing(block) ? n : block
    1 <= i <= n || throw(BoundsError(1:n, i))
    index = Base.fieldindex(R, name)
    owner.epoch += 1
    bytes = if prior
        @ccall libvortex.vx_live_read_previous(
            owner.scan::Handle, (index - 1)::Csize_t, (i - 1)::Csize_t, owner.err::ErrorRef)::View
    else
        @ccall libvortex.vx_live_read(
            owner.scan::Handle, (index - 1)::Csize_t, (i - 1)::Csize_t, owner.err::ErrorRef)::View
    end
    return live_values(Lease(owner, owner.epoch), fieldtype(R, name),
                       checked(owner.err, bytes), state.block_rows)
end
