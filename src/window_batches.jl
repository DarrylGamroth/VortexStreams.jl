# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors

struct WindowField
    name::View
    bounds::Ptr{Csize_t}
    rank::Csize_t
end

struct WindowPlan{R,I}
    owner::TensorCursor
    index::I
    names::Vector{String}
    outputs::Vector{View}
    live::Bool
end

Base.deepcopy_internal(::WindowPlan, ::IdDict) =
    throw(ArgumentError("cannot copy a window plan"))
Tables.schema(plan::WindowPlan) = plan.owner.schema

# Translate Julia ranges only. Rust validates the axes against the stored tensor
# and returns the actual result schema, including axis order for whole tensors.
function window_fields(columns)
    names = String[]
    bounds = Vector{Csize_t}[]
    flat = nothing
    for column in columns
        limits = Csize_t[]
        if column isa Symbol
            name = column
        elseif column isa Pair{Symbol}
            name, region = column
            physical = region isa AbstractUnitRange
            isnothing(flat) || flat == physical ||
                throw(ArgumentError("cannot mix physical and logical crops"))
            flat = physical
            axes = physical ? (region,) : region
            axes isa Tuple && !isempty(axes) ||
                throw(ArgumentError("expected a range or a tuple of ranges"))
            for axis in axes
                axis isa AbstractUnitRange{<:Integer} && 1 <= first(axis) <= last(axis) ||
                    throw(ArgumentError("expected a nonempty one-based unit range"))
                push!(limits, first(axis) - 1, last(axis))
            end
        else
            throw(ArgumentError("expected a column name or name => region"))
        end
        push!(names, String(name))
        push!(bounds, limits)
    end
    return names, bounds, something(flat, false)
end

"""
    project(f, index::TimeIndex, columns::Tuple; batch_rows, filter = nothing, live = false)

Prepare one reusable slot for streaming sealed windows with `batches`. Select
whole columns by symbol. Use `:image => (xrange, yrange)` for a logical crop
or `:image => 17:8208` for a flat physical slice. Ranges are one-based and
inclusive. Use one kind of crop per plan. The optional conjunction of numeric comparisons runs
before gathering the fields. A sealed plan supports a shorter final file
visible at setup. Reopen the plan if refresh reveals a new short file.
Intermediate seals must share a layout.

With `live = true`, use `batches(snapshot(plan), rows)`
to include contiguous shared checkpoints after the first seal. Each refresh
advances all fields together. A snapshot fixes the accepted row boundary
before filtering, independently for each feed.

The plan and borrowed columns are local to the opening task and expire on
callback exit. Setup allocates. Reuse the plan across windows.
"""
function project(f, index::TimeIndex, columns::Tuple; batch_rows::Integer,
                 filter::Union{Nothing,Expression} = nothing, live::Bool = false)
    check_index(index)
    Vortex.capabilities().window_batches ||
        throw(VortexError("this provider lacks streaming window plans"))
    live && require_observations()
    batch_rows > 0 || throw(ArgumentError("expected positive batch_rows"))
    names, bounds, flat = window_fields(columns)
    fields = [WindowField(View(name), pointer(limits), length(limits) ÷ 2)
              for (name, limits) in zip(names, bounds)]
    dtype = Ref{Handle}(C_NULL)
    err = index.err
    handle = with_expressions() do handles
        predicate = isnothing(filter) ? C_NULL :
                    bind!(handles, filter, Tables.schema(index.feed), err)
        if live
            return GC.@preserve names bounds checked(err, @ccall libvortex.vx_window_plan_open_v2(
                index.handle::Handle, index.session::Handle, fields::Ptr{WindowField},
                length(fields)::Csize_t, flat::Bool, predicate::Handle, batch_rows::Csize_t,
                live::Bool, dtype::Ref{Handle}, err::ErrorRef)::Handle)
        end
        GC.@preserve names bounds checked(err, @ccall libvortex.vx_window_plan_open(
            index.handle::Handle, index.session::Handle, fields::Ptr{WindowField},
            length(fields)::Csize_t, flat::Bool, predicate::Handle, batch_rows::Csize_t,
            dtype::Ref{Handle}, err::ErrorRef)::Handle)
    end
    try
        schema = julia_type(dtype[]; raw_timestamps = true)
        types = map(live_type, fieldtypes(schema))
        R = NamedTuple{fieldnames(schema),Tuple{types...}}
        owner = TensorCursor(current_task(), handle, Tables.Schema(R), err, UInt(0))
        try
            return f(WindowPlan{R,typeof(index)}(
                owner, index, names, Vector{View}(undef, length(fields)), live))
        finally
            owner.scan = C_NULL
        end
    finally
        @ccall libvortex.vx_window_plan_free(handle::Handle)::Cvoid
    end
end

struct WindowBatches{P}
    plan::P
    start::Int64
    stop::Int64
    counter::Int
    step::UInt64
    phase::UInt64
    by_row::Bool
end

Base.IteratorSize(::Type{<:WindowBatches}) = Base.SizeUnknown()
Base.IteratorEltype(::Type{<:WindowBatches}) = Base.EltypeUnknown()
Tables.partitions(b::WindowBatches) = b
Tables.schema(b::WindowBatches) = Tables.schema(b.plan)

"""
    batches(plan, start, stop; decimate = nothing)

Stream a half-open interval in nanoseconds as borrowed NamedTuples of columns.
Iteration pins the currently sealed rows. Each new iteration restarts the
window and invalidates prior iterators on this plan. Consume each batch
before advancing. Use `Vortex.tensorview(batch.image)` for a read-only
array with the sample axis last. Copy retained values explicitly.

With `decimate = (:sequence, 4, 1)`, keep projected UInt64 counter values
congruent to 1 modulo 4 across gaps and file boundaries. Batch capacity
applies before decimation. Timestamps are signed Int64 nanoseconds.
"""
function batches(plan::WindowPlan{R}, start::TimeBound, stop::TimeBound;
                 decimate = nothing) where {R}
    check_scan(plan.owner)
    counter, step, phase = if isnothing(decimate)
        (0, 1, 0)
    else
        decimate isa Tuple{Symbol,Integer,Integer} ||
            throw(ArgumentError("expected (counter, step, phase)"))
        name, step, phase = decimate
        (Base.fieldindex(R, name), step, phase)
    end
    return WindowBatches(plan, nanoseconds(start), nanoseconds(stop), counter,
                         UInt64(step), UInt64(phase), false)
end

function require_observations()
    Vortex.capabilities().observations ||
        throw(VortexError("this provider lacks multi-column observations"))
    return nothing
end

function visible_rows(plan::WindowPlan, refresh::Bool)
    require_observations()
    check_scan(plan.owner)
    check_index(plan.index)
    return Int(checked(plan.owner.err, @ccall libvortex.vx_window_plan_length(
        plan.owner.scan::Handle, plan.index.handle::Handle, refresh::Bool,
        plan.owner.err::ErrorRef)::Int64))
end

function refresh!(plan::WindowPlan)
    if plan.live
        visible_rows(plan, true)
    else
        check_scan(plan.owner)
        refresh!(plan.index)
    end
    return plan
end

snapshot(plan::WindowPlan) = WindowSnapshot(plan, visible_rows(plan, false))

"""Stream a one-based interval of accepted rows from a fixed observation."""
function batches(cut::WindowSnapshot{<:WindowPlan}, rows::UnitRange{Int})
    1 <= first(rows) <= length(cut) + 1 && last(rows) <= length(cut) ||
        throw(BoundsError(cut, rows))
    return WindowBatches(cut.reader, first(rows) - 1, last(rows), 0, UInt64(1), UInt64(0), true)
end

function batches(cut::WindowSnapshot{<:WindowPlan}; last::Int = length(cut))
    0 <= last <= length(cut) || throw(ArgumentError("invalid tail length"))
    return batches(cut, (length(cut) - last + 1):length(cut))
end

@inline function start_window!(b::WindowBatches)
    plan = b.plan
    owner = plan.owner
    check_scan(owner)
    check_index(plan.index)
    owner.epoch += 1
    if b.by_row
        checked(owner.err, @ccall libvortex.vx_window_plan_rows(
            owner.scan::Handle, plan.index.handle::Handle, b.start::Csize_t, b.stop::Csize_t,
            owner.err::ErrorRef)::Cint)
        return owner.epoch
    end
    counter = iszero(b.counter) ? View(C_NULL, 0) : View(plan.names[b.counter])
    GC.@preserve plan checked(owner.err, @ccall libvortex.vx_window_plan_start(
        owner.scan::Handle, plan.index.handle::Handle, b.start::Int64, b.stop::Int64,
        counter::View, b.step::UInt64, b.phase::UInt64, owner.err::ErrorRef)::Cint)
    return owner.epoch
end

"""
    query(f, window::WindowBatches, sql)

Run trusted DuckDB SQL on the projected relation `feed`. A window from
`batches(snapshot(plan), rows)` includes only the accepted rows in that cut,
even when the writer has since sealed another file. Filters, tensor crops
and any decimation are applied before SQL. Column subscripts refer to the
projected values. Starting the query invalidates prior leases on this plan.

Call `f` with each owned result batch. Execution and conversion allocate.
"""
function query(f, window::WindowBatches, sql::AbstractString)
    Vortex.capabilities().window_sql ||
        throw(VortexError("this provider lacks DuckDB window queries"))
    statement = String(sql)
    plan = window.plan
    err = plan.owner.err
    start_window!(window)
    result = GC.@preserve statement checked(err, @ccall libvortex.vx_window_plan_query(
        plan.owner.scan::Handle, plan.index.handle::Handle, View(statement)::View,
        err::ErrorRef)::Handle)
    return query_result(f, result, err)
end

@inline Base.iterate(b::WindowBatches) = iterate(b, start_window!(b))

@inline function Base.iterate(b::WindowBatches{<:WindowPlan{R}}, epoch::UInt) where {R}
    plan = b.plan
    owner = plan.owner
    check_scan(owner)
    owner.epoch == epoch || throw(ArgumentError("window iteration superseded"))
    owner.epoch += 1
    rows = checked(owner.err, @ccall libvortex.vx_window_plan_next(
        owner.scan::Handle, plan.index.handle::Handle, plan.outputs::Ptr{View},
        length(plan.outputs)::Csize_t, owner.err::ErrorRef)::Int64)
    iszero(rows) && return nothing
    lease = Lease(owner, owner.epoch)
    columns = map_fields(R) do i, T
        live_values(lease, field_type(T), plan.outputs[i], Int(rows))
    end
    return NamedTuple{fieldnames(R)}(columns), owner.epoch
end

mutable struct KeyIndex
    handle::Handle
    const task::Task
end

Base.deepcopy_internal(::KeyIndex, ::IdDict) = throw(ArgumentError("cannot copy a key index"))

"""
    keyindex(f, names::Tuple; capacity)

Reserve space for exact matching of non-null integer fields. Capacity limits
the reference row count and each probe batch. Reuse with `index!` and `lookup!`
on the opening task. No borrowed columns are retained.
"""
function keyindex(f, names::Tuple{Vararg{Symbol}}; capacity::Integer)
    require_observations()
    capacity > 0 || throw(ArgumentError("expected positive key capacity"))
    fields = String[String(n) for n in names]
    views = View.(fields)
    err = Ref{Handle}(C_NULL)
    handle = GC.@preserve fields checked(err, @ccall libvortex.vx_key_index_open(
        views::Ptr{View}, length(views)::Csize_t, capacity::Csize_t, err::ErrorRef)::Handle)
    keys = KeyIndex(handle, current_task())
    try
        return f(keys)
    finally
        keys.handle = C_NULL
        @ccall libvortex.vx_key_index_free(handle::Handle)::Cvoid
    end
end

function start_keys!(keys::KeyIndex, b::WindowBatches)
    keys.task === current_task() && keys.handle != C_NULL ||
        throw(ArgumentError("inactive key index or wrong task"))
    start_window!(b)
    return b.plan.owner
end

"""Replace the reference, rejecting duplicate keys including across batches."""
function index!(keys::KeyIndex, b::WindowBatches)
    owner = start_keys!(keys, b)
    checked(owner.err, @ccall libvortex.vx_key_index_build(
        keys.handle::Handle, owner.scan::Handle, b.plan.index.handle::Handle,
        owner.err::ErrorRef)::Cint)
    return keys
end

"""
Write one-based reference positions in probe order, using zero for a missing
key. Return the number written. Discard the destination on error.
"""
function lookup!(dest::Vector{Int}, keys::KeyIndex, b::WindowBatches)
    owner = start_keys!(keys, b)
    return Int(checked(owner.err, @ccall libvortex.vx_key_index_lookup(
        keys.handle::Handle, owner.scan::Handle, b.plan.index.handle::Handle,
        dest::Ptr{Int}, length(dest)::Csize_t, owner.err::ErrorRef)::Int64))
end
