# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors

"""
    ObservationRef

An immutable selection and its verification evidence. Keep the entire reference
to reconcile or reopen the selection later. It can outlive the reader.
"""
struct ObservationRef
    words::NTuple{12,UInt64}
end

"""Memory reserved and cumulative bytes read by a bounded observation reader."""
struct ObservationStats
    index_bytes::Csize_t
    output_bytes::Csize_t
    manifest_bytes::UInt64
    payload_bytes::UInt64
end

"""Task-local bounded reader owned by the `observations` callback."""
mutable struct ObservationReader{R}
    const owner::TensorCursor
    const outputs::Vector{View}
    const reference::Base.RefValue{ObservationRef}
    const stats::Base.RefValue{ObservationStats}
    borrowed::Bool
end

Base.deepcopy_internal(::ObservationReader, ::IdDict) =
    throw(ArgumentError("cannot copy an observation reader"))
Tables.schema(reader::ObservationReader) = reader.owner.schema

"""Whether the loaded native provider supports bounded observations."""
function has_bounded_observations()
    return Vortex.Libdl.dlopen(libvortex) do library
        all(name -> Vortex.Libdl.dlsym_e(library, name) != C_NULL,
            (:vx_observation_open, :vx_observation_tail, :vx_observation_rows,
             :vx_observation_window, :vx_observation_verify, :vx_observation_get_stats, :vx_observation_release,
             :vx_observation_free))
    end
end

"""
    observations(f, feed, columns; rows, blocks, live = false)

Open a bounded reader after the first file seal and call `f(reader)`. Choose
unique whole columns beginning with `:timestamp`. The reader reserves space for
at most `rows` output rows and `blocks` physical block entries. Budget for
whole sealed files, including two files for a selection spanning a rotation.
With `live = true`, it also reads available shared checkpoints and previews.
Open a sealed reader after a new short terminal seal. Use the reader on the
opening task. It closes on callback exit.
"""
function observations(f, feed::Feed, columns::Tuple{Vararg{Symbol}};
                      rows::Integer, blocks::Integer, live::Bool = false)
    has_bounded_observations() ||
        throw(VortexError("this provider lacks bounded observations"))
    !isempty(columns) && first(columns) === :timestamp && allunique(columns) ||
        throw(ArgumentError("expected unique observation columns beginning with :timestamp"))
    rows > 0 && blocks > 0 || throw(ArgumentError("expected positive row and block budgets"))
    names = String[String(column) for column in columns]
    fields = View.(names)
    return with_session() do session, err
        key = String(feed.name)
        dtype = Ref{Handle}(C_NULL)
        handle = GC.@preserve feed key names checked(err, @ccall libvortex.vx_observation_open(
            session::Handle, View(feed.dataset.path)::View, View(key)::View,
            fields::Ptr{View}, length(fields)::Csize_t, rows::Csize_t, blocks::Csize_t,
            live::Bool, dtype::Ref{Handle}, err::ErrorRef)::Handle)
        try
            schema = julia_type(dtype[]; raw_timestamps = true)
            types = map(live_type, fieldtypes(schema))
            R = NamedTuple{fieldnames(schema),Tuple{types...}}
            owner = TensorCursor(current_task(), handle, Tables.Schema(R), err, UInt(0))
            try
                return f(ObservationReader{R}(owner, Vector{View}(undef, length(fields)),
                                              Ref{ObservationRef}(), Ref{ObservationStats}(),
                                              false))
            finally
                owner.scan = C_NULL
            end
        finally
            @ccall libvortex.vx_observation_free(handle::Handle)::Cvoid
        end
    end
end

"""Return the one-based inclusive physical rows identified by the reference."""
observation_rows(reference::ObservationRef) = (Int(reference.words[1]) + 1):Int(reference.words[2])

"""
Return the visible, checkpointed, sealed and known durable row boundaries
from the original observation. Each value is the one-based ordinal of the
last row at that boundary, or zero if no row is known at that boundary.
"""
function observation_bounds(reference::ObservationRef)
    return (; visible = Int(reference.words[10]), checkpointed = Int(reference.words[3]),
            sealed = Int(reference.words[4]), durable = Int(reference.words[5]))
end

"""
Report reserved index and output bytes and cumulative reads without advancing
the reader. Decode workspace and live mappings are accounted for separately.
Manifest bytes exclude read-ahead. Payload bytes include file verification
and exclude planning and footers.
"""
function observation_stats(reader::ObservationReader)
    check_scan(reader.owner)
    @ccall libvortex.vx_observation_get_stats(
        reader.owner.scan::Handle, reader.stats::Ref{ObservationStats})::Cvoid
    return reader.stats[]
end

@inline function check_observation(reader::ObservationReader)
    check_scan(reader.owner)
    reader.borrowed && throw(ArgumentError("reader already has a borrowed observation"))
    return reader.owner
end

@inline function with_observation(f::F, reader::ObservationReader{R}, rows::Csize_t) where {F,R}
    rows > 0 || throw(VortexError("native provider returned an empty bounded observation"))
    owner = reader.owner
    reader.borrowed = true
    try
        lease = Lease(owner, owner.epoch)
        columns = map_fields(R) do i, T
            live_values(lease, field_type(T), reader.outputs[i], Int(rows))
        end
        return f(NamedTuple{fieldnames(R)}(columns), reader.reference[])
    finally
        owner.epoch += 1
        reader.borrowed = false
        @ccall libvortex.vx_observation_release(owner.scan::Handle)::Cvoid
    end
end

"""
    observe(f, reader; last)
    observe(f, reader, rows)
    observe(f, reader, first_ns, end_ns; predecessor = false)

Refresh and call `f(batch, reference)` with up to the latest `last` rows or
a nonempty one-based inclusive physical row range. Two integer timestamps select
a half-open interval in nanoseconds. Set `predecessor` to include one earlier
row if available. Return the callback result.
The projected columns are borrowed until the callback returns. Copy values
that must persist and keep the immutable reference for later verification.
Queries on the same reader require the prior callback to finish. Missing,
expired and over-budget intervals raise `VortexError`.
"""
@inline function observe(f::F, reader::ObservationReader; last::Integer) where {F}
    owner = check_observation(reader)
    last > 0 || throw(ArgumentError("expected a positive tail length"))
    rows = checked(owner.err, @ccall libvortex.vx_observation_tail(
        owner.scan::Handle, last::Csize_t, reader.outputs::Ptr{View},
        length(reader.outputs)::Csize_t, reader.reference::Ref{ObservationRef},
        owner.err::ErrorRef)::Csize_t)
    return with_observation(f, reader, rows)
end

@inline function observe(f::F, reader::ObservationReader, selection::UnitRange{Int}) where {F}
    owner = check_observation(reader)
    1 <= first(selection) <= last(selection) ||
        throw(ArgumentError("expected a nonempty one-based row range"))
    rows = checked(owner.err, @ccall libvortex.vx_observation_rows(
        owner.scan::Handle, (first(selection) - 1)::Csize_t, last(selection)::Csize_t,
        reader.outputs::Ptr{View}, length(reader.outputs)::Csize_t,
        reader.reference::Ref{ObservationRef}, owner.err::ErrorRef)::Csize_t)
    return with_observation(f, reader, rows)
end

@inline function observe(f::F, reader::ObservationReader, first_ns::Integer, end_ns::Integer;
                         predecessor::Bool = false) where {F}
    owner = check_observation(reader)
    first_ns < end_ns || throw(ArgumentError("expected an increasing time interval"))
    rows = checked(owner.err, @ccall libvortex.vx_observation_window(
        owner.scan::Handle, Int64(first_ns)::Int64, Int64(end_ns)::Int64,
        predecessor::Bool, reader.outputs::Ptr{View}, length(reader.outputs)::Csize_t,
        reader.reference::Ref{ObservationRef}, owner.err::ErrorRef)::Csize_t)
    return with_observation(f, reader, rows)
end

@inline function verify_observation(f::F, reader::ObservationReader, reference::ObservationRef,
                                    sealed::Bool) where {F}
    owner = check_observation(reader)
    reader.reference[] = reference
    rows = checked(owner.err, @ccall libvortex.vx_observation_verify(
        owner.scan::Handle, sealed::Bool, reader.outputs::Ptr{View},
        length(reader.outputs)::Csize_t, reader.reference::Ref{ObservationRef},
        owner.err::ErrorRef)::Csize_t)
    return with_observation(f, reader, rows)
end

"""
    reconcile(f, reader, reference)

Verify a prior selection against currently available rows with the same
projection, then call `f(batch, updated_reference)`. The updated reference
reflects current storage evidence. Changed or unverifiable data raises
`VortexError`. Borrows follow the lifetime of `observe`.
"""
@inline reconcile(f::F, reader::ObservationReader, reference::ObservationRef) where {F} =
    verify_observation(f, reader, reference, false)

"""
    reopen(f, reader, reference)

Verify a prior selection against sealed files with the same projection and
call `f(batch, updated_reference)`. Missing sealed support, changed data and
unverifiable selections raise `VortexError`. Borrows follow the lifetime of
`observe`.
"""
@inline reopen(f::F, reader::ObservationReader, reference::ObservationRef) where {F} =
    verify_observation(f, reader, reference, true)
