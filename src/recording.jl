# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors

mutable struct Recorder{Names,C}
    handle::Handle
    const columns::C
    const rows::Int
    const task::Task
    const err::Base.RefValue{Handle}
    const buffers::Vector{View}
    const counts::Vector{UInt64}
    epoch::UInt
    filling::Bool
end

Base.deepcopy_internal(::Recorder, ::IdDict) = throw(ArgumentError("cannot copy a recorder"))

function check_recorder(w)
    current_task() === w.task || throw(ArgumentError("use the opening task"))
    w.handle != C_NULL || throw(ArgumentError("closed recorder"))
    w.filling && throw(ArgumentError("already filling a block"))
end

"""
    recording_capacity(feed_or_examples; rate_hz, seconds, rows_per_file,
                       block_rows = 32, slots = 4, bit_width = (;), io_depth = 8)

Plan a fixed-encoding feed or tensor recording without opening a destination.
Rates are bytes per second. Storage includes page padding, footers and manifest
records. The recording estimate rounds up to whole files and excludes temporary
lookahead files, the catalog and filesystem overhead. `buffer_ns` assumes all
input slots are free. Planning allocates. Use integer rates and durations.
"""
recording_capacity(examples::NamedTuple; kwargs...) =
    plan_recording(examples, false; kwargs...)

function plan_recording(examples, timed; rate_hz::Integer, seconds::Integer,
                        rows_per_file::Integer, block_rows::Integer = 32,
                        slots::Integer = 4, bit_width = (;),
                        io_depth::Integer = 8, compression = (;), coalesce::Bool = false)
    rate_hz > 0 && seconds > 0 || throw(ArgumentError("expected positive rate and duration"))
    1 <= slots <= 65536 || throw(ArgumentError("invalid input pool size"))
    _, total, n, _, _, empty, bits = writer_plan(
        nothing, examples, nothing, rows_per_file, bit_width, block_rows, io_depth;
        column_schema = timed ? empty_feed_column : nothing)
    return with_session() do session, err
        schema = table_array(session, empty, err)
        out = Vector{UInt64}(undef, 8)
        specs = column_encodings(examples, compression, coalesce)
        if isnothing(specs)
            checked(err, @ccall libvortex.vx_recording_capacity(
                session::Handle, schema::Handle, total::Csize_t, n::Csize_t,
                bits::Ptr{UInt8}, length(bits)::Csize_t, io_depth::Csize_t, slots::Csize_t,
                rate_hz::UInt64, seconds::UInt64, out::Ptr{UInt64}, err::ErrorRef)::Cint)
        else
            GC.@preserve compression checked(err, @ccall libvortex.vx_recording_capacity_encoded(
                session::Handle, schema::Handle, total::Csize_t, n::Csize_t,
                bits::Ptr{UInt8}, length(bits)::Csize_t, io_depth::Csize_t, slots::Csize_t,
                rate_hz::UInt64, seconds::UInt64, out::Ptr{UInt64},
                specs::Ptr{ColumnEncoding}, coalesce::Bool, err::ErrorRef)::Cint)
        end
        return (; seconds = UInt64(seconds), expected_rows = out[1],
                input_bytes_per_second = out[2], storage_bytes_per_second = out[3],
                file_bytes = out[4], recording_bytes = out[5], input_pool_bytes = out[6],
                registered_bytes = out[7], buffer_ns = out[8])
    end
end

"""Sample all slots available to nonblocking offers."""
function available_slots(w::Recorder)
    check_recorder(w)
    return Int(@ccall libvortex.vx_recorder_available_slots(w.handle::Handle)::Csize_t)
end

"""
    qualifies(plan, counts; elapsed_ns, max_drain_ns)

Check the final counts returned by `record` against a `recording_capacity` plan.
Measure from the first scheduled offer through drain, excluding setup. The run
must span the planned duration, stay within the extra drain budget, reject
nothing and durably record every requested row. Pace offers independently.
"""
function qualifies(plan, counts; elapsed_ns::Integer, max_drain_ns::Integer)
    elapsed_ns >= 0 && max_drain_ns >= 0 || throw(ArgumentError("negative interval"))
    words = (counts.accepted, counts.released, counts.written, counts.published,
             counts.durable, counts.rejected)
    return @ccall libvortex.vx_recording_qualifies(
        words::Ref{NTuple{6,UInt64}}, plan.expected_rows::UInt64, plan.seconds::UInt64,
        elapsed_ns::UInt64, max_drain_ns::UInt64)::Bool
end

"""Return conservative sample counts. Only synced files advance the durable boundary."""
function progress(w::Recorder)
    check_recorder(w)
    c = w.counts
    @ccall libvortex.vx_recorder_counts(w.handle::Handle, c::Ptr{UInt64})::Cvoid
    return (; accepted = c[1], released = c[2], written = c[3], published = c[4],
            durable = c[5], rejected = c[6])
end

"""Advance the source sequence for a known interval of missed samples."""
function reject!(w::Recorder, rows::Integer = w.rows)
    check_recorder(w)
    rows > 0 || throw(ArgumentError("expected positive gap"))
    checked(w.err, @ccall libvortex.vx_recorder_reject(
        w.handle::Handle, UInt64(rows)::UInt64, w.err::ErrorRef)::Cint)
    return nothing
end

struct InputBlock{T,N,W} <: AbstractArray{T,N}
    owner::W
    epoch::UInt
    ptr::Ptr{T}
    dims::NTuple{N,Int}
end

Base.size(x::InputBlock) = x.dims
Base.IndexStyle(::Type{<:InputBlock}) = IndexLinear()

function check_input_block(x)
    w = x.owner
    current_task() === w.task && w.filling && w.epoch == x.epoch && w.handle != C_NULL ||
        throw(ArgumentError("expired input block"))
end

# A native producer may borrow the address synchronously. Never retain it
# beyond the current lease, including on cancellation or callback failure.
@inline function Base.pointer(x::InputBlock)
    check_input_block(x)
    return x.ptr
end

@inline function Base.getindex(x::InputBlock, i::Int)
    check_input_block(x)
    @boundscheck checkbounds(x, i)
    return unsafe_load(x.ptr, i)
end

@inline function Base.setindex!(x::InputBlock{T}, value, i::Int) where {T}
    v = convert(T, value)
    check_input_block(x)
    @boundscheck checkbounds(x, i)
    unsafe_store!(x.ptr, v, i)
    return x
end

@inline function input_block(w, c::WriteColumn{T,N}, buffer, n) where {T,N}
    buffer.len == Base.checked_mul(sizeof(T), Base.checked_mul(c.width, w.rows)) ||
        throw(VortexError("unexpected recorder input length"))
    return InputBlock{T,N + 1,typeof(w)}(w, w.epoch, Ptr{T}(buffer.ptr), (c.shape..., n))
end

"""
    acquire!(f, recorder, tick; step = 1, rows = recorder.rows, wait = true)

Fill every element of each named tensor in the callback. Views and any raw
addresses borrowed via pointer expire on return. Complete all native writes and
device fences before leaving the callback, including on errors.
Return true after successful admission. With wait=false a full queue skips the
callback, counts the rejected samples and returns false. A short block closes
admission. A throwing callback cancels its reservation and leaves the sequence
unchanged. Ticks are exact integers in the recording clock.
"""
@inline function acquire!(f::F, w::Recorder{Names,C}, tick::Union{Nothing,Integer} = nothing;
                          step::Integer = 1, rows::Integer = w.rows,
                          wait::Bool = true) where {F,Names,C}
    check_recorder(w)
    0 < rows <= w.rows && step > 0 || throw(ArgumentError("invalid run"))
    timed = isempty(first(w.columns).shape)
    timed == isnothing(tick) || throw(ArgumentError("supply ticks only for tensor recordings"))
    timed && step != 1 && throw(ArgumentError("feed timestamps are explicit"))
    n, t, s = Int(rows), Int64(something(tick, 0)), Int64(step)
    Int128(t) + Int128(n - 1) * s <= typemax(Int64) || throw(ArgumentError("tick overflow"))
    available = checked(w.err, @ccall libvortex.vx_recorder_reserve(
        w.handle::Handle, wait::Bool, w.buffers::Ptr{View}, length(w.buffers)::Csize_t,
        w.err::ErrorRef)::Cint)
    if iszero(available)
        reject!(w, n)
        return false
    end
    w.epoch += 1
    w.filling = true
    submitted = false
    try
        fields = map_fields(C) do i, _
            # Keep each heterogeneous column index constant on Julia 1.10.
            @inline
            input_block(w, w.columns[i], w.buffers[i], n)
        end
        f(NamedTuple{Names}(fields))
        w.filling = false
        checked(w.err, @ccall libvortex.vx_recorder_submit(
            w.handle::Handle, n::Csize_t, t::Int64, s::Int64, w.err::ErrorRef)::Cint)
        submitted = true
    finally
        w.filling = false
        if !submitted
            @ccall libvortex.vx_recorder_cancel(w.handle::Handle)::Cvoid
        end
    end
    return true
end

function copy_input!(dest, x::Array)
    GC.@preserve x unsafe_copyto!(dest.ptr, pointer(x), length(x))
    return nothing
end

function copy_input!(dest, x::TensorSource)
    check_input(nothing, x)
    bytes = Base.checked_mul(length(dest), sizeof(eltype(dest)))
    err = dest.owner.err
    checked(err, @ccall libvortex.vx_tensor_source_copy(
        x.handle::Handle, dest.ptr::Ptr{UInt8}, bytes::Csize_t, err::ErrorRef)::Cint)
    return nothing
end

"""Copy one ready block into a recorder. Source memory is reusable on return."""
function write(w::Recorder{Names}, data::NamedTuple, tick::Union{Nothing,Integer} = nothing;
               step::Integer = 1, wait::Bool = true) where {Names}
    keys(data) == Names || throw(ArgumentError("unexpected columns"))
    rows = last(size(first(data)))
    foreach_column(w.columns, data) do c, x
        check_column(nothing, c, x, rows)
    end
    return acquire!(w, tick; rows, step, wait) do dest
        foreach_column(copy_input!, values(dest), data)
    end
end

# Mirrors vx_recorder_config. The encoder owns the ring for the whole recording.
struct RecorderConfig
    rows::Csize_t
    block_rows::Csize_t
    depth::Csize_t
    slots::Csize_t
    threads::Csize_t
    checkpoint_files::Csize_t
    live_blocks::Csize_t
    history_blocks::Csize_t
    direct::Bool
    sync::Bool
    adaptive::Bool
    prepare_next::Bool
end

"""
    record(f, directory, examples; rows_per_file, block_rows = 32, slots = 4,
           threads = 1, prepare_next = false, checkpoint_files = 1, worker_cpus = (),
           clock_id = 0, epoch = 0,
           ticks_per_second = 1_000_000_000, ...)

Create a Linux recording in an existing empty directory. Use acquire! for
writer-owned storage or write for dense host and mapped inputs. Normal return
drains the workers and returns final progress. An exception aborts the pending
tail. Use a new directory for every recording. Zero is a local, unspecified
clock identity. With adaptive=true reserve at least one file of slots. Files
that exceed a declared bit width are stored raw. Fixed widths reject overflow.
Specify matching nonzero IDs for synchronized sources.

Use `compression = (; image = VortexStreams.lowbits(12), id = VortexStreams.delta(8))`
to set numeric plans by name. Other fields retain their `bit_width` or raw default.
Set `coalesce = true` to share output pages between small columns. Pass the
same settings to `recording_capacity`. Use fixed plans for live checkpoints.

Use threads > 1 to parallelize compression and page checksums. Setting
prepare_next=true reserves space for one more file. With sync=true, files
are individually synced before publication. Directory and manifest checkpoints
advance durable every checkpoint_files files and at clean stop. Optional
worker_cpus lists distinct Linux CPU IDs for the encoder participants followed
by one for preparation and publication. The calling task keeps its affinity.
"""
function record(f, directory::AbstractString, examples::NamedTuple; kwargs...)
    return record_impl(f, directory, examples, false; kwargs...)
end

function record_impl(f, directory, examples, timed;
                rows_per_file::Integer, block_rows::Integer = 32, slots::Integer = 4,
                bit_width = (;), io_depth::Integer = 8,
                compression = (;), coalesce::Bool = false,
                direct_io::Bool = true,
                sync::Bool = true, adaptive::Bool = false, threads::Integer = 1,
                prepare_next::Bool = false, checkpoint_files::Integer = 1,
                worker_cpus = (), clock_id::Integer = 0, epoch::Integer = 0,
                ticks_per_second::Integer = 1_000_000_000, live_blocks::Integer = 0,
                history_blocks::Integer = 0, time_bounds::Bool = false)
    time_bounds && !timed && throw(ArgumentError("time bounds require a timestamped feed"))
    0 <= history_blocks && (iszero(history_blocks) || live_blocks > 0) ||
        throw(ArgumentError("shared history requires live checkpoints"))
    live_blocks >= 0 || throw(ArgumentError("negative live checkpoint interval"))
    iszero(live_blocks) || timed && !adaptive ||
        throw(ArgumentError("live checkpoints require a fixed-encoding feed"))
    1 <= threads <= 64 || throw(ArgumentError("invalid encoder thread count"))
    checkpoint_files > 0 && (sync || checkpoint_files == 1) ||
        throw(ArgumentError("invalid checkpoint interval"))
    isempty(worker_cpus) || length(worker_cpus) == threads + 1 ||
        throw(ArgumentError("expected threads + 1 worker CPUs"))
    cpus = collect(Csize_t, worker_cpus)
    1 <= slots <= 65536 || throw(ArgumentError("invalid input pool size"))
    _, total, n, names, columns, empty, bits = writer_plan(
        nothing, examples, nothing, rows_per_file, bit_width, block_rows, io_depth;
        column_schema = timed ? empty_feed_column : nothing)
    path = abspath(directory)
    clock = UInt64[clock_id, epoch, ticks_per_second]
    return with_session() do session, err
        schema = table_array(session, empty, err)
        config = RecorderConfig(total, n, io_depth, slots, threads, checkpoint_files,
                                live_blocks, history_blocks, direct_io, sync, adaptive,
                                prepare_next)
        specs = column_encodings(examples, compression, coalesce)
        handle = if isnothing(specs)
            GC.@preserve path checked(err, @ccall libvortex.vx_recorder_open_configured(
                session::Handle, View(path)::View, schema::Handle, bits::Ptr{UInt8},
                length(bits)::Csize_t, clock::Ptr{UInt64}, cpus::Ptr{Csize_t},
                length(cpus)::Csize_t, config::Ref{RecorderConfig}, err::ErrorRef)::Handle)
        else
            GC.@preserve path compression checked(err, @ccall libvortex.vx_recorder_open_encoded(
                session::Handle, View(path)::View, schema::Handle, bits::Ptr{UInt8},
                length(bits)::Csize_t, clock::Ptr{UInt64}, cpus::Ptr{Csize_t},
                length(cpus)::Csize_t, config::Ref{RecorderConfig},
                specs::Ptr{ColumnEncoding}, coalesce::Bool, err::ErrorRef)::Handle)
        end
        return with_recorder(f, handle, err, names, columns, n, time_bounds)
    end
end

function with_recorder(f, handle, err, names, columns, n, time_bounds)
    try
        if time_bounds
            checked(err, @ccall libvortex.vx_recorder_time_bounds(
                handle::Handle, err::ErrorRef)::Cint)
        end
        w = Recorder{names,typeof(columns)}(handle, columns, n, current_task(), err,
            Vector{View}(undef, length(columns)), zeros(UInt64, 6), UInt(0), false)
        try
            f(w)
            checked(err, @ccall libvortex.vx_recorder_finish(handle::Handle, err::ErrorRef)::Cint)
            return progress(w)
        finally
            w.handle = C_NULL
        end
    finally
        @ccall libvortex.vx_recorder_free(handle::Handle)::Cvoid
    end
end

struct SampleRun
    file::UInt64
    offset::UInt64
    sequence::UInt64
    rows::UInt64
    tick::Int64
    step::Int64
end

struct Recording
    path::String
    clock::NTuple{3,UInt64}
    files::Int
    runs::Vector{SampleRun}
    stop::Union{Nothing,UInt64}
    valid_bytes::UInt64
    bytes::UInt64
    sync::Bool
    generation::UInt64
end

"""Read the sealed prefix without modifying any files. A missing stop indicates
an open or interrupted session. Compare valid_bytes with bytes for unsealed data."""
function snapshot(directory::AbstractString)
    path = abspath(directory)
    err = ErrorRef(C_NULL)
    meta = zeros(UInt64, 11)
    handle = GC.@preserve path checked(err, @ccall libvortex.vx_record_snapshot_open(
        View(path)::View, meta::Ptr{UInt64}, err::ErrorRef)::Handle)
    try
        runs = Vector{SampleRun}(undef, meta[5])
        @ccall libvortex.vx_record_snapshot_runs(handle::Handle, runs::Ptr{SampleRun})::Cvoid
        stop = iszero(meta[6]) ? nothing : meta[7]
        return Recording(path, (meta[1], meta[2], meta[3]), Int(meta[4]), runs, stop,
                         meta[8], meta[9], !iszero(meta[10]), meta[11])
    finally
        @ccall libvortex.vx_record_snapshot_free(handle::Handle)::Cvoid
    end
end

"""
    replicate([f], snapshot, destination_url; max_object_bytes = 256 * 2^20)

Copy a synced generation to a dedicated object-store prefix. The optional
zero-argument callback runs while a native worker copies one file at a time.
Wait for byte verification and create-only manifest publication before returning.
Retry the same immutable generation and prefix after interruption. Use a new
prefix for a different generation. This operation allocates outside capture.
"""
function replicate(f, s::Recording, destination::AbstractString;
                   max_object_bytes::Integer = 256 * 2^20)
    s.sync || throw(ArgumentError("replication requires synced data"))
    max_object_bytes > 0 || throw(ArgumentError("expected a positive object budget"))
    url = String(destination)
    err = ErrorRef(C_NULL)
    task = GC.@preserve s url checked(err, @ccall libvortex.vx_replica_start(
        View(s.path)::View, View(url)::View, s.valid_bytes::UInt64, s.generation::UInt64,
        UInt64(max_object_bytes)::UInt64, err::ErrorRef)::Handle)
    try
        return f()
    finally
        checked(err, @ccall libvortex.vx_replica_join(task::Handle, err::ErrorRef)::Cint)
    end
end

replicate(s::Recording, url::AbstractString; kwargs...) = replicate(() -> nothing, s, url; kwargs...)

"""Check the pinned manifest generation and every file byte against its
recorded XXH64 checksum. This cold operation reads the whole recording."""
function verify(s::Recording)
    err = ErrorRef(C_NULL)
    GC.@preserve s checked(err, @ccall libvortex.vx_record_verify(
        View(s.path)::View, s.valid_bytes::UInt64, s.generation::UInt64, err::ErrorRef)::Cint)
    return true
end

"""Preview the recoverable prefix, known source gaps and unclaimed paths.
Never modify the recording. Run after capture stops for a stable inventory."""
function recovery_report(s::Recording)
    gaps = UnitRange{UInt64}[]
    next = UInt64(0)
    for run in s.runs
        next < run.sequence && push!(gaps, next:(run.sequence - 1))
        next = run.sequence + run.rows
    end
    if !isnothing(s.stop) && s.stop > next
        push!(gaps, next:(s.stop - 1))
    end
    published = Set(recording_file(s, i) for i in 1:s.files)
    orphans = [file for file in readdir(s.path; join = true)
               if endswith(file, ".vortex") && file ∉ published]
    stage = joinpath(s.path, ".pending")
    pending = isdir(stage) ? readdir(stage; join = true) : String[]
    return (; files = s.files, rows = sum(r -> r.rows, s.runs; init = UInt64(0)),
            gaps, clean = !isnothing(s.stop) && s.bytes == s.valid_bytes,
            unknown_tail = isnothing(s.stop), unsealed_bytes = s.bytes - s.valid_bytes,
            orphans, pending)
end
