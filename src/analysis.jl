# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors

"""
    locate(snapshot, tick; direction = :nearest, tolerance = 0)

Find a sample within an inclusive tolerance in source ticks, or return missing.
Dense rows are one-based and source sequences zero-based. Prefer earlier ticks
on ties, then lower source sequences. No monotonicity across blocks is assumed.
"""
function locate(s::Recording, tick::Integer; direction::Symbol = :nearest,
                tolerance::Integer = 0)
    code = direction === :nearest ? 0 : direction === :previous ? -1 :
        direction === :next ? 1 : throw(ArgumentError("invalid direction"))
    tolerance >= 0 || throw(ArgumentError("negative tolerance"))
    out = Ref{NTuple{3,UInt64}}()
    found = @ccall libvortex.vx_record_locate(
        s.runs::Ptr{SampleRun}, length(s.runs)::Csize_t, Int64(tick)::Int64, code::Cint,
        UInt64(tolerance)::UInt64, out::Ref{NTuple{3,UInt64}}, C_NULL::Ptr{Handle})::Cint
    found >= 0 || throw(VortexError("invalid recording clock metadata"))
    iszero(found) && return missing
    row, sequence, time = out[]
    return (; row = Base.checked_add(Int(row), 1), sequence, tick = reinterpret(Int64, time))
end

"""Fill one dense row range per matching run in the half-open tick window
[lo, hi). Return the number of ranges written. Reserve length(s.runs) slots."""
function time_ranges!(out::Vector{UnitRange{Int}}, s::Recording, lo::Integer, hi::Integer)
    lo <= hi || throw(ArgumentError("reversed clock range"))
    length(out) >= length(s.runs) || throw(DimensionMismatch("short range buffer"))
    first_tick = max(Int128(lo), typemin(Int64))
    stop = min(Int128(hi), Int128(typemax(Int64)) + 1)
    first_tick >= stop && return 0
    count = @ccall libvortex.vx_record_ranges(
        s.runs::Ptr{SampleRun}, length(s.runs)::Csize_t, first_tick::Int64,
        (stop - 1)::Int64, out::Ptr{UnitRange{Int}})::Int
    count >= 0 || throw(VortexError("invalid recording clock metadata"))
    return count
end

"""One affine clock calibration on a closed source-tick interval. The
anchor is the destination tick at the first source tick. The positive
slope is destination ticks per source tick. Uncertainty is in destination
ticks and includes any rounding error."""
struct ClockSegment
    valid::UnitRange{Int64}
    anchor::Int64
    slope::Rational{Int64}
    uncertainty::UInt64

    function ClockSegment(valid::UnitRange, anchor::Integer, slope::Rational,
                          uncertainty::Integer = 0)
        !isempty(valid) && 0 < slope && isfinite(slope) && uncertainty >= 0 ||
            throw(ArgumentError("invalid clock segment"))
        new(Int64(first(valid)):Int64(last(valid)), Int64(anchor),
            convert(Rational{Int64}, slope), UInt64(uncertainty))
    end
end

"""An explicit, versioned piecewise mapping between two recording clocks.
Gaps in calibration are permitted. Segments must be ordered and disjoint."""
struct ClockMap
    source::NTuple{3,UInt64}
    target::NTuple{3,UInt64}
    version::UInt64
    segments::Vector{ClockSegment}

    function ClockMap(source::Recording, target::Recording, version::Integer,
                      segments::AbstractVector{ClockSegment})
        version > 0 && !iszero(source.clock[1]) && !iszero(target.clock[1]) ||
            throw(ArgumentError("expected identified clocks and a positive version"))
        data = collect(segments)
        for i in 2:length(data)
            last(data[i - 1].valid) < first(data[i].valid) ||
                throw(ArgumentError("overlapping clock segments"))
        end
        new(source.clock, target.clock, UInt64(version), data)
    end
end

"""Map an exact source tick. Round to nearest with earlier ties. Never
extrapolate beyond calibrated intervals."""
function calibrate(mapping::ClockMap, tick::Integer)
    result = Ref{NTuple{2,UInt64}}()
    status = @ccall libvortex.vx_clock_calibrate(
        mapping.segments::Ptr{ClockSegment}, length(mapping.segments)::Csize_t,
        tick::Int64, result::Ref{NTuple{2,UInt64}})::Cint
    iszero(status) && return missing
    status > 0 || throw(OverflowError("calibrated tick exceeds Int64"))
    target, uncertainty = result[]
    return (; tick = reinterpret(Int64, target), uncertainty)
end

function align_sample(right, tick, mapping, direction, tolerance)
    target = isnothing(mapping) ? (; tick, uncertainty = UInt64(0)) : calibrate(mapping, tick)
    ismissing(target) && return (; match = missing, quality = :uncalibrated)
    target.uncertainty > tolerance && return (; match = missing, quality = :uncertain)
    match = locate(right, target.tick; direction, tolerance = tolerance - target.uncertainty)
    return (; match, quality = ismissing(match) ? :unmatched : :matched)
end

"""Create a Tables.jl row table for two sensors. Require a shared clock and
epoch or an explicit calibration. Tolerance includes calibration uncertainty.
Direction applies to the nominal mapped timestamp."""
function align_samples(left::Recording, right::Recording; direction::Symbol = :nearest,
                       tolerance::Integer = 0, mapping::Union{Nothing,ClockMap} = nothing)
    if isnothing(mapping)
        left.clock == right.clock && !iszero(left.clock[1]) ||
            throw(ArgumentError("expected a shared clock and epoch"))
    else
        left.clock == mapping.source && right.clock == mapping.target ||
            throw(ArgumentError("clock mapping does not match this recording pair"))
    end
    tolerance >= 0 || throw(ArgumentError("negative tolerance"))
    version = isnothing(mapping) ? UInt64(0) : mapping.version
    return [(; sequence = r.sequence + UInt64(i), tick = t, version,
             align_sample(right, t, mapping, direction, UInt64(tolerance))...)
            for r in left.runs for i in 0:(Int(r.rows) - 1)
            for t in (Int64(Int128(r.tick) + Int128(i) * r.step),)]
end

"""Combine unsigned reductions. The empty region is represented by nothing."""
function combine(a, b)
    isnothing(a) && return b
    isnothing(b) && return a
    return (; count = Base.checked_add(a.count, b.count),
            min = min(a.min, b.min), max = max(a.max, b.max),
            sum = Base.checked_add(a.sum, b.sum))
end

"""Reduce all unsigned tensor elements in a contiguous range of samples.
Uses exact UInt128 sums and returns nothing for an empty region."""
function summarize(a::TensorFile{T}, rows::AbstractUnitRange{Int}) where {T<:Unsigned}
    check_file(a)
    checkindex(Bool, Base.OneTo(last(size(a))), rows) || throw(BoundsError(a, rows))
    isempty(rows) && return nothing
    width = prod(Base.front(size(a)))
    out = Ref{NTuple{4,UInt64}}()
    result = nothing
    a.busy = true
    try
        for block in (searchsortedfirst(a.offsets, first(rows)) - 1):(
                     searchsortedfirst(a.offsets, last(rows)) - 1)
            column = load_block!(a, block)
            skip = max(first(rows) - 1 - a.offsets[block], 0)
            n = min(last(rows), a.offsets[block + 1]) - a.offsets[block] - skip
            count = Base.checked_mul(n, width)
            offset = Base.checked_mul(skip, width)
            0 < count <= length(column.children) - offset || throw(VortexError("invalid region"))
            ptr = column.children.data + offset * sizeof(T)
            ok = GC.@preserve a @ccall libvortex.vx_tensor_summary(
                ptr::Ptr{UInt8}, count::Csize_t, sizeof(T)::Csize_t,
                out::Ref{NTuple{4,UInt64}})::Bool
            ok || throw(VortexError("invalid reduction input"))
            low, high, lower, upper = out[]
            result = combine(result, (; count, min = T(low), max = T(high),
                                       sum = UInt128(upper) << 64 | UInt128(lower)))
        end
        return result
    finally
        a.busy = false
    end
end

"""Return stable, disjoint sample ranges for a pinned recording, one per
file. Use each range once when combining results."""
function partitions(s::Recording)
    ranges = Vector{UnitRange{Int}}(undef, s.files)
    start = 1
    stop = 0
    for run in s.runs
        iszero(run.offset) && (start = stop + 1)
        stop = Base.checked_add(stop, Int(run.rows))
        ranges[Int(run.file) + 1] = start:stop
    end
    return ranges
end

struct ReductionJob
    path::String
    generation::UInt64
    column::Symbol
    file::Int
    rows::UnitRange{Int}
end

function reduce_file(job::ReductionJob)
    path = joinpath(job.path, lpad(job.file - 1, 20, '0') * ".vortex")
    result = open_tensor(path, job.column) do a
        last(size(a)) == length(job.rows) || throw(VortexError("partition length changed"))
        summarize(a, 1:length(job.rows))
    end
    return (; job, result)
end

"""
    summarize(snapshot, column; executor = map, concurrency = 1)

Reduce unsigned tensors by immutable file partition on a shared filesystem.
Pass Distributed.pmap or a compatible executor to distribute work. Load Vortex
on all workers first. Results are merged in file order. The executor can retry
a partition, but conflicting, missing or foreign results fail the reduction.
Task management and file opens allocate outside the warmed cursor API.
"""
function summarize(s::Recording, column::Symbol; executor = map, concurrency::Int = 1)
    concurrency > 0 || throw(ArgumentError("expected positive concurrency"))
    ranges = partitions(s)
    result = nothing
    for group in Iterators.partition(eachindex(ranges), concurrency)
        jobs = [ReductionJob(s.path, s.generation, column, i, ranges[i]) for i in group]
        outputs = executor(reduce_file, jobs)
        accepted = Dict{Int,NamedTuple}()
        for output in outputs
            job, value = output.job, output.result
            i = job.file
            i in group && job == jobs[i - first(group) + 1] ||
                throw(VortexError("foreign reduction job"))
            get!(accepted, i, value) == value || throw(VortexError("conflicting reduction"))
        end
        length(accepted) == length(jobs) || throw(VortexError("missing reduction"))
        for i in group
            result = combine(result, accepted[i])
        end
    end
    return result
end
