# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors

# Match vortex-stream's read_policy on the same sealed tmpfs recordings.
# Build vortex-ffi with the stream and allocation-count features.
import Vortex
import VortexStreams as VS
using Vortex: libvortex

native_allocations() = @ccall libvortex.vx_allocation_count()::Csize_t

function measure(f::F, expected, runs) where {F}
    samples = Vector{UInt64}(undef, runs)
    # Match read_policy. Let runtime setup threads run before warming on one CPU.
    sleep(0.005)
    for _ in 1:8
        @assert f() == expected
    end
    native_allocations()
    before = native_allocations()
    begin_ns = time_ns()
    bytes = @allocated for i in eachindex(samples)
        start = time_ns()
        @assert f() == expected
        samples[i] = time_ns() - start
    end
    elapsed = time_ns() - begin_ns
    allocations = native_allocations() - before
    @assert bytes == 0
    @assert allocations == 0 allocations
    # Preserve time order before computing percentiles, as in read_policy.
    if haskey(ENV, "VX_BENCH_SAMPLES")
        open(ENV["VX_BENCH_SAMPLES"], "w") do io
            for sample in samples
                println(io, sample)
            end
        end
    end
    sort!(samples)
    @assert runs >= 100
    print("runs=$runs ns=$elapsed allocations=$allocations julia_bytes=$bytes ",
          "p50=$(samples[cld(runs, 2)]) p99=$(samples[cld(99 * runs, 100)]) ",
          "max=$(last(samples)) ")
end

function reference(reader, lo, hi)
    values = Array{eltype(reader)}(undef, size(reader))
    rows = read!(reader, values, lo, hi)
    n = rows * prod(Base.front(size(reader)))
    data = view(vec(values), 1:n)
    widen = eltype(reader) === UInt16 ? UInt128 : Float64
    stats = (; count = n, min = minimum(data), max = maximum(data),
             sum = mapfoldl(widen, +, data; init = zero(widen)))
    energy = mapfoldl(abs2 ∘ Float64, +, data; init = 0.0)
    return rows, n * sizeof(eltype(reader)), stats, energy
end

function benchmark(index, name, mode, runs)
    lo = 1_000_000_000
    hi = name === :commands ? 1_256_000_000 : 1_100_000_000
    filter = Vortex.col(:quality) == 0
    rows, logical, stats, energy = VS.project(index, :payload; filter,
            max_rows = name === :commands ? 512 : 64) do reader
        reference(reader, lo, hi)
    end
    summary_blocks = mode === :rolling ? 2048 : 0
    sum_order = mode === :fast ? :fast : :ordered
    VS.project(index, :payload; filter, summary_blocks, sum_order) do reader
        w = VS.window(reader, lo, hi)
        if mode === :map
            measure(() -> mapreduce(abs2 ∘ Float64, +, w; init = 0.0), energy, runs)
        elseif mode === :callback
            measure(() -> mapreduce(x -> abs2(Float64(x)), +, w; init = 0.0), energy, runs)
        else
            @assert mode in (:ordered, :fast, :rolling)
            measure(() -> VS.summarize(w), stats, runs)
            if mode === :rolling
                @assert VS.block_counts(reader).summaries >= runs
            end
        end
        println("rows=$rows logical=$logical")
        flush(stdout)
    end
end

function trial(root, name, mode, runs)
    VS.has_window_reductions() || error("build the native query provider first")
    feed = VS.open_dataset(root)[Symbol(name)]
    VS.timeindex(feed; capacity = 4096) do index
        benchmark(index, Symbol(name), Symbol(mode), parse(Int, runs))
    end
end

if isempty(ARGS)
    for line in eachline(stdin)
        trial(split(line, '\t')...)
    end
else
    trial(ARGS...)
end
