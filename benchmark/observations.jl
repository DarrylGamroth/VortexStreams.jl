# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors

# Run with a stream-enabled provider and a tmpfs /dev/shm.
import Vortex
import VortexStreams as VS

function measure(f::F, label, expected) where {F}
    samples = Vector{UInt64}(undef, 501)
    @assert f() == expected
    bytes = @allocated for i in eachindex(samples)
        start = time_ns()
        result = f()
        samples[i] = time_ns() - start
        @assert result == expected
    end
    sort!(samples)
    @assert iszero(bytes)
    println((; label, p50_ns = Int(samples[251]), p99_ns = Int(samples[496]), bytes))
end

function benchmark(root)
    feed = VS.create_table(VS.create(root), :samples; ordinal = UInt64, value = UInt64)
    rows = 16 * 4096
    VS.record(feed; rows_per_file = 4096, block_rows = 32, time_bounds = true,
              coalesce = true, direct_io = false) do writer
        for start in 1:32:rows
            indices = start:(start + 31)
            Vortex.write(writer, (; timestamp = Int64.(indices), ordinal = UInt64.(indices),
                                  value = UInt64.(indices) .* UInt64(13)))
        end
    end
    fields = (:timestamp, :ordinal, :value)
    VS.observations(feed, fields; rows = 65, blocks = 256) do reader
        reference = VS.observe((_, cut) -> cut, reader, 18:18)
        last_value(batch, _) = batch.value[end]
        measure(() -> VS.observe(last_value, reader; last = 64), :tail, 13 * rows)
        measure(() -> VS.observe(last_value, reader, rows - 63, rows + 1;
                                 predecessor = true), :window, 13 * rows)
        measure(() -> VS.reconcile(last_value, reader, reference), :reconcile, 13 * 18)
        measure(() -> VS.reopen(last_value, reader, reference), :reopen, 13 * 18)
    end
end

mktempdir(benchmark, "/dev/shm")
