# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors

# Run between the Rust interop example's write and verify commands.
using Test
import Tables
import Vortex
import VortexStreams

@testset "Rust to Julia to Rust" begin
    dataset = VortexStreams.open_dataset(only(ARGS))
    camera = dataset[:camera]
    @test VortexStreams.clock_id(camera) == 42
    @test Tables.schema(camera).names == (:timestamp, :image)
    ticks, images = VortexStreams.timeline(camera) do timeline
        @test VortexStreams.finished(timeline)
        window = VortexStreams.window(timeline)
        return Vortex.read(window, :timestamp), Vortex.read(window, :image)
    end
    @test ticks == collect(Int64, -2:2)
    @test images == reshape(UInt16.(1:30), 2, 3, 5)
    # Exercise the general file scanner independently of the manifest reader.
    data = joinpath(only(ARGS), "camera", "data")
    files = filter(endswith(".vortex"), readdir(data; join = true))
    @test length(files) == 2
    scanned = Vortex.read(files; select = :image)
    @test stack(scanned.image) == images

    if Vortex.capabilities().duckdb === true
        # Scan the standalone Rust writer's packed tensor on both sides of a seal.
        VortexStreams.timeindex(camera; capacity = 4) do index
            pixels = UInt16[]
            sql = "SELECT image[1] AS pixel FROM feed ORDER BY timestamp"
            VortexStreams.query(index, -1, 3, sql) do batch
                append!(pixels, batch.pixel)
            end
            @test pixels == images[1, 1, 2:5]
        end
    end

    derived = VortexStreams.create_table(dataset, :derived; total = UInt32,
                                         image = (UInt16, 2, 3))
    totals = UInt32.(vec(sum(images; dims = (1, 2))))
    VortexStreams.record(derived; rows_per_file = 4, block_rows = 2, slots = 4,
                         time_bounds = true, bit_width = (; image = 8)) do writer
        for first in 1:2:length(ticks)
            rows = first:min(first + 1, length(ticks))
            Vortex.write(writer, (; timestamp = ticks[rows], total = totals[rows],
                                  image = images[:, :, rows]))
        end
    end

    VortexStreams.timeindex(derived; capacity = 4) do index
        region = (1:2, 2:3)
        VortexStreams.batches(index, :image; region, capacity = 3) do reader
            ids = [5, 1, 5]
            crop = zeros(UInt16, size(reader))
            VortexStreams.readrows!(crop, reader, ids)
            @test crop == images[region..., ids]
            @test (@allocated VortexStreams.readrows!(crop, reader, ids)) == 0
        end
    end
end
