# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors

function replay_batch!(dest, reader, ids)
    VortexStreams.readrows!(dest, reader, ids)
    return nothing
end

function replay_origin(index)
    return VortexStreams.provenance(index, 1:2; calibration = 17, transform = 23)
end

@testset "Exposure intervals" begin
    a = VortexStreams.Exposure(1, 5, 2, 3, 0)
    b = VortexStreams.Exposure(5, 9, 3, 3, 1)
    @test VortexStreams.pair_status(a, b) == :valid
    @test VortexStreams.pair_status(a, VortexStreams.Exposure(5, 9, 4, 3, 1)) == :missing
    @test VortexStreams.pair_status(a, VortexStreams.Exposure(5, 9, 3, 4, 1)) == :generation
    @test VortexStreams.pair_status(a, VortexStreams.Exposure(5, 9, 3, 3, 2)) == :mixed
    avg = zeros(2)
    starts, stops = Int64[0, 2], Int64[2, 8]
    values = Float32[1 5; 2 6]
    @test VortexStreams.exposure_mean!(avg, a, starts, stops, values)
    @test avg == [4, 5]
    @test (@allocated VortexStreams.exposure_mean!(avg, a, starts, stops, values)) == 0
    starts[2] = 3
    @test !VortexStreams.exposure_mean!(avg, a, starts, stops, values)
end

@testset "Tiered and shuffled feed replay" begin
    mktempdir(ENV["VORTEX_TEST_URING_DIR"]) do root
        hot, cold, other = map(("hot", "cold", "other")) do name
            VortexStreams.create(joinpath(root, name); clock_id = 71)
        end
        feed = VortexStreams.create_table(hot, :frames; image = (UInt16, 2, 3, 2))
        VortexStreams.create_table(other, :labels; value = Float32)
        catalog = VortexStreams.catalog(hot, other)
        @test catalog.clock_id == 71
        @test catalog.feeds.frames == feed
        @test_throws Vortex.VortexError VortexStreams.catalog(hot, hot)
        @test_throws Vortex.VortexError VortexStreams.catalog(hot, VortexStreams.create(joinpath(root, "x")))
        images = reshape(UInt16.(1:192), 2, 3, 2, 16)
        opts = (; time_bounds = true, block_rows = 2, rows_per_file = 4, io_depth = 2,
                bit_width = (; image = 8), direct_io = false)
        VortexStreams.record(feed; opts...) do writer
            VortexStreams.archive(feed, cold; capacity = 8, keep = 2) do cursor
                @test !VortexStreams.poll!(cursor).finished
                for start in 1:2:15
                    rows = start:(start + 1)
                    Vortex.write(writer, (timestamp = collect(Int64, rows), image = images[:, :, :, rows]))
                    if iszero(last(rows) % 4)
                        timedwait(() -> VortexStreams.progress(writer).durable >= last(rows), 5.0) == :ok ||
                            error("archive seal timeout")
                        @test (@allocated VortexStreams.poll!(cursor)) == 0
                    end
                end
            end
        end
        VortexStreams.record(other[:labels]; block_rows = 2, rows_per_file = 2,
                      time_bounds = true, direct_io = false) do writer
            Vortex.write(writer, (timestamp = Int64[6, 8], value = Float32[1, 2]))
        end
        VortexStreams.timeindex(catalog; capacity = 8) do indices
            @test VortexStreams.candidate_files(indices, 2, 6) == (; frames = 1:2, labels = 1:0)
            @test (@allocated VortexStreams.candidate_files(indices, 2, 6)) == 0
        end
        @test islink(joinpath(hot.path, "frames", "data", "00000000000000000000.vortex"))
        @test VortexStreams.archive(VortexStreams.poll!, feed, cold; capacity = 8, keep = 2).finished
        for table in (feed, cold[:frames])
            VortexStreams.timeindex(table; capacity = 8) do index
                ref = replay_origin(index)
                @test VortexStreams.resolve_source(table, ref) == 1:2
                @test (@allocated replay_origin(index)) == 0
                region = (1:2, 2:3, 1:1)
                VortexStreams.batches(index, :image; region, capacity = 4) do reader
                    dest = zeros(UInt16, size(reader))
                    ids = [16, 1, 6, 1]
                    replay_batch!(dest, reader, ids)
                    @test dest == images[region..., ids]
                    @test (@allocated replay_batch!(dest, reader, ids)) == 0
                    @test_throws BoundsError replay_batch!(dest, reader, [0, 1, 2, 3])
                end
                if isdefined(@__MODULE__, :CUDA)
                    VortexStreams.gpu_batches(index, :image; region, capacity = 4) do reader
                        dest = CUDA.zeros(UInt16, size(reader))
                        ids = [16, 1, 6, 1]
                        replay_batch!(dest, reader, ids)
                        @test Array(dest) == images[region..., ids]
                        @test (@allocated replay_batch!(dest, reader, ids)) == 0
                    end
                end
            end
        end
    end
end
