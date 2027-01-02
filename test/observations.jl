# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors

function bounded_tail_sample(reader)
    return VortexStreams.observe(reader; last = 2) do batch, reference
        return (last(VortexStreams.observation_rows(reference)), batch.id[end],
                batch.image[end][2, 3])
    end
end

@testset "Bounded observations" begin
    VS = VortexStreams
    mktempdir(ENV["VORTEX_TEST_URING_DIR"]) do root
        dataset = VS.create(root)
        camera = VS.create_table(dataset, :camera; id = UInt32, image = (UInt16, 2, 3))
        fields = (:timestamp, :id, :image)
        if !haskey(ENV, "VORTEX_LIBRARY")
            @test VS.has_bounded_observations()
        end
        if !VS.has_bounded_observations()
            @test_throws Vortex.VortexError VS.observations(identity, camera, fields;
                                                          rows = 2, blocks = 2)
            return
        end

        @test_throws ArgumentError VS.observations(identity, camera, (:id,); rows = 2, blocks = 2)
        @test_throws Vortex.VortexError VS.observations(identity, camera, fields;
                                                      rows = 2, blocks = 2)
        images = reshape(UInt16.(1:66), 2, 3, 11)
        VS.record(camera; block_rows = 2, rows_per_file = 4, time_bounds = true,
                  direct_io = false) do writer
            for start in 1:2:11
                rows = start:min(start + 1, 11)
                Vortex.write(writer, (timestamp = Int64.(rows), id = UInt32.(rows),
                                      image = images[:, :, rows]))
            end
        end

        reference, closed = VS.observations(camera, fields; rows = 2, blocks = 4) do reader
            @test Tables.schema(reader).names == fields
            first_stats = VS.observation_stats(reader)
            reference, borrow = VS.observe(reader, 2:3) do batch, selection
                @test VS.observation_rows(selection) == 2:3
                @test VS.observation_bounds(selection).sealed >= 3
                @test batch.timestamp == [2, 3]
                @test batch.id == UInt32[2, 3]
                @test Vortex.tensorview(batch.image) == images[:, :, 2:3]
                @test_throws ArgumentError VS.observe(identity, reader, 3:3)
                @test batch.id[1] == 2
                return selection, batch.id
            end
            @test_throws ArgumentError borrow[1]
            @test_throws ArgumentError VS.observe(identity, reader, 1:0)
            @test_throws Vortex.VortexError VS.observe(identity, reader, 1:3)
            @test_throws Vortex.VortexError VS.observe(identity, reader, 12:12)
            @test_throws ErrorException VS.observe(reader, 1:1) do _, _
                error("consumer stopped")
            end
            @test VS.observe(reader, 5, 6; predecessor = true) do batch, cut
                VS.observation_rows(cut) == 4:5 && batch.id == UInt32[4, 5]
            end
            @test VS.observe(reader, 10, 12) do batch, cut
                VS.observation_rows(cut) == 10:11 && batch.id == UInt32[10, 11]
            end
            @test bounded_tail_sample(reader) == (11, UInt32(11), UInt16(66))
            @test (@allocated bounded_tail_sample(reader)) == 0
            last_stats = VS.observation_stats(reader)
            @test last_stats.index_bytes == first_stats.index_bytes
            @test last_stats.output_bytes == first_stats.output_bytes
            @test last_stats.payload_bytes > first_stats.payload_bytes
            return reference, reader
        end
        @test_throws ArgumentError VS.observe(identity, closed; last = 1)

        VS.observations(camera, fields; rows = 3, blocks = 4) do reader
            @test VS.reopen(reader, reference) do batch, verified
                VS.observation_rows(verified) == 2:3 && batch.id == UInt32[2, 3]
            end
            @test VS.reconcile(reader, reference) do batch, verified
                VS.observation_rows(verified) == 2:3 && batch.timestamp == [2, 3]
            end
        end
        VS.observations(camera, (:timestamp, :id); rows = 2, blocks = 4) do reader
            @test_throws Vortex.VortexError VS.reopen(identity, reader, reference)
        end
        @test_throws Vortex.VortexError VS.observations(camera, fields; rows = 2, blocks = 1) do reader
            VS.observe(identity, reader, 2:3)
        end
    end
end

@testset "Live observation reaches a seal" begin
    VS = VortexStreams
    if VS.has_bounded_observations()
        mktempdir(ENV["VORTEX_TEST_URING_DIR"]) do root
            feed = VS.create_table(VS.create(root), :commands; id = UInt32)
            fields = (:timestamp, :id)
            reference = Ref{VS.ObservationRef}()
            opts = (; block_rows = 2, rows_per_file = 4, live_blocks = 1,
                    history_blocks = 1, time_bounds = true, direct_io = false)
            VS.record(feed; opts...) do writer
                for rows in (1:2, 3:4)
                    Vortex.write(writer, (timestamp = Int64.(rows), id = UInt32.(rows)))
                end
                timedwait(() -> VS.progress(writer).published == 4, 5.0) == :ok ||
                    error("timed out waiting for the first seal")
                VS.observations(feed, fields; rows = 2, blocks = 4, live = true) do reader
                    rows = 5:6
                    Vortex.write(writer, (timestamp = Int64.(rows), id = UInt32.(rows)))
                    VS.follow(feed; select = :id) do follower
                        ready = timedwait(5.0) do
                            VS.poll!(follower)
                            checkpoint = VS.checkpoint(follower)
                            return checkpoint.file == 2 && checkpoint.rows == 2
                        end
                        ready == :ok || error("timed out waiting for the shared checkpoint")
                    end
                    reference[] = VS.observe(reader, rows) do batch, cut
                        @test batch.id == UInt32[5, 6]
                        @test VS.observation_bounds(cut).checkpointed >= 6
                        @test VS.observation_bounds(cut).sealed == 4
                        cut
                    end
                    @test_throws Vortex.VortexError VS.reopen(identity, reader, reference[])
                end
            end
            VS.observations(feed, fields; rows = 2, blocks = 4) do reader
                @test VS.reopen(reader, reference[]) do batch, verified
                    VS.observation_rows(verified) == 5:6 &&
                        VS.observation_bounds(verified).sealed >= 6 &&
                        batch.id == UInt32[5, 6]
                end
            end
        end
    end
end
