# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors

function window_ids(window, sql)
    ids = Int64[]
    VortexStreams.query(window, sql) do batch
        append!(ids, batch.ids)
    end
    return ids
end

function window_totals(plan)
    ids = pixels = UInt64(0)
    for batch in VortexStreams.batches(plan, 2, 7; decimate = (:id, 2, 1))
        ids += sum(batch.id)
        pixels += sum(Vortex.tensorview(batch.image))
    end
    return ids, pixels
end

@testset "Streaming sealed windows" begin
    mktempdir(ENV["VORTEX_TEST_URING_DIR"]) do root
        feed = VortexStreams.create_table(VortexStreams.create(root), :samples;
            id = UInt64, image = (UInt16, 19, 31), quality = UInt8)
        ticks = Int64[1, 2, 3, 4, 4, 5, 6, 7]
        ids = UInt64[1, 3, 4, 5, 9, 10, 13, 14]
        quality = UInt8[0, 0, 1, 0, 0, 0, 1, 0]
        image = reshape(UInt16.(mod.(1:(19 * 31 * 8), 1024)), 19, 31, 8)
        VortexStreams.record(feed; block_rows = 4, rows_per_file = 4, io_depth = 1,
                             time_bounds = true, bit_width = (; image = 10)) do writer
            for rows in (1:4, 5:8)
                Vortex.write(writer, (; timestamp = ticks[rows], id = ids[rows],
                    image = image[:, :, rows], quality = quality[rows]))
            end
        end
        VortexStreams.timeindex(feed; capacity = 2) do index
            filter = Vortex.col(:quality) == 0
            cols = (:timestamp, :id, :image => (2:8, 4:27))
            escaped = VortexStreams.project(index, cols; batch_rows = 1, filter) do plan
                cut = VortexStreams.snapshot(plan)
                @test length(cut) == 8
                @test [only(b.id) for b in VortexStreams.batches(cut, 2:6)] == [3, 5, 9, 10]
                windows = VortexStreams.batches(plan, 4, 5)
                @test Tables.schema(windows).names == (:timestamp, :id, :image)
                @test Tables.partitions(windows) === windows
                b, state = iterate(windows)
                @test b.timestamp == [4]
                @test b.id == [5]
                @test b.image[1] == image[2:8, 4:27, 4]
                view = Vortex.tensorview(b.image)
                @test size(view) == (7, 24, 1)
                next, last_state = iterate(windows, state)
                @test next.id == [9]
                @test_throws ArgumentError view[1]
                @test_throws ArgumentError b.id[1]
                @test isnothing(iterate(windows, last_state))
                @test isnothing(iterate(VortexStreams.batches(plan, 3, 4)))
                @test_throws Vortex.VortexError iterate(VortexStreams.batches(plan, 5, 3))
                @test_throws Vortex.VortexError iterate(
                    VortexStreams.batches(plan, 2, 7; decimate = (:id, 0, 0)))
                @test window_totals(plan) == (17, sum(image[2:8, 4:27, [2, 4, 5]]))
                @test (@allocated window_totals(plan)) == 0
                if haskey(ENV, "VORTEX_TEST_DUCKDB")
                    sampled = VortexStreams.batches(plan, 2, 7; decimate = (:id, 2, 1))
                    prior = first(sampled)
                    sql = "SELECT sum(id)::BIGINT AS ids FROM feed"
                    @test only(window_ids(sampled, sql)) == 17
                    @test_throws ArgumentError prior.id[1]
                    @test only(window_ids(VortexStreams.batches(cut, 1:0),
                                          "SELECT count(*) AS ids FROM feed")) == 0
                    @test_throws Vortex.VortexError window_ids(sampled,
                        "SELECT quality AS ids FROM feed")
                    @test window_totals(plan)[1] == 17
                end
                _, stale = iterate(windows)
                fresh, _ = iterate(windows)
                @test_throws ArgumentError iterate(windows, stale)
                @test_throws TaskFailedException fetch(@async first(windows))
                @test fresh.id[1] == 5
                return fresh.id
            end
            @test_throws ArgumentError escaped[1]
            VortexStreams.project(index, (:id, :quality); batch_rows = 2) do plan
                cut = VortexStreams.snapshot(plan)
                VortexStreams.keyindex((:quality, :id); capacity = 4) do keys
                    reference = VortexStreams.batches(cut, 3:6)
                    VortexStreams.index!(keys, reference)
                    dest = zeros(Int, 8)
                    @test VortexStreams.lookup!(dest, keys, VortexStreams.batches(cut)) == 8
                    @test dest == [0, 0, 1, 2, 3, 4, 0, 0]
                    @test_throws Vortex.VortexError VortexStreams.index!(
                        keys, VortexStreams.batches(cut))
                    @test_throws Vortex.VortexError VortexStreams.lookup!(dest, keys, reference)
                end
                VortexStreams.keyindex((:quality,); capacity = 8) do keys
                    @test_throws Vortex.VortexError VortexStreams.index!(
                        keys, VortexStreams.batches(cut))
                end
            end
            VortexStreams.project(index, (:id, :image => 17:32); batch_rows = 3) do plan
                flat = reshape(image, :, 8)
                seen = 0
                for batch in VortexStreams.batches(plan, 1, 8)
                    n = length(batch.id)
                    @test Vortex.tensorview(batch.image) == flat[17:32, seen .+ (1:n)]
                    seen += n
                end
                @test seen == 8
            end
            @test_throws ArgumentError VortexStreams.project(identity, index,
                (:image => 0:1,); batch_rows = 1)
            @test_throws Vortex.VortexError VortexStreams.project(identity, index,
                (:image => (1:20, 1:2),); batch_rows = 1)
            @test_throws Vortex.VortexError VortexStreams.project(identity, index,
                (:id, :id); batch_rows = 1)
        end
    end
end
