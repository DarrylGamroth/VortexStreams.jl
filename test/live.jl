# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors

function write_live_sample(w, rows)
    return VortexStreams.acquire!(w; rows = length(rows), wait = false) do block
        for (i, id) in enumerate(rows)
            block.timestamp[i] = id
            block.id[i] = id
        end
        for i in eachindex(block.image)
            block.image[i] = 6 * (first(rows) - 1) + i
        end
    end
end

function match_observation!(dest, keys, cut)
    VortexStreams.index!(keys, VortexStreams.batches(cut, 4:6))
    return VortexStreams.lookup!(dest, keys, VortexStreams.batches(cut))
end

function read_live_sample(reader)
    VortexStreams.poll!(reader)
    t = VortexStreams.readblock(reader, Val(:timestamp))[1]
    value = VortexStreams.readblock(reader, Val(:image))[1][2, 3]
    return t, value
end

function previous_sample(reader)
    file = VortexStreams.previous_checkpoint(reader).file
    return VortexStreams.readblock(reader, Val(:image); file)[end][2, 3]
end

function live_summary!(reader, dest)
    VortexStreams.refresh!(reader)
    n = read!(reader, dest, 3, 7)
    result = VortexStreams.summarize(reader, 3, 7)
    return (something(VortexStreams.latest(reader)), n, result.count, result.sum)
end

function await_live(reader, file, rows)
    deadline = time_ns() + UInt64(5_000_000_000)
    while time_ns() < deadline
        VortexStreams.poll!(reader)
        state = VortexStreams.checkpoint(reader)
        (state.file, state.rows) == (file, rows) && return state
        yield()
    end
    error("checkpoint timeout")
end

@testset "Shared live checkpoints" begin
    mktempdir(ENV["VORTEX_TEST_URING_DIR"]) do root
        ds = VortexStreams.create(root)
        camera = VortexStreams.create_table(ds, :camera; image = (UInt16, 2, 3), id = UInt32)
        @test_throws Vortex.VortexError VortexStreams.follow(identity, camera)
        @test_throws ArgumentError VortexStreams.follow(identity, camera; select = :unknown)
        @test_throws ArgumentError VortexStreams.record(identity, camera; rows_per_file = 4,
                                                  block_rows = 2, live_blocks = 1, adaptive = true)
        frames = reshape(UInt16.(1:42), 2, 3, 7)
        result = VortexStreams.record(camera; rows_per_file = 4, block_rows = 2, live_blocks = 1,
                               history_blocks = 2, bit_width = (; image = 8), time_bounds = true,
                               direct_io = false) do w
            expired = VortexStreams.follow(camera; select = (:image, :timestamp, :id)) do reader
                @test !VortexStreams.poll!(reader)
                @test VortexStreams.checkpoint(reader).connected
                @test isnothing(VortexStreams.previous_checkpoint(reader))
                other = @async try
                    VortexStreams.poll!(reader)
                catch err
                    err
                end
                @test fetch(other) isa ArgumentError
                @test_throws ArgumentError VortexStreams.readblock(reader, :id)
                @test write_live_sample(w, 1:2)
                @test await_live(reader, 1, 2).block_rows == 2
                @test VortexStreams.progress(w).durable == 0
                @test read_live_sample(reader) == (1, 6)
                @test (@allocated read_live_sample(reader)) == 0
                borrowed = VortexStreams.readblock(reader, :image)[1]
                @test !VortexStreams.poll!(reader)
                @test_throws ArgumentError borrowed[1, 1]
                ids = VortexStreams.readblock(reader, :id)
                @test ids == UInt32[1, 2]
                @test_throws BoundsError VortexStreams.readblock(reader, :id, 0)
                @test_throws BoundsError VortexStreams.readblock(reader, :id, 2)
                @test (@allocated write_live_sample(w, 3:4)) == 0
                @test write_live_sample(w, 5:6)
                @test VortexStreams.readblock(reader, :image, 1)[2] == frames[:, :, 2]
                @test_throws ArgumentError ids[1]
                await_live(reader, 2, 2)
                @test read_live_sample(reader) == (5, 30)
                @test VortexStreams.previous_checkpoint(reader) ==
                    (; file = 1, rows = 4, block_rows = 2, connected = true)
                @test previous_sample(reader) == 24
                @test (@allocated previous_sample(reader)) == 0
                @test VortexStreams.readblock(reader, :id, 1; file = 1) == UInt32[1, 2]
                @test_throws ArgumentError VortexStreams.readblock(reader, :id; file = 3)
                @test_throws BoundsError VortexStreams.readblock(reader, :id, 3; file = 1)
                timedwait(() -> VortexStreams.progress(w).durable >= 4, 5.0) == :ok ||
                    error("timed out waiting for the first sealed file")
                VortexStreams.timeindex(camera; capacity = 4) do index
                    dest = zeros(UInt16, 2, 3, 4)
                    filter = (Vortex.col(:id) > UInt32(2)) & (Vortex.col(:id) <= UInt32(6))
                    VortexStreams.project(index, (:id, :image); live = true,
                                          batch_rows = 2, filter) do plan
                        cut = VortexStreams.snapshot(VortexStreams.refresh!(plan))
                        @test length(cut) == 6
                        @test_throws BoundsError VortexStreams.batches(cut, 3:7)
                        @test isempty(collect(VortexStreams.batches(cut; last = 0)))
                        @test [sum(b.id) for b in VortexStreams.batches(cut)] == [7, 11]
                        @test [sum(Vortex.tensorview(b.image)) for b in
                               VortexStreams.batches(cut; last = 4)] == [sum(13:24), sum(25:36)]
                        VortexStreams.keyindex((:id,); capacity = 4) do keys
                            out = zeros(Int, 4)
                            @test match_observation!(out, keys, cut) == 4
                            @test out == [0, 1, 2, 3]
                            @test (@allocated match_observation!(out, keys, cut)) == 0
                            @test_throws Vortex.VortexError VortexStreams.lookup!(
                                zeros(Int, 3), keys, VortexStreams.batches(cut))
                        end
                    end
                    VortexStreams.project(index, Vortex.tensor_sum(Vortex.col(:image));
                                          live = true, filter, max_rows = 4) do r
                        cut = VortexStreams.snapshot(r)
                        sums = zeros(4)
                        @test length(cut) == 6
                        @test read!(cut, sums; last = 4) == 4
                        @test sums == [sum(frames[:, :, i]) for i in 3:6]
                        @test (@allocated read!(cut, sums; last = 4)) == 0
                    end
                    VortexStreams.project(index, :image; live = true, filter, max_rows = 4, summary_blocks = 2) do r
                        @test live_summary!(r, dest) == (6, 4, 24, sum(13:36))
                        @test dest == frames[:, :, 3:6]
                        @test VortexStreams.latest(index) == 4
                        @test (@allocated live_summary!(r, dest)) == 0
                        @test VortexStreams.block_counts(r) == (; summaries = 2, history = 6, files = 0)
                        if VortexStreams.has_window_reductions()
                            selected = VortexStreams.window(r, 3, 7)
                            @test mapreduce(identity, +, selected; init = UInt64(0)) == sum(13:36)
                        end
                    end
                end
                late = VortexStreams.follow(camera; select = :id) do second
                    @test VortexStreams.poll!(second)
                    @test VortexStreams.readblock(second, :id) == UInt32[5, 6]
                    old = VortexStreams.readblock(second, :id; file = 1)
                    @test old == UInt32[3, 4]
                    @test !VortexStreams.poll!(second)
                    @test_throws ArgumentError first(old)
                    return VortexStreams.readblock(second, :id)
                end
                @test_throws ArgumentError late[1]
                return reader
            end
            @test_throws ArgumentError VortexStreams.poll!(expired)
            @test write_live_sample(w, 7:7)
        end
        @test result.durable == 7
        @test_throws Vortex.VortexError VortexStreams.follow(identity, camera)
        VortexStreams.timeline(camera) do index
            @test Vortex.read(VortexStreams.window(index), :id) == UInt32.(1:7)
        end
    end
end

@testset "Live writer process exit" begin
    mktempdir(ENV["VORTEX_TEST_URING_DIR"]) do root
        camera = VortexStreams.create_table(VortexStreams.create(root), :camera; id = UInt32)
        # The private child exits without sealing, after the reader has pinned a block.
        source = raw"""
            import Vortex, VortexStreams
            camera = VortexStreams.open_dataset(ARGS[1])[:camera]
            VortexStreams.record(camera; block_rows = 2, rows_per_file = 4, live_blocks = 1, history_blocks = 1, time_bounds = true, compression = (; id = VortexStreams.delta(8))) do w
                for i in (0, 2, 4)
                    Vortex.write(w, (timestamp = Int64[10 + i, 11 + i],
                                     id = UInt32[31 + i, 32 + i]))
                end
                println("ready")
                flush(stdout)
                readline()
                @ccall _exit(73::Cint)::Cvoid
            end
            """
        project = dirname(Base.active_project())
        cmd = `$(Base.julia_cmd()) --startup-file=no --project=$project -e $source $root`
        open(ignorestatus(cmd), "r+") do child
            @test readline(child) == "ready"
            VortexStreams.follow(camera; select = :id) do reader
                @test await_live(reader, 2, 2).connected
                VortexStreams.timeindex(camera; capacity = 4) do index
                    VortexStreams.project(index, :id; live = true) do plan
                        @test VortexStreams.summarize(plan, 10, 16).sum == sum(31:36)
                        @test VortexStreams.block_counts(plan) == (; summaries = 0, history = 1, files = 2)
                    end
                end
                println(child, "stop")
                flush(child)
                wait(child)
                @test child.exitcode == 73
                @test !VortexStreams.poll!(reader)
                @test !VortexStreams.checkpoint(reader).connected
                @test VortexStreams.readblock(reader, :id) == UInt32[35, 36]
                @test !VortexStreams.previous_checkpoint(reader).connected
                @test VortexStreams.readblock(reader, :id; file = 1) == UInt32[33, 34]
            end
            @test_throws Vortex.VortexError VortexStreams.follow(identity, camera)
        end
    end
end

function compressed_totals(cut)
    total = UInt64(0)
    for batch in VortexStreams.batches(cut)
        total += sum(Vortex.tensorview(batch.image))
    end
    return total
end

@testset "Numeric pipelines and live regions" begin
    mktempdir(ENV["VORTEX_TEST_URING_DIR"]) do root
        ds = VortexStreams.create(root)
        camera = VortexStreams.create_table(ds, :camera; image = (UInt16, 2, 3), id = UInt32)
        options = (; rows_per_file = 4, block_rows = 2, coalesce = true,
                   compression = (; image = VortexStreams.lowbits(5),
                                  id = VortexStreams.frameofreference(1, 6)))
        budget = VortexStreams.recording_capacity(camera; options..., rate_hz = 4, seconds = 1)
        @test budget.expected_rows == 4
        @test_throws ArgumentError VortexStreams.recording_capacity(camera; options...,
            rate_hz = 4, seconds = 1, compression = (; invalid = VortexStreams.delta(8)))
        @test_throws Vortex.VortexError VortexStreams.recording_capacity(camera; options...,
            rate_hz = 4, seconds = 1, bit_width = (; image = 5))
        @test_throws ArgumentError VortexStreams.alprd(Float64[])
        result = VortexStreams.record(camera; options..., direct_io = false, live_blocks = 1,
                                      history_blocks = 1, time_bounds = true) do writer
            VortexStreams.follow(camera) do reader
                @test write_live_sample(writer, 1:2)
                @test (@allocated write_live_sample(writer, 3:4)) == 0
                @test write_live_sample(writer, 5:6)
                await_live(reader, 2, 2)
                @test read_live_sample(reader) == (5, 30)
                @test (@allocated read_live_sample(reader)) == 0
                @test timedwait(() -> VortexStreams.progress(writer).durable >= 4, 5.0) == :ok
                VortexStreams.timeindex(camera; capacity = 8) do index
                    filter = Vortex.col(:id) > UInt32(2)
                    VortexStreams.project(index, (:id, :image => (2:2, 2:3));
                                          live = true, filter, batch_rows = 3) do plan
                        cut = VortexStreams.snapshot(VortexStreams.refresh!(plan))
                        @test compressed_totals(cut) == sum(x & 31 for x in (16,18,22,24,28,30,34,36))
                        @test (@allocated compressed_totals(cut)) == 0
                        if haskey(ENV, "VORTEX_TEST_DUCKDB")
                            sql = "SELECT sum(list_sum(image))::BIGINT AS ids FROM feed"
                            window = VortexStreams.batches(cut)
                            @test only(window_ids(window, sql)) == compressed_totals(cut)
                            @test (@allocated compressed_totals(cut)) == 0
                        end
                        @test write_live_sample(writer, 7:8)
                        @test timedwait(() -> VortexStreams.progress(writer).durable >= 8,
                                        5.0) == :ok
                        fresh = VortexStreams.snapshot(VortexStreams.refresh!(plan))
                        @test length(fresh) == 8
                        @test length(cut) == 6
                        if haskey(ENV, "VORTEX_TEST_DUCKDB")
                            ids = "SELECT id AS ids FROM feed ORDER BY id"
                            @test window_ids(window, ids) == [3, 4, 5, 6]
                            @test window_ids(VortexStreams.batches(fresh), ids) ==
                                  [3, 4, 5, 6, 7, 8]
                            @test only(window_ids(window, sql)) == compressed_totals(cut)
                        end
                    end
                end
            end
        end
        @test result.durable == 8
        samples = VortexStreams.create_table(ds, :samples; value = Float32, real = Float64,
                                             diff = Int16, offset = Int32)
        compression = (; value = VortexStreams.alp(8; patches = 1),
                        real = VortexStreams.alprd([1.0, 2.0]; patches = 1),
                        diff = VortexStreams.delta(8), offset = VortexStreams.zigzag(7))
        VortexStreams.record(samples; compression, block_rows = 2, rows_per_file = 4,
                             direct_io = false, live_blocks = 1) do writer
            VortexStreams.follow(samples) do reader
                batch = (; timestamp = Int64[1, 2], value = Float32[3, NaN], real = [1.0, 2.0],
                         diff = Int16[-4, 2], offset = Int32[-11, 3])
                Vortex.write(writer, batch)
                await_live(reader, 1, 2)
                for key in (:value, :real, :diff, :offset)
                    @test isequal(VortexStreams.readblock(reader, key), batch[key])
                end
            end
        end
    end
end

# Reach the index without retaining it in an isbits closure.
function reentrant_map(x)
    VortexStreams.refresh!(task_local_storage(:window_test_index))
    return x
end

if VortexStreams.has_window_reductions()
    @testset "Growing window reductions" begin
        mktempdir(ENV["VORTEX_TEST_URING_DIR"]) do root
            ds = VortexStreams.create(root)
            feed = VortexStreams.create_table(ds, :commands; value = (Float32, 16))
            values = reshape(Float32.(1:128), 16, 8)
            VortexStreams.record(feed; rows_per_file = 4, block_rows = 2,
                                 live_blocks = 1, time_bounds = true,
                                 direct_io = false) do writer
                for i in (1, 3, 5)
                    Vortex.write(writer, (; timestamp = Int64[i, i + 1],
                                           value = values[:, i:(i + 1)]))
                end
                @test timedwait(() -> VortexStreams.progress(writer).durable >= 4,
                                5.0) == :ok
                VortexStreams.timeindex(feed; capacity = 4) do index
                    VortexStreams.project(index, :value; live = true,
                                          sum_order = :fast, summary_blocks = 4) do r
                        @test timedwait(() -> VortexStreams.latest(
                            VortexStreams.refresh!(r)) == 6, 5.0) == :ok
                        selection = VortexStreams.window(r, 1, 9)
                        @test VortexStreams.summarize(selection).sum == sum(1:96)
                        @test mapreduce(abs2 ∘ Float64, +, selection; init = 3.0) ==
                              3 + sum(abs2, 1:96)
                        task_local_storage(:window_test_index, index) do
                            @test_throws ArgumentError mapreduce(reentrant_map, +,
                                                                 selection; init = 0.0)
                        end
                        @test mapreduce(identity, +, selection; init = 0.0) == sum(1:96)
                    end
                    VortexStreams.project(index, :value; summary_blocks = 4) do r
                        selection = VortexStreams.window(r, 1, 9)
                        @test VortexStreams.summarize(selection).sum == sum(1:64)
                        Vortex.write(writer, (; timestamp = Int64[7, 8],
                                               value = values[:, 7:8]))
                        @test timedwait(() -> VortexStreams.progress(writer).durable >= 8,
                                        5.0) == :ok
                        VortexStreams.refresh!(r)
                        @test VortexStreams.summarize(selection).sum == sum(1:128)
                        @test VortexStreams.block_counts(r).summaries == 2
                    end
                end
            end
        end
    end
end
