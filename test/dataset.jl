# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors

import Dates

function feed_hot!(dest, reader, indices, frames, events)
    VortexStreams.refresh!(frames)
    slice = VortexStreams.window(frames, 105, 301)
    VortexStreams.asofjoin!(indices, slice, events; direction = :nearest, tolerance = 10)
    read!(reader, dest)
    return nothing
end

function check_feed_queries(frames, events, x)
    event = VortexStreams.window(frames, 200; before = Dates.Nanosecond(95), after = 101)
    @test event.rows == 2:6
    @test event.blocks == 1:3
    @test Vortex.read(event, :timestamp) == [105, 105, 180, 200, 300]
    @test Vortex.read(event, :id) == UInt32.(2:6)
    @test VortexStreams.asofjoin(event, events; direction = :next) == [2, 2, 3, 3, 4]
    @test VortexStreams.asofjoin(event, events) == [1, 1, 2, 2, 3]
    @test VortexStreams.asofjoin(events, frames; direction = :next) == [1, 4, 6, 0]
    @test VortexStreams.asofjoin(frames, frames)[2:3] == [3, 3]
    result = UInt32[]
    VortexStreams.foreachbatch(event; select = :id, filter = Vortex.col(:id) > UInt32(3)) do b
        append!(result, b.id)
    end
    @test result == [4, 5, 6]
    @test Vortex.read(event; select = :id, filter = Vortex.col(:id) > UInt32(2),
                      limit = 3).id == [3, 4, 5]
    @test isempty(Vortex.read(VortexStreams.window(frames, -100, 0), :timestamp))
    dest = similar(x, 32, 32, 5)
    idx = zeros(Int, 5)
    expired = VortexStreams.project(event, :image) do reader
        feed_hot!(dest, reader, idx, frames, events)
        @test dest == x[:, :, 2:6]
        @test idx == [1, 1, 0, 3, 0]
        @test (@allocated feed_hot!(dest, reader, idx, frames, events)) == 0
        return reader
    end
    @test_throws ArgumentError read!(expired, dest)
    return event
end

@testset "independent Vortex feeds" begin
    mktempdir(ENV["VORTEX_TEST_URING_DIR"]) do dir
        dataset = VortexStreams.create(dir)
        @test isempty(VortexStreams.tables(dataset))
        camera = VortexStreams.create_table(dataset, :camera; image = (UInt16, 32, 32), id = UInt32)
        events = VortexStreams.create_table(dataset, :events; label = UInt8)
        @test_throws Vortex.VortexError VortexStreams.create_table(dataset, :camera; id = UInt32)
        @test_throws Vortex.VortexError VortexStreams.create_table(dataset, Symbol("../escape"); id = UInt32)
        reopened = VortexStreams.open_dataset(dir)
        @test !iszero(VortexStreams.clock_id(dataset))
        @test VortexStreams.clock_id(reopened) == VortexStreams.clock_id(camera)
        @test keys(VortexStreams.tables(reopened)) == (:camera, :events)
        @test Tables.schema(reopened[:camera]) == Tables.schema(camera)
        times = Int64[100, 105, 105, 180, 200, 300, 350]
        x = reshape(UInt16.(mod.(1:(7 * 1024), 128)), 32, 32, 7)
        opts = (; block_rows = 2, rows_per_file = 4, io_depth = 2, slots = 2)
        VortexStreams.record(events; opts...) do w
            Vortex.write(w, (timestamp = Int64[100, 110], label = UInt8[1, 2]))
            Vortex.write(w, (timestamp = Int64[205, 400], label = UInt8[3, 4]))
        end
        expired = VortexStreams.timeline(camera) do frames
            @test length(frames) == 0
            VortexStreams.record(camera; opts..., bit_width = (; image = 7), threads = 2) do w
                @test_throws Vortex.VortexError Vortex.write(w, (timestamp = Int64[1, 0],
                    image = x[:, :, 1:2], id = UInt32[1, 2]))
                for start in 1:2:7
                    r = start:min(7, start + 1)
                    Vortex.write(w, (timestamp = times[r], image = x[:, :, r], id = UInt32.(r)))
                    if start == 3
                        deadline = time_ns() + 10_000_000_000
                        while VortexStreams.progress(w).published < 4
                            time_ns() < deadline || error("feed timeout")
                            yield()
                        end
                        @test length(VortexStreams.refresh!(frames)) == 4
                        @test !VortexStreams.finished(frames)
                        @test Vortex.read(VortexStreams.window(frames), :image) == x[:, :, 1:4]
                    end
                end
                @test length(VortexStreams.refresh!(frames)) == 4
            end
            @test length(VortexStreams.refresh!(frames)) == 7
            @test VortexStreams.finished(frames)
            VortexStreams.timeline(reopened[:events]) do markers
                check_feed_queries(frames, markers, x)
            end
        end
        @test_throws ArgumentError Vortex.read(expired, :image)
    end
end

@testset "feed clocks and timestamp limits" begin
    mktempdir(ENV["VORTEX_TEST_URING_DIR"]) do dir
        a = VortexStreams.create_table(VortexStreams.create(joinpath(dir, "a"); clock_id = 7), :a; v = Float32)
        b = VortexStreams.create_table(VortexStreams.create(joinpath(dir, "b"); clock_id = 8), :b; v = Int32)
        lo, hi = typemin(Int64), typemax(Int64)
        VortexStreams.record(a; block_rows = 1, rows_per_file = 2, direct_io = false) do w
            for tick in (lo, hi)
                VortexStreams.acquire!(w) do block
                    block.timestamp[1] = tick
                    block.v[1] = 0.5f0
                end
            end
            @test_throws Vortex.VortexError Vortex.write(w, (timestamp = [lo], v = Float32[1]))
        end
        VortexStreams.timeline(a) do i
            @test VortexStreams.window(i, lo; before = 3, after = 1).rows == 1:1
            @test VortexStreams.window(i, hi; before = 0, after = 1).rows == 2:2
            @test_throws ArgumentError VortexStreams.window(i, lo; before = -1, after = 2)
            @test Vortex.read(VortexStreams.window(i), :v) == Float32[0.5, 0.5]
            VortexStreams.timeline(b) do j
                @test_throws Vortex.VortexError VortexStreams.asofjoin(i, j)
            end
        end
    end
end

# Optional two-file Rust fixture from the scientific example. The tensor
# metadata declares row-major images, unlike tables created from Julia.
if haskey(ENV, "VORTEX_SCIENTIFIC_DATASET")
    @testset "Indexed Rust camera feed" begin
        table = VortexStreams.open_dataset(ENV["VORTEX_SCIENTIFIC_DATASET"])[:camera]
        VortexStreams.timeline(table) do frames
            tick(i) = i * 2_000_000 + i % 17 * 11
            @test VortexStreams.finished(frames)
            @test length(frames) == 2048
            interval = VortexStreams.window(frames, tick(1021), tick(1027))
            @test Vortex.read(interval, :timestamp) == tick.(1021:1026)
            @test Vortex.read(interval, :id) == UInt64.(1021:1026)
            VortexStreams.project(interval, :image0) do reader
                dest = Array{UInt16}(undef, 256, 256, 6)
                read!(reader, dest)
                @test (@allocated read!(reader, dest)) == 0
                i = 0
                VortexStreams.foreachbatch(interval; select = :image0) do batch
                    for frame in batch.image0
                        i += 1
                        @test dest[:, :, i] == frame
                    end
                end
                @test i == 6
            end
        end
        VortexStreams.timeindex(table; capacity = 128) do index
            predicate = Vortex.col(:temperature) >= 20.5f0
            VortexStreams.project(index, :image0; filter = predicate, max_rows = 3) do reader
                lo, hi = 1021 * 2_000_000, 1027 * 2_000_000
                dest = Array{UInt16}(undef, size(reader))
                @test read!(reader, dest, lo, hi) == 3
                summary = VortexStreams.summarize(reader, lo, hi)
                @test summary == (; count = length(dest), min = minimum(dest),
                                   max = maximum(dest), sum = sum(UInt128, dest))
                VortexStreams.timeline(table) do frames
                    w = VortexStreams.window(frames, lo, hi)
                    @test dest == Vortex.read(w, :image0)[:, :, 1:3]
                end
            end
        end
    end
end

function read_sealed!(r, dest)
    VortexStreams.refresh!(r.index)
    return read!(r, dest, 3, 7)
end

function sql_ids(index, start, stop)
    ids = UInt32[]
    VortexStreams.query(index, start, stop, "SELECT id FROM feed ORDER BY id") do batch
        append!(ids, batch.id)
    end
    return ids
end

function await_publication(w, rows)
    deadline = time_ns() + 5_000_000_000
    while VortexStreams.progress(w).published < rows
        time_ns() < deadline || error("feed publication timeout")
        yield()
    end
end

@testset "Incremental timestamp bounds" begin
    mktempdir(ENV["VORTEX_TEST_URING_DIR"]) do root
        dataset = VortexStreams.create(root)
        feed = VortexStreams.create_table(dataset, :samples; id = UInt32, image = (UInt16, 2, 3))
        opts = (; time_bounds = true, block_rows = 2, rows_per_file = 4, io_depth = 2,
                bit_width = (; image = 7))
        data = reshape(UInt16.(1:48), 2, 3, 8)
        ids = UInt32.(1:8)
        times = Int64[1, 2, 3, 4, 4, 5, 6, 7]
        dest = zeros(UInt16, 2, 3, 6)
        expired = VortexStreams.record(feed; opts...) do writer
            VortexStreams.timeindex(feed; capacity = 4) do index
                @test isempty(index)
                @test isempty(Vortex.read(VortexStreams.window(index, 0, 8); select = :id).id)
                @test isnothing(VortexStreams.latest(index))
                @test !VortexStreams.finished(index)
                for start in (1, 3)
                    rows = start:(start + 1)
                    Vortex.write(writer, (timestamp = times[rows], id = ids[rows],
                                          image = data[:, :, rows]))
                end
                await_publication(writer, 4)
                @test length(index) == 0
                @test length(VortexStreams.refresh!(index)) == 4
                cursor = VortexStreams.project(index, :image; max_rows = 6) do reader
                    @test read_sealed!(reader, dest) == 2
                    @test dest[:, :, 1:2] == data[:, :, 3:4]
                    for start in (5, 7)
                        rows = start:(start + 1)
                        Vortex.write(writer, (timestamp = times[rows], id = ids[rows],
                                              image = data[:, :, rows]))
                    end
                    await_publication(writer, 8)
                    @test VortexStreams.latest(index) == 4
                    w = VortexStreams.window(index, 3, 7)
                    @test Vortex.read(w; select = :id).id == ids[3:4]
                    # The second seal is on disk but absent from the pinned index.
                    if haskey(ENV, "VORTEX_TEST_DUCKDB")
                        @test sql_ids(index, 3, 7) == ids[3:4]
                    end
                    @test (@allocated read_sealed!(reader, dest)) == 0
                    @test Vortex.read(w; select = :id, limit = 3).id == ids[3:5]
                    @test Vortex.read(w; select = :id, filter = Vortex.col(:id) > UInt32(4)).id == ids[5:7]
                    duplicates = VortexStreams.window(index, 4, 5)
                    @test Vortex.read(duplicates; select = :id).id == ids[4:5]
                    @test isempty(Vortex.read(VortexStreams.window(index, 7, 7); select = :id).id)
                    if haskey(ENV, "VORTEX_TEST_DUCKDB")
                        @test sql_ids(index, 3, 7) == ids[3:7]
                        @test sql_ids(index, 4, 5) == ids[4:5]
                        @test isempty(sql_ids(index, 7, 7))
                    end
                    @test VortexStreams.latest(index) == 7
                    @test dest[:, :, 1:5] == data[:, :, 3:7]
                    @test read!(reader, dest, 4, 5) == 2
                    @test dest[:, :, 1:2] == data[:, :, 4:5]
                    @test read!(reader, dest, 7, 7) == 0
                    @test_throws Vortex.VortexError read!(reader, dest, 0, 8)
                    @test_throws Vortex.VortexError read!(reader, dest, 8, 0)
                    @test_throws DimensionMismatch read!(reader, data, 0, 1)
                    return reader
                end
                @test_throws ArgumentError read!(cursor, dest, 0, 1)
            end
        end
        @test expired.published == 8
        VortexStreams.timeindex(feed; capacity = 4) do index
            @test VortexStreams.finished(index)
            @test length(index) == 8
            if haskey(ENV, "VORTEX_TEST_DUCKDB")
                @test sql_ids(index, typemin(Int64), typemax(Int64)) == ids
                plan = String[]
                VortexStreams.query(index, 3, 7, "EXPLAIN SELECT id FROM feed WHERE id > 4") do batch
                    append!(plan, String.(batch.explain_value))
                end
                @test any(p -> occursin("Vortex Scan", p) && occursin(raw"$.id", p) &&
                               occursin(raw"$.timestamp", p) && !occursin("image", p), plan)
                rows = NamedTuple[]
                sql = """
                    SELECT id, image[1] AS pixel FROM feed
                    WHERE id >= 4 ORDER BY id
                    """
                VortexStreams.query(index, 3, 7, sql) do batch
                    append!(rows, Tables.rowtable(batch))
                end
                @test rows == [(id = ids[i], pixel = data[1, 1, i]) for i in 4:7]
                @test_throws Vortex.VortexError VortexStreams.query(identity, index, 0, 1,
                    "SELECT missing_column FROM feed")
            end
        end
    end
end

function filtered_stats!(dest, reader)
    VortexStreams.refresh!(reader.index)
    n = read!(reader, dest, 2, 7)
    stats = VortexStreams.summarize(reader, 2, 7)
    return n == 3 && stats.count == length(dest) && stats.sum > 0
end

function mapped_stats(reader)
    w = VortexStreams.window(reader, 2, 7)
    stats = VortexStreams.summarize(w)
    energy = mapreduce(abs2 ∘ Float64, +, w; init = 0.0)
    offset = 1.0
    adjusted = mapreduce(x -> abs2(x + offset), +, w; init = 2.0)
    return stats.sum == -13.0 && energy == 67.0 && adjusted == 49.0
end

@testset "Filtered window reductions" begin
    mktempdir(ENV["VORTEX_TEST_URING_DIR"]) do root
        feed = VortexStreams.create_table(VortexStreams.create(root), :sensor; flag = UInt8,
            image = (UInt16, 19, 31), slopes = (Float32, 2), code = Int64, id = UInt64)
        # Rows straddle packed tiles. Equal timestamps span the file boundary.
        ticks = Int64[1, 2, 3, 4, 4, 5, 6, 7]
        flag = UInt8[1, 1, 0, 1, 1, 0, 0, 1]
        image = reshape(UInt16.(mod.(1:(19 * 31 * 8), 1024)), 19, 31, 8)
        slopes = reshape(Float32.(-8:7), 2, 8)
        VortexStreams.record(feed; block_rows = 4, rows_per_file = 4, io_depth = 1,
                      time_bounds = true, bit_width = (; image = 10, flag = 1)) do writer
            for rows in (1:4, 5:8)
                Vortex.write(writer, (; timestamp = ticks[rows], flag = flag[rows],
                    image = image[:, :, rows], slopes = slopes[:, rows],
                    code = fill(typemin(Int64), 4), id = fill(typemax(UInt64), 4)))
            end
        end
        VortexStreams.timeindex(feed; capacity = 2) do index
            filter = Vortex.col(:flag) == 1
            VortexStreams.project(index, :image; filter, max_rows = 3) do reader
                expected = image[:, :, [2, 4, 5]]
                dest = similar(expected)
                @test filtered_stats!(dest, reader)
                @test (@allocated filtered_stats!(dest, reader)) == 0
                @test dest == expected
                @test VortexStreams.summarize(reader, 2, 7) ==
                      (; count = length(expected), min = minimum(expected),
                         max = maximum(expected), sum = sum(UInt128, expected))
                @test isnothing(VortexStreams.summarize(reader, 5, 7))
                @test read!(reader, dest, 5, 7) == 0
                @test_throws Vortex.VortexError read!(reader, dest, 1, 8)
                @test VortexStreams.summarize(reader, 4, 5).count == 2 * 19 * 31
            end
            for op in (Vortex.tensor_sum, Vortex.tensor_mean)
                VortexStreams.project(index, op(Vortex.col(:image)); filter, max_rows = 3) do r
                    dest = zeros(3)
                    cut = VortexStreams.snapshot(r)
                    @test length(cut) == 8
                    @test read!(cut, dest, 2:5) == 3
                    @test (@allocated read!(cut, dest, 2:5)) == 0
                    divisor = op === Vortex.tensor_sum ? 1 : 19 * 31
                    @test dest == [sum(image[:, :, i]) / divisor for i in (2, 4, 5)]
                    @test read!(r, dest, 4, 5) == 2
                    @test read!(cut, dest; last = 4) == 2
                    @test dest[1:2] == [sum(image[:, :, i]) / divisor for i in (5, 8)]
                    @test read!(cut, dest; last = 0) == 0
                    @test_throws ArgumentError read!(cut, dest; last = 9)
                    @test_throws BoundsError read!(cut, dest, 8:9)
                    @test_throws Vortex.VortexError read!(cut, dest, 1:8)
                end
            end
            VortexStreams.project(index, Vortex.tensor_mean(Vortex.col(:slopes));
                                  max_rows = 8) do r
                dest = zeros(8)
                @test read!(VortexStreams.snapshot(r), dest) == 8
                @test dest == vec(sum(slopes; dims = 1)) ./ 2
            end
            VortexStreams.project(index, :slopes; filter = 0 < Vortex.col(:flag)) do reader
                @test VortexStreams.summarize(reader, 2, 7) ==
                      (; count = 6, min = -6.0f0, max = 1.0f0, sum = -13.0)
            end
            @test_throws ArgumentError VortexStreams.project(identity, index, :slopes;
                                                              sum_order = :unknown)
            @test_throws ArgumentError VortexStreams.project(identity, index, :image;
                                                              sum_order = :fast)
            if VortexStreams.has_window_reductions()
                past = VortexStreams.project(index, :slopes; filter, summary_blocks = 2,
                                             sum_order = :fast) do reader
                    @test mapped_stats(reader)
                    @test (@allocated mapped_stats(reader)) == 0
                    @test VortexStreams.block_counts(reader).summaries == 2
                    w = VortexStreams.window(reader, 5, 7)
                    @test mapreduce(abs2 ∘ Float64, +, w; init = 42.0) == 42.0
                    @test mapreduce(identity, +, w; init = 42.0) == 42.0
                    w = VortexStreams.window(reader, 2, 7)
                    @test mapreduce(identity, +, w; init = 0.0) == -13.0
                    @test_throws DomainError mapreduce(sqrt, +, w; init = 0.0)
                    @test_throws TypeError mapreduce(identity, +, w; init = 0)
                    @test_throws ArgumentError mapreduce(identity, +, w; init = [1])
                    @test mapped_stats(reader)
                    return w
                end
                @test_throws ArgumentError mapreduce(identity, +, past; init = 0.0)
            else
                @test_throws Vortex.VortexError VortexStreams.project(identity, index,
                    :slopes; sum_order = :fast)
                @test_throws Vortex.VortexError VortexStreams.project(identity, index,
                    :slopes; summary_blocks = 2)
            end
            VortexStreams.project(index, :code) do reader
                @test VortexStreams.summarize(reader, 1, 8).sum == Int128(typemin(Int64)) * 8
            end
            VortexStreams.project(index, :id) do reader
                @test VortexStreams.summarize(reader, 1, 8).sum == UInt128(typemax(UInt64)) * 8
            end
            match = filter & (Vortex.col(:code) < 0) & (Vortex.col(:id) == typemax(UInt64))
            VortexStreams.project(index, :image; filter = match, max_rows = 3) do r
                dest = similar(image, 19, 31, 3)
                @test read!(VortexStreams.snapshot(r), dest, 2:5) == 3
                @test dest == image[:, :, [2, 4, 5]]
            end
            @test_throws Vortex.VortexError VortexStreams.project(identity, index, :image;
                filter = filter | (Vortex.col(:code) < 0))
            @test_throws Vortex.VortexError VortexStreams.project(identity, index, Vortex.col(:flag);
                max_rows = 3)
        end
    end
end
