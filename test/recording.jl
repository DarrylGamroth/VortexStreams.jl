# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors

function fill_record!(w, tick)
    return VortexStreams.acquire!(w, tick; step = 2) do block
        for i in eachindex(block.x)
            block.x[i] = i
        end
        fill!(block.t, tick)
    end
end

function check_record_allocations(w)
    fill_record!(w, -8)
    @test (@allocated fill_record!(w, -4)) == 0
    VortexStreams.progress(w)
    @test (@allocated VortexStreams.progress(w)) == 0
end

function check_cursor(a, x)
    @test size(a) == size(x)
    rows = [9, 2, 1, 5, 4, 2, 8]
    dest = similar(x, 2, 3, length(rows))
    @test VortexStreams.readrows!(dest, a, rows) == x[:, :, rows]
    @test a.reads == 5
    @test (@allocated VortexStreams.readrows!(dest, a, rows)) == 0
    @test VortexStreams.readrows!(dest, a, 2:8) == x[:, :, 2:8]
    @test (@allocated VortexStreams.readrows!(dest, a, 2:8)) == 0
    @test VortexStreams.summarize(a, 2:8) ==
        (; count = length(dest), min = minimum(dest), max = maximum(dest), sum = sum(UInt128, dest))
    @test (@allocated VortexStreams.summarize(a, 2:8)) == 0
    @test isnothing(VortexStreams.summarize(a, 1:0))
    @test isempty(VortexStreams.readrows!(similar(x, 2, 3, 0), a, 1:0))
    @test_throws BoundsError VortexStreams.readrows!(dest, a, 4:10)
    @test_throws DimensionMismatch VortexStreams.readrows!(dest, a, 1:3)
    @test_throws ArgumentError VortexStreams.readrows!(similar(x), a, collect(1:9))
end

function check_clock(s)
    @test s.clock == (42, 1, 1000)
    @test s.stop == 12
    @test getfield.(s.runs, :sequence) == [0, 2, 7, 9, 11]
    @test VortexStreams.locate(s, -3; tolerance = 1) == (; row = 3, sequence = 2, tick = -4)
    @test VortexStreams.locate(s, -3; direction = :next, tolerance = 1).tick == -2
    @test VortexStreams.locate(s, 3; direction = :previous, tolerance = 3).tick == 2
    @test ismissing(VortexStreams.locate(s, -3))
    @test VortexStreams.locate(s, 0).row == 7
    @test (@allocated VortexStreams.locate(s, 0)) == 0
    ranges = Vector{UnitRange{Int}}(undef, length(s.runs))
    @test VortexStreams.time_ranges!(ranges, s, -4, 3) == 2
    @test ranges[1:2] == [3:4, 7:8]
    @test (@allocated VortexStreams.time_ranges!(ranges, s, -4, 3)) == 0
    @test VortexStreams.time_ranges!(ranges, s, typemin(Int64), Int128(typemax(Int64)) + 1) == 5
    @test sum(length, ranges) == 9
    @test VortexStreams.time_ranges!(ranges, s, 0, 0) == 0
    @test length(VortexStreams.align_samples(s, s)) == 9
    left = VortexStreams.ClockSegment(-8:-3, -8, 1 // 2, 1)
    right = VortexStreams.ClockSegment(0:10, 0, 1 // 1)
    mapping = VortexStreams.ClockMap(s, s, 3, [left, right])
    @test VortexStreams.calibrate(mapping, -7) == (; tick = -8, uncertainty = 1)
    @test (@allocated VortexStreams.calibrate(mapping, -7)) == 0
    @test ismissing(VortexStreams.calibrate(mapping, -1))
    @test_throws ArgumentError VortexStreams.ClockMap(s, s, 3, [left, left])
    aligned = VortexStreams.align_samples(s, s; mapping)
    @test aligned[1].quality == :uncertain
    @test aligned[4].quality == :uncalibrated
    @test aligned[5].match.tick == 8
    @test VortexStreams.align_samples(s, s; mapping, tolerance = 2)[2].match.tick == -8
end

function check_capacity(w)
    @test VortexStreams.available_slots(w) == 3
    @test (@allocated VortexStreams.available_slots(w)) == 0
end

@testset "Recorder capacity" begin
    mktempdir(ENV["VORTEX_TEST_URING_DIR"]) do root
        camera = VortexStreams.create_table(VortexStreams.create(root), :camera; image = (UInt16, 2, 3))
        opts = (; rows_per_file = 4, block_rows = 2, slots = 3, io_depth = 1)
        plan = VortexStreams.recording_capacity(camera; opts..., rate_hz = 4, seconds = 2)
        @test plan.expected_rows == 8
        @test plan.input_bytes_per_second == 4 * (8 + 12)
        @test plan.input_pool_bytes == 6 * (8 + 12)
        @test plan.buffer_ns == 1_500_000_000
        counts = VortexStreams.record(camera; opts...) do w
            check_capacity(w)
            for i in 1:2:7
                Vortex.write(w, (; timestamp = Int64[i, i + 1], image = zeros(UInt16, 2, 3, 2)))
            end
        end
        # Synthetic times exercise the qualification boundaries, not performance.
        ok(c) = VortexStreams.qualifies(plan, c; elapsed_ns = 2_000_000_010, max_drain_ns = 10)
        @test ok(counts)
        @test (@allocated ok(counts)) == 0
        @test !ok(merge(counts, (; rejected = UInt64(1))))
        @test !ok(merge(counts, (; durable = UInt64(7))))
        @test !VortexStreams.qualifies(plan, counts; elapsed_ns = 2_000_000_011, max_drain_ns = 10)
        x = (; image = zeros(UInt16, 128, 128, 0))
        raw = VortexStreams.recording_capacity(x; opts..., rate_hz = 4, seconds = 2)
        packed = VortexStreams.recording_capacity(x; opts..., rate_hz = 4, seconds = 2,
                                           bit_width = 12)
        @test raw.file_bytes > packed.file_bytes
        @test raw.input_bytes_per_second == packed.input_bytes_per_second
        @test_throws ArgumentError VortexStreams.recording_capacity(x; opts..., rate_hz = 0, seconds = 1)
    end
end

function offer_batch(w, batch, start)
    accepted = 0
    for i in 0:31
        accepted += Vortex.write(w, batch, start + 2i; wait = false)
    end
    return accepted
end

@testset "Nonblocking input slots" begin
    mktempdir(ENV["VORTEX_TEST_URING_DIR"]) do dir
        batch = (; x = reshape(UInt16.(1:12), 2, 3, 2))
        opts = (; rows_per_file = 8, block_rows = 2, slots = 5, io_depth = 1)
        @test_throws Vortex.VortexError VortexStreams.record(identity, dir, batch; opts..., slots = 3, adaptive = true)
        counts = VortexStreams.record(dir, batch; opts...) do w
            first = offer_batch(w, batch, 0)
            @test first >= 1
            @test (@allocated offer_batch(w, batch, 64)) == 0
        end
        @test counts.durable + counts.rejected == 128
        @test VortexStreams.verify(VortexStreams.snapshot(dir))
    end
end

@testset "asynchronous tensor recording" begin
    root = ENV["VORTEX_TEST_URING_DIR"]
    batch = (x = reshape(UInt16.(1:12), 2, 3, 2), t = fill(Int64(8), 1, 2))
    options = (; block_rows = 2, rows_per_file = 4, io_depth = 1, slots = 1,
                bit_width = (; x = 7), clock_id = 42, epoch = 1, ticks_per_second = 1000)
    mktempdir(root) do dir
        escaped = Ref{Any}()
        counts = VortexStreams.record(dir, batch; options...) do w
            @test_throws ErrorException VortexStreams.acquire!(w, 0) do b
                escaped[] = b.x
                @test pointer(b.x) isa Ptr{UInt16}
                @test_throws ArgumentError VortexStreams.reject!(w)
                error("sensor stopped")
            end
            @test_throws ArgumentError escaped[][1]
        @test_throws ArgumentError pointer(escaped[])
            @test_throws ArgumentError VortexStreams.acquire!(identity, w, typemax(Int64))
            check_record_allocations(w)
            VortexStreams.reject!(w, 3)
            @test Vortex.write(w, batch, 8; step = 2)
            @test Vortex.write(w, batch, 0; step = 2)
            @test Vortex.write(w, (x = batch.x[:, :, 1:1], t = batch.t[:, 1:1]), 12)
            @test_throws Vortex.VortexError Vortex.write(w, batch, 14)
        end
        @test counts == (; accepted = 9, released = 9, written = 9, published = 9,
                          durable = 9, rejected = 3)
        @test_throws Vortex.VortexError VortexStreams.record(identity, dir, batch; options...)
        s = VortexStreams.snapshot(dir)
        check_clock(s)
        @test VortexStreams.verify(s)
        @test VortexStreams.recovery_report(s).gaps == [4:6]
        x = cat(batch.x, batch.x, batch.x, batch.x, batch.x[:, :, 1:1]; dims = 3)
        a = VortexStreams.open_tensor(s, :x; max_files = 3, max_gather = 7) do a
            check_cursor(a, x)
            return a
        end
        @test_throws ArgumentError VortexStreams.readrows!(similar(x), a, 1:9)
        VortexStreams.open_tensor(s, :x; max_files = 1) do cursor
            parts = VortexStreams.partitions(s)
            @test parts == [1:4, 5:8, 9:9]
            summary = foldl(VortexStreams.combine, (VortexStreams.summarize(cursor, p) for p in parts))
            @test summary.sum == sum(UInt128, x)
            @test cursor.opens == 3
            @test VortexStreams.readrows!(similar(x), cursor, 9:-1:1) == reverse(x; dims = 3)
        end
        # Every unsealed suffix is ignored, even if the data file is intact.
        path = joinpath(dir, "manifest.vxr")
        log = read(path)
        for (n, files) in ((64, 0), (255, 0), (256, 1), (447, 1), (448, 2),
                           (575, 2), (576, 3), (639, 3))
            write(path, log[1:n])
            recovered = VortexStreams.snapshot(dir)
            @test recovered.files == files && isnothing(recovered.stop)
            @test VortexStreams.snapshot(dir).valid_bytes == recovered.valid_bytes
            @test filesize(path) == n
        end
        log[330] ⊻= 1
        write(path, log)
        @test VortexStreams.snapshot(dir).files == 1
        recovered = VortexStreams.snapshot(dir)
        @test VortexStreams.verify(recovered)
        report = VortexStreams.recovery_report(recovered)
        @test report.unknown_tail && report.unsealed_bytes == 384
        @test length(report.orphans) == 2
        rm(VortexStreams.recording_file(s, 1))
        @test_throws Vortex.VortexError VortexStreams.snapshot(dir)
    end
    mktempdir(root) do dir
        c = VortexStreams.record(dir, batch; options..., sync = false) do w
            VortexStreams.reject!(w, 10)
        end
        @test c.accepted == c.durable == 0 && c.rejected == 10
        @test VortexStreams.snapshot(dir).stop == 10
    end
    mktempdir(root) do dir
        @test_throws Vortex.VortexError VortexStreams.record(dir, batch; options...) do w
            Vortex.write(w, (x = fill(UInt16(128), 2, 3, 2), t = batch.t), 0)
        end
        @test isnothing(VortexStreams.snapshot(dir).stop)
    end
    mktempdir(root) do dir
        @test_throws ErrorException VortexStreams.record(dir, batch; options...) do w
            Vortex.write(w, batch, 0)
            Vortex.write(w, (x = batch.x[:, :, 1:1], t = batch.t[:, 1:1]), 2)
            error("abort")
        end
        @test VortexStreams.snapshot(dir).files == 0
        @test isnothing(VortexStreams.snapshot(dir).stop)
    end
    mktempdir(root) do dir
        # An outlier in the last block must switch the entire file to raw.
        low = (x = fill(UInt16(127), 8192, 2),)
        high = (x = fill(UInt16(128), 8192, 2),)
        VortexStreams.record(dir, low; options..., adaptive = true, slots = 2) do w
            for (i, block) in enumerate((low, low, low, high, low, low))
                @test Vortex.write(w, block, 2i)
            end
        end
        s = VortexStreams.snapshot(dir)
        lens = [filesize(VortexStreams.recording_file(s, i)) for i in 1:3]
        @test lens[1] == lens[3] < lens[2]
        @test VortexStreams.verify(s)
        VortexStreams.open_tensor(s, :x) do a
            @test VortexStreams.summarize(a, 7:8).min == 128
            @test VortexStreams.summarize(a, 9:12).max == 127
        end
    end
end

@testset "memfd recording" begin
    mktempdir(ENV["VORTEX_TEST_URING_DIR"]) do dir
        x = reshape(UInt16.(1:120), 5, 3, 8)
        fd = @ccall memfd_create("recording"::Cstring, 0x03::Cuint)::Cint
        Base.systemerror("memfd_create", fd < 0)
        try
            @test (@ccall pwrite(fd::Cint, x::Ptr{UInt16}, sizeof(x)::Csize_t,
                                 0::Int64)::Cssize_t) == sizeof(x)
            @test (@ccall fcntl(fd::Cint, 1033::Cint; 2::Cint)::Cint) == 0
            Vortex.tensor_source(fd, UInt16, size(x); kind = :memfd) do source
                VortexStreams.record(dir, (; x); block_rows = 8, rows_per_file = 8) do w
                    @test Vortex.write(w, (x = source,), 0)
                end
            end
            VortexStreams.open_tensor(VortexStreams.snapshot(dir), :x) do a
                @test VortexStreams.readrows!(similar(x), a, 1:8) == x
            end
        finally
            @ccall close(fd::Cint)::Cint
        end
    end
end

@testset "immutable replication and file jobs" begin
    mktempdir(ENV["VORTEX_TEST_URING_DIR"]) do root
        dir = mkdir(joinpath(root, "data"))
        target = mkdir(joinpath(root, "replica"))
        url = "file://" * target
        x = fill(typemax(UInt64), 64, 2)
        VortexStreams.record(dir, (; x); block_rows = 2, rows_per_file = 2) do w
            Vortex.write(w, (; x), 1)
            Vortex.write(w, (; x), 3)
        end
        s = VortexStreams.snapshot(dir)
        @test_throws Vortex.VortexError VortexStreams.replicate(s, url; max_object_bytes = 512)
        @test !isfile(joinpath(target, "manifest.vxr"))
        @test VortexStreams.replicate(() -> 42, s, url) == 42
        @test isnothing(VortexStreams.replicate(s, url))
        copy = VortexStreams.snapshot(target)
        @test copy.generation == s.generation
        expected = VortexStreams.summarize(s, :x)
        @test expected.sum == UInt128(256) * typemax(UInt64)
        retry(f, jobs) = reverse(map(f, [jobs; jobs[1]]))
        @test VortexStreams.summarize(copy, :x; executor = retry, concurrency = 2) == expected
        @test_throws Vortex.VortexError VortexStreams.summarize(s, :x; executor = (_, _) -> ())
        file = VortexStreams.recording_file(copy, 1)
        open(file, "r+") do io
            write(io, UInt8(0))
        end
        @test_throws Vortex.VortexError VortexStreams.replicate(s, url)
        @test read(file)[1] == 0
        @test_throws Vortex.VortexError VortexStreams.verify(copy)
        @test_throws Vortex.VortexError VortexStreams.replicate(copy, "file://" * mkdir(joinpath(root, "bad")))
        @test !isfile(joinpath(root, "bad", "manifest.vxr"))
    end
end

@testset "parallel encoding and grouped checkpoints" begin
    # Exercise multiple tile groups, partial pages and a non-tile-aligned tail.
    root = ENV["VORTEX_TEST_URING_DIR"]
    x = reshape(UInt16.(mod.(1:262150, 128)), 131075, 2)
    t = reshape(Float32.(1:131074), 65537, 2)
    opts = (; rows_per_file = 4, block_rows = 2, io_depth = 2, slots = 3,
            bit_width = (; x = 7), threads = 3, checkpoint_files = 2, prepare_next = true)
    mktempdir(root) do dir
        @test_throws ArgumentError VortexStreams.record(identity, dir, (; x, t); opts..., threads = 0)
        @test_throws ArgumentError VortexStreams.record(identity, dir, (; x, t); opts..., worker_cpus = [1])
        @test_throws Vortex.VortexError VortexStreams.record(identity, dir, (; x, t); opts...,
                                                       worker_cpus = [1, 1, 1, 1])
        @test_throws ArgumentError VortexStreams.record(identity, dir, (; x, t); opts..., sync = false)
        c = VortexStreams.record(dir, (; x, t); opts...) do w
            for file in 1:2
                for i in 1:2
                    Vortex.write(w, (; x, t), 4(file - 1) + 2(i - 1))
                end
                deadline = time_ns() + 10_000_000_000
                while VortexStreams.progress(w).published < 4file ||
                      (file == 2 && VortexStreams.progress(w).durable < 8)
                    time_ns() < deadline || error("checkpoint timeout")
                    yield()
                end
                @test VortexStreams.progress(w).durable == (file == 1 ? 0 : 8)
            end
            Vortex.write(w, (; x = x[:, 1:1], t = t[:, 1:1]), 8)
        end
        @test c.durable == c.published == 9
        @test isempty(readdir(joinpath(dir, ".pending")))
        s = VortexStreams.snapshot(dir)
        @test VortexStreams.verify(s)
        for (name, data) in pairs((; x, t))
            VortexStreams.open_tensor(s, name) do a
                @test VortexStreams.readrows!(similar(data, size(data, 1), 9), a, 1:9) ==
                    hcat(data, data, data, data, data[:, 1:1])
            end
        end
        path = VortexStreams.recording_file(s, 1)
        open(path, "r+") do io
            for pos in (0, 8193, filesize(path) - 1)
                byte = read(seek(io, pos), UInt8)
                write(seek(io, pos), byte ⊻ 0x01)
                flush(io)
                @test_throws Vortex.VortexError VortexStreams.verify(s)
                write(seek(io, pos), byte)
            end
        end
        @test VortexStreams.verify(s)
        # A surviving seal may reference a lost rename after the last checkpoint.
        # A clean stop still makes any missing file an error.
        rm(VortexStreams.recording_file(s, 3))
        @test_throws Vortex.VortexError VortexStreams.snapshot(dir)
        open(joinpath(dir, "manifest.vxr"), "r+") do io
            truncate(io, s.valid_bytes - 64)
        end
        recovered = VortexStreams.snapshot(dir)
        @test recovered.files == 2 && isnothing(recovered.stop)
        @test VortexStreams.verify(recovered)
        @test_throws Vortex.VortexError VortexStreams.verify(s)
        rm(VortexStreams.recording_file(s, 1))
        @test_throws Vortex.VortexError VortexStreams.snapshot(dir)
    end
    mktempdir(root) do dir
        # The preallocated raw file must be truncated for the packed profile.
        high = copy(x)
        high[end] = 128
        VortexStreams.record(dir, (; x); opts..., adaptive = true) do w
            for (i, block) in enumerate((x, high, x, x, high, high))
                Vortex.write(w, (; x = block), 2i)
            end
        end
        s = VortexStreams.snapshot(dir)
        @test VortexStreams.verify(s)
        @test filesize(VortexStreams.recording_file(s, 2)) < filesize(VortexStreams.recording_file(s, 1))
        VortexStreams.open_tensor(s, :x) do a
            @test VortexStreams.readrows!(similar(x, size(x, 1), 12), a, 1:12) ==
                hcat(x, high, x, x, high, high)
        end
    end
    mktempdir(root) do dir
        bad = copy(x)
        bad[end] = 128
        @test_throws Vortex.VortexError VortexStreams.record(dir, (; x, t); opts...) do w
            Vortex.write(w, (; x = bad, t), 0)
        end
        @test isempty(readdir(joinpath(dir, ".pending")))
        @test VortexStreams.snapshot(dir).files == 0
    end
end
