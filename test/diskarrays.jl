# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors

using Test
import DiskArrays
import Vortex, VortexStreams

@testset "DiskArrays tensor indexing" begin
    mktempdir(ENV["VORTEX_TEST_URING_DIR"]) do dir
        x = reshape(UInt16.(1:54), 2, 3, 9)
        VortexStreams.record(dir, (; x); rows_per_file = 4, block_rows = 2, bit_width = 7) do w
            for i in 1:2:9
                Vortex.write(w, (x = x[:, :, i:min(i + 1, 9)],), i)
            end
        end
        d = VortexStreams.open_tensor(VortexStreams.snapshot(dir), :x; max_files = 3) do a
            d = VortexStreams.diskarray(a)
            @test length(DiskArrays.eachchunk(d)) == 5
            @test d[:, :, :] == x
            @test d[CartesianIndex(2, 3, 1)] == x[2, 3, 1]
            @test d[2, 1:2:3, 3:2:8] == x[2, 1:2:3, 3:2:8]
            @test d[1:14] == x[1:14]
            @test d[:, :, 1:0] == x[:, :, 1:0]
            z = similar(x, 1, 2, 6)
            DiskArrays.readblock!(d, z, 1:1, 2:3, 3:8)
            @test z == x[1:1, 2:3, 3:8]
            @test (@allocated DiskArrays.readblock!(d, z, 1:1, 2:3, 3:8)) == 0
            return d
        end
        @test_throws ArgumentError d[1, 1, 1]
    end
end

@testset "Sealed recording batches" begin
    mktempdir(ENV["VORTEX_TEST_URING_DIR"]) do dir
        feed = VortexStreams.create_table(VortexStreams.create(dir), :frames; x = (UInt16, 2, 3))
        x = reshape(UInt16.(1:54), 2, 3, 9)
        VortexStreams.record(feed; rows_per_file = 4, block_rows = 2, time_bounds = true,
                             bit_width = (; x = 7)) do w
            for i in 1:2:9
                rows = i:min(i + 1, 9)
                Vortex.write(w, (timestamp = collect(Int64, rows), x = x[:, :, rows]))
            end
        end
        VortexStreams.timeindex(feed; capacity = 5) do index
            d = VortexStreams.batches(index, :x; capacity = 3, region = (1:2, 2:3)) do r
                a = VortexStreams.diskarray(r)
                @test length(DiskArrays.eachchunk(a)) == 3
                @test a[:, :, :] == x[:, 2:3, :]
                @test a[2, :, 3:2:9] == x[2, 2:3, 3:2:9]
                z = similar(x, 1, 2, 7)
                DiskArrays.readblock!(a, z, 2:2, 1:2, 3:9)
                @test z == x[2:2, 2:3, 3:9]
                @test (@allocated DiskArrays.readblock!(a, z, 2:2, 1:2, 3:9)) == 0
                return a
            end
            @test_throws ArgumentError d[1, 1, 1]
        end
    end
end
