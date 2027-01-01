# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors

using Test
using Random: Xoshiro
import CUDA
import Vortex, VortexStreams
CUDA.allowscalar(false)
@test !isnothing(Base.get_extension(VortexStreams, :VortexStreamsCUDAExt))

function count_window(plan)
    n = 0
    for image in plan
        n += size(image, 3)
    end
    return n
end

function check_device_window(plan)
    rows = count_window(plan)
    @test (@allocated count_window(plan)) == 0
    @test (CUDA.@allocated count_window(plan)) == 0
    return rows
end

if haskey(ENV, "VORTEX_TEST_URING_DIR")
    @testset "CUDA projection of a CPU-written feed" begin
        mktempdir(ENV["VORTEX_TEST_URING_DIR"]) do dir
            ds = VortexStreams.create(dir)
            camera = VortexStreams.create_table(ds, :camera; image = (UInt16, 32, 32), id = UInt32)
            x = rand(Xoshiro(12), UInt16(0):UInt16(127), 32, 32, 19)
            VortexStreams.record(camera; block_rows = 4, rows_per_file = 8, io_depth = 2,
                          time_bounds = true, bit_width = (; image = 7)) do w
                for start in 1:4:19
                    r = start:min(start + 3, 19)
                    Vortex.write(w, (timestamp = Int64.(r), image = x[:, :, r], id = UInt32.(r)))
                end
            end
            VortexStreams.timeline(camera) do t
                w = VortexStreams.window(t, 6, 19)
                counts = Int[]
                Vortex.cuscan(w; select = :image) do plan
                    push!(counts, check_device_window(plan))
                end
                @test counts == [3, 8, 2]
                dest = CUDA.zeros(UInt16, 32, 32, length(w))
                @test VortexStreams.curead!(dest, w, :image) === dest
                @test Array(dest) == x[:, :, 6:18]
                @test_throws ArgumentError VortexStreams.curead!(dest, w, :id)
                @test_throws DimensionMismatch VortexStreams.curead!(CUDA.zeros(UInt16, 1), w, :image)
            end
            VortexStreams.timeindex(camera; capacity = 8) do index
                VortexStreams.gpu_batches(index, :image; capacity = 3) do reader
                    dest = CUDA.zeros(eltype(reader), size(reader))
                    ids = [19, 1, 19]
                    @test VortexStreams.readrows!(dest, reader, ids) === dest
                    @test Array(dest) == x[:, :, ids]
                    @test_throws DimensionMismatch VortexStreams.readrows!(CUDA.zeros(UInt16, 3), reader, ids)
                end
            end
        end
    end
end
