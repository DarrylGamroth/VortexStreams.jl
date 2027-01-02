# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors

using Test
import Aqua
import Tables
import Vortex
import VortexStreams

if Sys.islinux()
    root = get(ENV, "VORTEX_TEST_URING_DIR", "/dev/shm")
    withenv("VORTEX_TEST_URING_DIR" => root) do
        include("recording.jl")
        include("dataset.jl")
        include("window_batches.jl")
        include("observations.jl")
        @test VortexStreams.has_memory_streams()
        include("memory.jl")
        include("live.jl")
        include("replay.jl")
        include("diskarrays.jl")
    end
end

@testset "Package quality" begin
    Aqua.test_all(VortexStreams)
end
