# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors

# Abruptly exit only the private child. This tests process death, not power loss.
using Test
import Vortex, VortexStreams

function crash_writer(dir, parallel)
    x = fill(UInt16(73), 8192, 2)
    options = parallel ? (; threads = 2, prepare_next = true, checkpoint_files = 2) : (;)
    VortexStreams.record(dir, (; x); block_rows = 2, rows_per_file = 4, io_depth = 1, options...) do w
        for tick in 1:2:5
            Vortex.write(w, (; x), tick)
        end
        deadline = time_ns() + 10_000_000_000
        while true
            p = VortexStreams.progress(w)
            ready = !parallel || isfile(joinpath(dir, ".pending", ".vortex.next"))
            p.durable == (parallel ? 0 : 4) && p.published == 4 && p.released == 6 && ready && break
            time_ns() < deadline || error("timed out waiting for publication")
            yield()
        end
        @ccall _exit(73::Cint)::Cvoid
    end
end

if !isempty(ARGS) && first(ARGS) == "--crash-writer"
    crash_writer(ARGS[2], parse(Bool, ARGS[3]))
else
    @testset "interrupted recording, parallel=$parallel" for parallel in (false, true)
        mktempdir(ENV["VORTEX_TEST_URING_DIR"]) do dir
            julia = Base.julia_cmd()
            project = dirname(Base.active_project())
            command = `$julia --project=$project $(@__FILE__) --crash-writer $dir $parallel`
            @test run(ignorestatus(command)).exitcode == 73
            s = VortexStreams.snapshot(dir)
            @test VortexStreams.verify(s)
            report = VortexStreams.recovery_report(s)
            @test report.files == 1 && report.rows == 4 && report.unknown_tail
            paths = parallel ? [".vortex.next", ".vortex.part"] : [".vortex.part"]
            @test basename.(report.pending) == paths
            @test VortexStreams.recovery_report(VortexStreams.snapshot(dir)) == report
            @test VortexStreams.summarize(s, :x).min == 73
        end
    end
end
