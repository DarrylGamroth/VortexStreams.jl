# VortexStreams.jl

[![CI](https://github.com/DarrylGamroth/VortexStreams.jl/actions/workflows/ci.yml/badge.svg)](https://github.com/DarrylGamroth/VortexStreams.jl/actions/workflows/ci.yml)
[![Coverage](https://codecov.io/gh/DarrylGamroth/VortexStreams.jl/branch/main/graph/badge.svg)](https://codecov.io/gh/DarrylGamroth/VortexStreams.jl)


Record and query independently paced timestamped feeds in Julia. Choose bounded
heap or memfd retention, or publish checkpoints and seal ordinary Vortex files.
A consumer can refresh a timeline, select a time interval, project columns and crop tensors.
File feeds have a clock declaration. All feeds have a schema and block size. Applications
choose how to synchronize feeds and handle missing data.

## Install

Use Julia 1.10 or newer on x86-64 Linux with glibc 2.39 or newer. The
[volatile recorder](#volatile-streams-and-early-checkpoints) runs without
a dataset directory or io_uring. File recording needs io_uring and enough
locked memory for registered buffers. Use `direct_io = false` where the
filesystem cannot support direct I/O.

```julia
using Pkg
# Add this registry once, alongside General.
Pkg.Registry.add(Pkg.RegistrySpec(url = "https://github.com/DarrylGamroth/PackageRegistry.git"))
Pkg.add(["Vortex", "VortexStreams"])
```

To upgrade an existing registry installation, run `Pkg.Registry.update()`
and `Pkg.update("VortexStreams")` in the intended project, then restart
Julia. Check `VortexStreams.has_memory_streams()` after importing the package.
Version 0.1.5 requires Vortex 0.1.4 and the 0.1.3 providers or compatible
updates within the 0.1 series.

This installs [Vortex.jl](https://github.com/DarrylGamroth/Vortex.jl)
and VortexStreams with the [CPU provider](https://github.com/DarrylGamroth/Vortex_jll.jl).
The provider includes the stream API. Embedded DuckDB requires a compatible custom build.
Load DiskArrays 0.4 alongside VortexStreams to enable lazy tensor indexing.

For GPU windows, run `Pkg.add(["CUDA", "VortexCUDA_jll"])` in the same
project before importing either client. The combined library
supports CPU operations immediately. Import CUDA.jl when you need GPU
operations such as `Vortex.cuscan` on a feed window. Existing CPU windows
remain usable without changing providers or restarting Julia.

## Read a recorded feed

Use a [PipeWireAO recorder](https://github.com/DarrylGamroth/pipewireao-recorder)
two-feed run with at least one sealed file. Pass the run directory as the
first script argument.

```julia
import VortexStreams as VS

dataset = VS.open_dataset(joinpath(only(ARGS), "dataset"))
VS.timeline(dataset[:grid]) do timeline
    window = VS.window(timeline)
    @show VS.read(window, :sequence)
end
```

The [feed guide](FEEDS.md) covers schema, live visibility, bounded queries,
key matching and replay. The [recording guide](RECORDING.md) covers queue
capacity, compression, overload and durability. Live visibility can precede
durability. Check final receipts before qualifying a recording.

The [window reduction guide](FEEDS.md#reduce-selected-coordinates) covers
fast Float32 sums, cached summaries and `mapreduce` on selected coordinates.
Both 0.1.3+0 providers include these operations. See the
[reduction benchmarks](benchmark/REDUCTIONS.md) for measurements.

## Tests

From this repository with both registries installed, run

```sh
export VORTEX_TEST_URING_DIR=/dev/shm
julia --project=. -e 'using Pkg; Pkg.instantiate(); Pkg.test()'
julia --project=. test/recording_crash.jl
```

The second check exits child writers abruptly and verifies the surviving
prefix. It does not simulate device power loss.

## Volatile streams and early checkpoints

See [which reader to use](FEEDS.md#choose-a-live-reader) for retention and replay.
Use `MemoryFeed` for bounded retention without a dataset directory. Start
with a file-backed `Feed` when data must survive shutdown.

```julia
import VortexStreams as VS

feed = VS.MemoryFeed((; id = UInt16, image = (UInt16, 32, 32));
                     block_rows = 2, blocks = 32, shared = true,
                     bit_width = (; image = 12))
counts = VS.record(feed; slots = 4) do writer, history
    VS.project(history, (:timestamp, :id, :image); batch_rows = 2) do reader
        accepted = VS.acquire!(writer; wait = false) do block
            block.timestamp .= (100, 110)
            block.id .= (1, 2)
            fill!(block.image, 12)
        end
        # Poll on the consumer side. Admission never waits for a reader.
        if accepted && timedwait(() -> VS.progress(writer).published >= 2, 1) == :ok
            VS.refresh!(reader)
            rows = VS.time_range(reader, 100, 120)
            if !isnothing(rows) && !isempty(rows)
                VS.read(reader, rows) do batch
                    @show batch.id[1] batch.image[2][1, 1]
                end
            end
        end
    end
end
```

The recorder publishes complete blocks asynchronously. A final short block
closes admission. A volatile recording never advances `written` or `durable`.
With `shared = false` (default), the ring lives in the process heap. With
`shared = true`, `io = VS.memfd(history)` returns a read-only Linux descriptor
wrapped as an IOStream. Transfer the descriptor to a trusted peer, close each
owned stream after use and open a reader with
`VS.history(f, feed, io)` using matching geometry, schema and packing.
A descriptor number is local to its process. Holders keep the ring alive
after the producer exits. Use matching native builds.

For a file feed, pass `rows_per_file`, `live_blocks = 1` and
`history_blocks = 32` to `VS.record`. Attach with `VS.history(f, feed)`
while recording.
Zero history blocks restrict reads to the current file checkpoint. Positive
capacity selects the recent encoded ring. This plan works before the first
seal. It reads complete columns from published blocks. Use the seal index for
older rows and final file tails, and bounded observations for reconciliation.

`refresh!` returns a one-based inclusive range of absolute accepted rows.
`time_range` intersects a half-open nanosecond interval with that selection.
Neither operation pins the ring. On eviction, `time_range` and `read` return
`nothing`. Have the callback return a non-`nothing` result to distinguish
success. Borrowed values expire when the callback returns. Use handles on
their opening task. Allocate plans before the hot loop.

## Bounded observations

Use [bounded observations](FEEDS.md#bounded-row-observations) for
fixed-capacity selection, checkpoint reconciliation and sealed replay.

## Maintenance

CI runs the package tests and Aqua on Julia LTS and stable. The stable job
reports Julia coverage to Codecov. Dependabot checks GitHub Actions weekly.
The package is distributed under [Apache-2.0](LICENSE).

### CUDA coverage

The stable CPU job includes the entire package in its coverage report.
Maintainers with write access can supplement it with a real CUDA run.
Codecov tracks the `cuda` flag separately and carries the last report forward
between hardware runs. Rerun after changes to the extension, provider or GPU
tests. A carried report does not establish that a new revision ran on a GPU.

Use a clean checkout of the current main commit. Set `GPU_PROJECT` to a
Julia environment containing this checkout via `Pkg.develop`, Vortex 0.1.4
or later, VortexCUDA_jll, CUDA 6.6 and CoverageTools. Use a fresh checkout
without old coverage files. Run from the repository root on Linux
with a CUDA device, io_uring and direct I/O available.

```bash
set -e
test -z "$(git status --porcelain)"
test -z "$(find ext -iname '*cuda*.cov' -print -quit)"
export VORTEX_TEST_URING_DIR=/dev/shm
julia --project="$GPU_PROJECT" --startup-file=no --code-coverage="@$PWD/ext" test/cuda.jl
julia --project="$GPU_PROJECT" --startup-file=no -e '
    using CoverageTools
    files = filter(f -> occursin("cuda", lowercase(f.filename)), process_folder("ext"))
    LCOV.writefile("lcov.info", files)'
gh workflow run cuda-coverage.yml --ref main -f revision="$(git rev-parse HEAD)" -F report=@lcov.info
```

The workflow checks the commit and extension file list and sends the LCOV
report to Codecov using GitHub OIDC. It runs no CUDA code itself.
