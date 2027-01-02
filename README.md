# VortexStreams.jl

[![CI](https://github.com/DarrylGamroth/VortexStreams.jl/actions/workflows/ci.yml/badge.svg)](https://github.com/DarrylGamroth/VortexStreams.jl/actions/workflows/ci.yml)
[![Coverage](https://codecov.io/gh/DarrylGamroth/VortexStreams.jl/branch/main/graph/badge.svg)](https://codecov.io/gh/DarrylGamroth/VortexStreams.jl)


Record and query independently paced timestamped feeds in Julia. Writers
publish live checkpoints and seal ordinary Vortex files. A consumer can
refresh a timeline, select a time interval, project columns and crop tensors.
Each feed has its own clock declaration, schema and block size. Applications
choose how to synchronize feeds and handle missing data.

## Install

Use Julia 1.10 or newer on x86-64 Linux with glibc 2.39 or newer. Recording
requires io_uring, sufficient locked memory and storage supporting direct I/O.

```julia
using Pkg
# Add this registry once, alongside General.
Pkg.Registry.add(Pkg.RegistrySpec(url = "https://github.com/DarrylGamroth/PackageRegistry.git"))
Pkg.add(["Vortex", "VortexStreams"])
```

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
These require a [newer native build](benchmark/REDUCTIONS.md). The published
0.1.2+0 providers still support the existing reader API.

## Tests

From this repository with both registries installed, run

```sh
export VORTEX_TEST_URING_DIR=/dev/shm
julia --project=. -e 'using Pkg; Pkg.instantiate(); Pkg.test()'
julia --project=. test/recording_crash.jl
```

The second check exits child writers abruptly and verifies the surviving
prefix. It does not simulate device power loss.

## Bounded observations

VortexStreams 0.1.4 requires Vortex 0.1.3 and the 0.1.2 providers or
compatible updates within the 0.1 series. CPU installation needs no CUDA.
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
Julia environment containing this checkout via `Pkg.develop`, Vortex 0.1.3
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
