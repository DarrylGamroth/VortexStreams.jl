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
Pkg.add("VortexStreams")
```

This installs [Vortex.jl](https://github.com/DarrylGamroth/Vortex.jl)
and its [CPU provider](https://github.com/DarrylGamroth/Vortex_jll.jl).
Add `Vortex` directly for examples that import it. The provider includes
the stream API. CUDA and embedded DuckDB need a separate compatible build.
Load DiskArrays 0.4 alongside VortexStreams to enable lazy tensor indexing.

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

## Tests

From this repository with both registries installed, run

```sh
export VORTEX_TEST_URING_DIR=/dev/shm
julia --project=. -e 'using Pkg; Pkg.instantiate(); Pkg.test()'
julia --project=. test/recording_crash.jl
```

The second check exits child writers abruptly and verifies the surviving
prefix. It does not simulate device power loss.

## Maintenance

CI runs the package tests and Aqua on Julia LTS and stable. The stable job
reports Julia coverage to Codecov. Dependabot checks GitHub Actions weekly.
The package is distributed under [Apache-2.0](LICENSE).
