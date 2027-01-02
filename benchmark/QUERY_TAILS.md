<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- SPDX-FileCopyrightText: Copyright the Vortex contributors -->

# Command tails and fast Float32 reductions

This follows up on the [first Julia comparison](REDUCTIONS.md). The two
questions are independent. REVOLT command p99 included a short burst
after idle. For frame throughput, the compiler generated an extra call
per group of 16 values in the Rust reduction shared by both callers.

## Why short command runs vary

A 501-call nearest-rank p99 is the sixth slowest sample. A slow first
handful of queries can move it considerably. Both drivers sleep for 5 ms
after setup so the single-core runtime can finish initialization. That
gives the core time to idle. Eight untimed command reads take less than
half a millisecond at full speed.

We profiled the new CPU artifact on Julia 1.13.6 in a separate diagnostic
run. Ten paired trials per mode alternated 8 and 128 warm-ups after
the same sleep. Each measured 501 queries. A slow call here means more
than 1.5 times the median for calls 101–501 in its own trial. We counted
the first 12 calls separately. These are diagnostic thresholds, not
application deadlines.

| Mode | Warm-ups | Trials with slow starts | Slow in first 120 | Slow in remaining 4,890 |
| --- | ---: | ---: | ---: | ---: |
| Ordered | 8 | 5/10 | 17 | 4 |
| Ordered | 128 | 0/10 | 0 | 7 |
| Fast | 8 | 6/10 | 31 | 4 |
| Fast | 128 | 0/10 | 0 | 3 |

For each burst the first complete 300,000-cycle interval took 101–113 µs.
The typical interval later in the trial took about 55 µs. That corresponds
to about 2.7 versus 5.4 GHz of effective progress. The cycle rate and the
warm-up intervention implicate core ramp-up. Elapsed time between thread
samples can also include descheduling. We cannot reconstruct frequency
or scheduling for the earlier benchmark from its sorted percentiles.

[Cycle trace summaries](reduction-frequency.csv) retain the first ten
latencies and first eight complete sampling intervals in ns per trial.
The probe varied only the number of warm-ups and logged the existing
`begin_ns` after timing. We attached `rtc-perf record --clockid mono
-e cycles -c 300000 -t TID` to the Julia reader thread on CPU 14, read
timestamps with `rtc-perf script -F time,period --ns` and matched them to
each measured interval. No kernel symbol resolution was needed.
Counter interrupts add overhead. These runs are separate from the
unprofiled timings below.

## What changed in Rust

Disassembly of the original AVX-512 kernel showed a call to the zip
iterator constructor for every 16 coordinates. The helper prologue
and spill code differed between builds. The fork enables frame pointers
on Unix. The standalone workspace leaves the compiler default in place.

We rebuilt just `vortex-dataset` with `-Cforce-frame-pointers=yes` and
relinked the same Rust executable. The old loop reproduced the gap without
Julia. Enumerating each fixed group directly removed the call. The new
kernel holds all 16 Float64 accumulators in registers. It preserves the
lane assignment, carry, scalar tail and total ordering of extrema.
The ordered path is unchanged. No writer, acquisition or format changes
were required.

| LLOWFS median (µs) | Standalone | Standalone with frame pointers | Julia via JLL |
| --- | ---: | ---: | ---: |
| SPIDERS before | 252.09 | 268.60 | 269.24 |
| SPIDERS after | 124.67 | 125.19 | 126.66 |
| CAL2 before | 719.26 | 767.02 | 767.26 |
| CAL2 after | 352.70 | 353.38 | 351.72 |

With frame pointers enabled the old Rust medians were within 0.3% of
the old Julia medians on both workloads. After the change the Julia median differs
from standalone by +1.6% on SPIDERS and −0.3% on CAL2. The shared library
keeps frame pointers. No compiler flags need changing in production.

## Unprofiled comparisons

All 400,224 calls across 224 accepted trials returned the expected
results with zero measured Rust heap allocations and zero Julia allocated
bytes. Plan creation, compilation, warm-up and export are outside the
measurement. User-supplied callbacks can allocate.

Medians of eight per-trial nearest-rank percentiles, in µs. Each driver
measured the same time filter and compared every result with its own
materialized reference. **All samples count**, including the opening
burst, after the original eight warm-ups.

| REVOLT commands, 5,001 calls | Rust p50 / p99 | Julia p50 / p99 | Rust / Julia p99.9 |
| --- | ---: | ---: | ---: |
| Ordered before | 44.03 / 46.21 | 44.32 / 47.12 | 63.42 / 64.03 |
| Ordered after | 44.05 / 46.51 | 44.35 / 46.93 | 59.59 / 58.07 |
| Fast before | 39.85 / 42.12 | 40.75 / 43.11 | 57.41 / 58.69 |
| Fast after | 33.19 / 35.35 | 33.62 / 35.89 | 50.87 / 51.35 |

Separate shorter runs show how easily the apparent ranking changes.

| REVOLT commands, 501 calls | Rust p50 / p99 | Julia p50 / p99 |
| --- | ---: | ---: |
| Ordered before | 43.93 / 59.52 | 44.07 / 49.59 |
| Ordered after | 43.90 / 60.74 | 44.22 / 52.91 |
| Fast before | 39.71 / 55.30 | 40.54 / 54.55 |
| Fast after | 33.20 / 51.06 | 33.30 / 51.17 |

The old ordered Julia p99 ranged from 46.38 to 47.80 µs over the full
trials. Restricting each of those **same** trials to the first 501 calls
gave 46.75–68.75 µs. Rust showed the same sensitivity (46.07–85.38 µs).
We did not reproduce a sustained Julia-specific tail penalty of 17 µs.
A periodic application can encounter idle-to-active transitions repeatedly.
For that use case keep post-idle latencies separate and measure at the
application cadence. Do not use the closed-loop p99 as a deadline bound.

| Fast frame summary, 501 calls | Rust p50 / p99 | Julia p50 / p99 |
| --- | ---: | ---: |
| SPIDERS before | 252.09 / 264.35 | 269.24 / 282.09 |
| SPIDERS after | 124.67 / 133.91 | 126.66 / 136.38 |
| CAL2 before | 719.26 / 759.34 | 767.26 / 800.15 |
| CAL2 after | 352.70 / 371.88 | 351.72 / 371.36 |

## Reproduction and checks

The three clean sibling checkouts in `~/workspaces/codex` started on
`dgamroth/julia-query-kernels`. Work continued on `dgamroth/query-tail`.

| Component | Before | After |
| --- | --- | --- |
| vortex-stream | `e8e3706` plus trace export `a5aa623` | [bf8e6ae](https://github.com/DarrylGamroth/vortex-stream/commit/bf8e6ae82c106daf6e28305efbc04f967b802898) |
| Vortex fork | `390cc9b1e` | `1d948855c` |
| VortexStreams.jl | `47964f7` | `249d460` adds trace export only |

Use the [earlier build and fixture commands](REDUCTIONS.md#reproduce)
with the revisions above. The machine, compiler, codegen units,
recording sizes, query ranges and affinity match that run. The comparison
used CPU 14, SMT sibling 30, driver on 15, AMD P-state
active, powersave governor and performance energy preference. For the
frame-pointer control use a clean target and a Rust compiler wrapper
that appends `-Cforce-frame-pointers=yes` only for `--crate-name vortex_dataset`.
All other Rust dependencies, the command line and target CPU stay the same.
The new standalone binaries preceded a comment and a regression test.
The JLL used the pinned commit including both.

For Julia, omit the `VORTEX_LIBRARY` export. Package each instrumented CPU
library and matching header with `pack.jl` from a private copy of
Vortex_jll.jl `b96a51d`. Point the copy's artifact download URL to the local
archive using `file://`. Develop that copy, Vortex.jl 0.1.3 and VortexStreams.jl
in isolated projects. Verify `Vortex.libvortex == Vortex_jll.libvortex_ffi`
and `VortexStreams.has_window_reductions()`. Use separate Julia processes.
The before and after artifact tree hashes are
`cef8f2259cffb2eb68640a6d36efd0682eef3b11` and
`908bd163d937fa5c0632039ceab40dad79652e2e`.
These are local benchmark artifacts. The 0.1.2+0 provider lacked the
reduction exports. Both 0.1.3+0 providers now include them. Use the
registered packages for normal queries.

Set `VX_BENCH_SAMPLES` to a private tmpfs file to capture one duration
in ns per line in time order. Both drivers overwrite the file after the
allocation assertions and before sorting. Use separate files for concurrent
runs. For the main trials, alternate randomized case and engine orders
with their reverses. Hold the shared timing lock and monitor other
userspace processes. Sample before and during each trial, every 150 ms
or sooner. Retry when one process uses at least three ticks in an interval
or six ticks/s across the trial with a three-tick floor. The host was
busy for extended periods. We retried 38 measured trials
for activity in the completed series. An earlier attempt hit the
waiting limit before completing any pair. This check can miss short-lived
work.

[Per-trial results](reduction-tail-trials.csv) use ns. `later` percentiles
exclude the first 128 timed calls for diagnosis only. The slow counts use
the same rule as the cycle probe. `first12_ns` preserves time order.
The primary timings are on sealed synthetic tmpfs data. Each five-second
fixture run reported zero native allocations and lossless acquisition on
all four feeds. The reader changes introduce no producer work.
These measurements do not cover sustained NVMe writes or CUDA.

The 57 focused Rust release tests passed with 64 MiB locked memory,
including the stalled-consumer and cross-chunk cancellation cases.
An initial shell run lacked enough locked memory for io_uring registration.
The Julia suite including Aqua passed 529 checks each on 1.10.14 and
1.13.6. A fresh artifact depot loaded the optimized archive without a
library override on 1.13.6.
