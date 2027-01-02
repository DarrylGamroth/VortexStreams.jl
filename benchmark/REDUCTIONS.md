<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- SPDX-FileCopyrightText: Copyright the Vortex contributors -->

# Filtered window reductions from Julia and Rust

See the [follow-up comparison](QUERY_TAILS.md) for the REVOLT latency
traces, the faster Float32 loop and local JLL measurements. The results
below describe the earlier implementation.

For ordered summaries, Julia's median latency was within 1.5% of
standalone Rust on all six feeds. The native Float32 energy reduction
through Julia was within 1.2%. Fast summation lowered Julia's LLOWFS
median by 36–37% compared with ordered summation, with a possible change
in rounding. See the [API and numerical contract](../FEEDS.md#reduce-selected-coordinates).

## Sealed tmpfs queries

Each cell gives **p50 / p99 in µs**, taking the median of each percentile
across four trials. Energy uses `mapreduce(abs2 ∘ Float64, +, w; init = 0.0)`.
The callback column uses an equivalent Julia lambda over borrowed spans.
Cached trials repeat the same selection with a warm 2,048-block reservation.
These times do not predict the cost of misses as the window moves.
The Classic camera uses packed UInt16. The other feeds use Float32.

| Profile | Feed | Operation | Rust | Julia | Julia callback |
| --- | --- | --- | ---: | ---: | ---: |
| REVOLT Classic | commands | Ordered | 43.75 / 46.34 | 43.82 / 63.77 | — |
| REVOLT Classic | commands | Fast | 39.80 / 43.17 | 40.35 / 63.06 | — |
| REVOLT Classic | commands | Cached | 0.60 / 0.63 | 0.61 / 0.64 | — |
| REVOLT Classic | commands | Energy | 43.27 / 46.13 | 43.38 / 46.35 | 43.63 / 47.30 |
| REVOLT Classic | camera | Ordered | 366.82 / 382.28 | 372.26 / 386.81 | — |
| REVOLT Classic | camera | Cached | 0.48 / 0.52 | 0.49 / 0.52 | — |
| SPIDERS | commands | Ordered | 106.36 / 114.10 | 106.87 / 114.11 | — |
| SPIDERS | commands | Fast | 89.87 / 97.05 | 91.58 / 97.56 | — |
| SPIDERS | commands | Cached | 1.14 / 1.18 | 0.94 / 1.19 | — |
| SPIDERS | commands | Energy | 106.07 / 110.59 | 105.49 / 115.24 | 106.25 / 115.08 |
| SPIDERS | LLOWFS | Ordered | 422.10 / 431.49 | 422.05 / 436.31 | — |
| SPIDERS | LLOWFS | Fast | 251.91 / 263.48 | 268.62 / 283.04 | — |
| SPIDERS | LLOWFS | Cached | 0.46 / 0.52 | 0.50 / 0.53 | — |
| SPIDERS | LLOWFS | Energy | 412.26 / 426.41 | 416.71 / 430.23 | 416.70 / 429.51 |
| CAL2 | commands | Ordered | 643.32 / 661.78 | 643.20 / 657.07 | — |
| CAL2 | commands | Fast | 427.66 / 442.56 | 442.98 / 460.19 | — |
| CAL2 | commands | Cached | 1.42 / 1.45 | 1.41 / 1.44 | — |
| CAL2 | commands | Energy | 632.90 / 646.59 | 635.32 / 651.43 | 636.57 / 650.31 |
| CAL2 | LLOWFS | Ordered | 1208.17 / 1224.15 | 1208.37 / 1238.50 | — |
| CAL2 | LLOWFS | Fast | 718.12 / 742.64 | 764.57 / 785.21 | — |
| CAL2 | LLOWFS | Cached | 0.47 / 0.53 | 0.51 / 0.54 | — |
| CAL2 | LLOWFS | Energy | 1179.94 / 1204.46 | 1193.95 / 1209.03 | 1192.78 / 1209.48 |

The REVOLT command p99 was higher in Julia for both ordered and fast
summaries. The cause is unresolved. Individual runs varied substantially.
One SPIDERS fast command trial in Rust reached 4.11 ms p99. The CSV retains
all 196 final trials, including that outlier. No final trial triggered a
retry for competing activity.

All 71,796 measured calls (32,088 Rust and 39,708 Julia) matched their
references. Native heap allocations and Julia bytes allocated were zero
in the measured loops. The native counter covers Rust allocations and
reallocations on all threads in the library. It excludes external
allocators. One preliminary Julia SPIDERS fast trial without a setup
pause failed the native allocation check. Its count and source were not
isolated. Both drivers now allow 5 ms for runtime setup before warm-up,
and the Julia assertion reports the count on failure. No pause or
counter reset occurs inside a timed loop.

## Separating the caller from the native build

For fast LLOWFS summaries Julia took 6.6% longer on SPIDERS and 6.5%
longer on CAL2 than the standalone Rust executable. To measure caller
effects, a separate Rust loop called the same native function on the
same reader in the Julia process on CPU 14. Aligning the 16 Float64
accumulators to 64 bytes reduced sensitivity to the caller's stack
layout. After alignment the two callers' medians agreed within 0.05%.
The remaining difference between standalone and shared-library runs
cannot be assigned to Julia call overhead from these results.

| LLOWFS median (µs) | Rust before | Julia before | Rust aligned | Julia aligned |
| --- | ---: | ---: | ---: | ---: |
| SPIDERS | 275.03 | 289.66 | 270.80 | 270.90 |
| CAL2 | 783.78 | 821.92 | 768.88 | 769.19 |

The [control data](reduction-controls.csv) use ns. Rows without padding
compare alternating callers for four rounds after one warm round.
A Rust shim built with `rustc -O --crate-type cdylib` received the
`vx_window_reader_summary` function pointer, the handles and a preallocated
timing array. It verified all five output words against the first summary
on each of 201 calls using `Instant`. Julia used `time_ns` and compared the
returned tuple. The control checks consistency on a shared reader. The
main trials separately check correctness against materialized results.

The padded rows vary the Rust caller alone. Four shims kept 16, 32, 48
or 64 bytes of stack storage live across the loop with `black_box`.
Across three rounds per layout the range of layout medians narrowed from
275–290 to 269.8–270.2 µs on SPIDERS and from 784–827 to 769.6–772.6 µs
on CAL2. The [earlier standalone trials](reductions-before.csv) used
vortex-stream `aebe807` and fork `6a78a2c78` before alignment.

## Validation

Each five-second recording run reported zero steady-state Rust allocations.
No acquisition code changed. The 59 focused Rust release tests passed,
including the stalled-publication checks. With the local CPU library
the Julia test suite including Aqua passed 528 checks each on 1.10.14 and
1.13.6. The published CPU provider passed 509 checks on 1.13.6 with
`has_window_reductions()` false. These trials do not exercise CUDA.

## Reproduce

Start with the sibling checkouts in `~/workspaces/codex`. Each was clean
before branching to `dgamroth/julia-query-kernels`. The baseline commits
were `2afee6e` (vortex-stream), `4d5b55c52` (vortex) and `42168ad`
(VortexStreams.jl). These trials used the following revisions.

| Component | Source |
| --- | --- |
| Rust reader and native benchmark | [e8e3706](https://github.com/DarrylGamroth/vortex-stream/commit/e8e370684e3ba5b194fbd1dc11a02988a584d300) |
| Vortex fork with the updated C interface | `390cc9b1e` |
| Julia reader | `a9e092a` and Vortex.jl 0.1.3 |

JLLs from 0.1.3+0 include these entry points. To repeat the original
allocation-counting experiment with its exact revisions, use a separate
process with the matching native build. No changes to
package preferences or a running recorder are necessary.

```sh
export CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16
(cd vortex && cargo build --release --locked -p vortex-ffi --features stream,allocation-count)
(cd vortex-stream && cargo build --release --locked -p vortex-stream-bench \
    --features pipelines,bench-reads --bin scientific --bin read_policy)
export VORTEX_LIBRARY="$PWD/vortex/target/release/libvortex_ffi.so"
bin="$PWD/vortex-stream/target/release"
export TMPDIR=/dev/shm VX_RTC_FIRST_CPU=8 VX_RTC_FILE_ROWS=64
export VX_RTC_BLOCK_ROWS=4 VX_RTC_SLOTS=16 VX_RTC_HISTORY_BLOCKS=32
export VX_RTC_QUERY_TRACE=1 VX_RTC_SUMMARY_SECONDS=0
root=$(mktemp -d /dev/shm/reader-XXXXXXXX)
for name in classic spiders cal2
do
    taskset -c 8-15 "$bin/scientific" rtc "$root/$name" "$name" 5 history \
        >"$root/$name.csv" 2>"$root/$name.log"
done
VX_BENCH_REDUCTION=fast taskset -c 14 "$bin/read_policy" 501 "$root/cal2" commands 1256000000
taskset -c 14 julia --startup-file=no --project="$project" \
    VortexStreams.jl/benchmark/reductions.jl "$root/cal2" commands fast 501
```

Set `project` to an isolated Julia environment with Vortex and the local
VortexStreams.jl checkout. For repeated trials omit the four script
arguments and send tab-separated root, field, mode and repetitions on
standard input, one case per line. Use `commands` for each recording,
`camera` for Classic and `llowfs` for the other frames. The Rust driver
takes the exclusive upper bound in ns. Use 1,100,000,000 for frames and
1,256,000,000 for commands. Omit commas on the command line. The Julia
driver infers the same bounds. Leave `VX_BENCH_READ` unset.

The host was a Ryzen 9 9950X3D with SMT, Linux 6.12.122+deb13-amd64,
Rust 1.101.0 and Julia 1.13.6 with one compute thread. The benchmark service used
CPUs 8–15, a 64 MiB locked memory limit and no swap. Each timed reader
used CPU 14, the harness CPU 15. The standalone binary links the upstream
Vortex revision in vortex-stream's lockfile. The Julia library links the
fork and the same vortex-stream revision. Differences include native
build and runtime effects as well as the language boundary.

Each case applies `quality == 0` to a fixed interval starting at 1 s.
Reference values come from separate materialized reads. The selected counts
and logical bytes must agree between engines. Inputs allow exact summary
and energy comparisons. Both drivers warm each operation eight times and
check every timed result. The measured interval covers each synchronous
call through result validation. It excludes startup, Julia compilation,
plan construction, initial cache fill, reference generation and reporting.
The Rust process starts afresh for every case. Julia reuses its process
and opens a new plan per case.

Python shuffled the cases with seeds 313 and 314. For each seed we ran
the shuffled order and its reverse, also reversing engine order.
Each command trial has 501 calls, each frame trial 201.
A timing lock serializes cooperating jobs. The harness samples other
userspace processes before each trial and at up to 245 ms intervals.
It retries if one process uses at least four ticks per interval or
six ticks/s over the case with a four-tick floor. Short interruptions
can escape detection. The [trial CSV](reductions.csv) gives elapsed,
nearest-rank percentile and maximum times in ns. `allocations` counts
native allocator calls. `julia_bytes` is blank for Rust. These are
closed-loop, warm read timings on synthetic sealed recordings. They
cannot qualify acquisition capacity, device I/O or real-time deadlines.
