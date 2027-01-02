<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright the Vortex contributors
-->

# Recording and analyzing tensor streams

For a bounded volatile stream use [MemoryFeed](README.md#volatile-streams-and-early-checkpoints).
It has no directory, file rotation or durable receipts. Compare
[the four storage modes](FEEDS.md#choose-a-live-reader) before choosing
a writer. The file layout and recovery rules below apply to file recordings.

The experimental Linux recorder accepts one stream of named, fixed-shape
primitive tensors. Give each stream and each restart a fresh, existing
directory. Share a clock ID and epoch only between synchronized sensors.
The numbered files are ordinary Vortex tensor files. The acquisition index
is a separate experimental format. Keep the index with the data.

For independently paced timestamped feeds, use the [dataset guide](FEEDS.md).
Distinguish late source offers from full queues. Measure
startup separately and reconcile both kinds of loss over the whole run.

## Acquire

This example records two full blocks, reports two missing samples, and stops
after a final three samples. The last dimension is always the sample axis.

```julia
import Vortex, VortexStreams
dir = mktempdir(pwd())
example = (frames = Array{UInt16}(undef, 128, 256, 8),)
counts = VortexStreams.record(dir, example; rows_per_file = 16, block_rows = 8,
                       slots = 4, io_depth = 2, bit_width = 12,
                       clock_id = 7, epoch = 1, ticks_per_second = 1000) do w
    for tick in (0, 8)
        VortexStreams.acquire!(w, tick) do block
            fill!(block.frames, tick)
        end
    end
    VortexStreams.reject!(w, 2)
    VortexStreams.acquire!(w, 18; rows = 3) do block
        fill!(block.frames, 18)
    end
end
@assert counts.durable == counts.accepted == 19
@assert counts.rejected == 2
```

The callback runs on the opening Julia task. A synchronous native producer can
borrow `pointer(block.frames)` inside the callback. Write every element before
returning and retire any outstanding DMA access even on error. Raw pointers
cannot enforce expiration. Checked views reject access after return. Nested
reservations, use from a different task and submissions after a short block
fail. A throwing fill callback cancels the
reservation. If an exception escapes the outer callback, previously queued
full files can still finish. Unpublished partial data is abandoned. Only
normal completion emits a stop record. Never reuse a source after a failed
GPU fence until its device accesses have demonstrably retired.

- For pausable sources the default call waits for a free input slot.
- For a fixed-rate source use `wait = false`. A full pool skips the callback,
  counts the rejected rows and returns false. Do not retry that interval
  or count it twice. If an upstream device reports additional known losses,
  call `reject!` with the sample count. Device losses remain unknown otherwise.
- `Vortex.write(w, batch, tick; step = 1, wait = true)` copies from dense
  host arrays, memfd or CPU-mapped DMA-BUF into the pool. Finish producer
  fences first. The stable input may be refilled after return. A ready DMA-BUF
  can still wait for kernel synchronization. Nonblocking admission alone
  cannot guarantee a deadline.
- `progress(w)` reports accepted, released, written, published, durable and
  rejected sample counts. Release follows the encoder's last input read.
  Written counts files whose data segments have completed. The publisher
  may still be writing a footer. Published counts complete manifest seals.
  `sync = false` leaves durable at zero. An encoder or publisher fault can
  still invalidate accepted data. A nonblocking producer can see a generic
  disconnect before the detailed worker error is available at finish.
- The default fixed plan rejects overflow. With `adaptive = true` the worker
  checks a whole file before choosing the packed or raw plan. It skips packing
  columns without page savings. One outlier in a candidate column switches
  that file to raw. This increases admission-to-write latency. Reserve at least
  `rows_per_file ÷ block_rows` slots. No values are truncated.

Rust applications can use the same recorder without an FFI call. The schema is
the existing Vortex struct dtype. This fragment assumes a single UInt16 column.

```rust
let options = StreamOptions::new(4096, 8);
let mut recorder = options.record(session, directory, dtype, &[12], 8, [7, 1, 1000])?;
while let Some(tick) = sensor.next_tick()? {
    if let Some(mut lease) = recorder.try_acquire(8)? {
        sensor.read_into(lease.column::<u16>(0)?)?;
        lease.submit(8, tick, 1)?;
    } else {
        sensor.discard_current_block()?;
    }
}
let counts = recorder.finish()?;
```

Use `acquire()?` on a pausable source. Dropping an unsubmitted reservation
cancels it. The lower-level `reserve(false)` permits retry without counting
a gap. Submit a short block only at clean stop.

### Input capacity

`slots` is the total number of preallocated input blocks. All offers draw
from a single FIFO pool. An immediate offer checks the queue once and
reports a gap when full. A cancelled reservation is reused first.
For adaptive encoding the pool must hold at least one file. Use
`VortexStreams.available_slots(w)` between callbacks to measure headroom.

Rebuild the matching native library when updating the Julia package.
The experiment with `hot_slots`, `overflow_blocks`, `single_issuer` and
`batch_columns` has ended. Remove these options from earlier examples.

### Capacity qualification

Start with the actual feed schema, rate and storage settings. This uses
the writer's block layout and serialized footer without creating a file.
Pass either a `Feed` or the same named tuple of tensor examples used by
`record`. The following camera has no additional metadata columns.

```julia
camera = (; image = Array{UInt16}(undef, 352, 352, 0))
settings = (; rows_per_file = 128, block_rows = 8, slots = 16,
            io_depth = 4, bit_width = 12)
plan = VortexStreams.recording_capacity(camera; settings..., rate_hz = 500, seconds = 75)
plan.input_bytes_per_second
plan.storage_bytes_per_second
plan.recording_bytes
plan.input_pool_bytes + plan.registered_bytes
plan.buffer_ns
```

Sum the byte rates and byte counts across concurrent feeds. Budget for
temporary files, filesystem allocation, catalogs and free space separately.
Allow for the active and prepared files at rotation. Use the shortest
buffer interval among feeds when considering a shared interruption.
The input pool covers `slots * block_rows / rate_hz` seconds only when
empty. Registered output buffers are for outstanding writes. Neither
pool is a historical query cache. Plan fixed-width and uncompressed
profiles separately. A fixed bit width requires every value to fit.

Qualify on the target filesystem with all feeds running together and
representative analysis. Start timing after initialization, immediately
before the first scheduled offer. Keep the offer schedule independent of
the worker. Use `VortexStreams.acquire!(writer; wait = false)` and sample
`VortexStreams.available_slots(writer)` between callbacks. Include final drain.
For each feed, use the final counts returned by a successful synced
`record` and an explicit allowance for shutdown, for example

```julia
VortexStreams.qualifies(plan, counts; elapsed_ns, max_drain_ns = 250_000_000)
```

The result requires the full interval, all requested rows through durable
publication, no rejection and an elapsed time within the allowance.
Exclude setup and any warm-up samples from both sides of the comparison.
The check assumes independent pacing. It cannot detect a sensor dropping
frames upstream or prove a future uninterrupted run. Inspect sequence
numbers, verify the recording and report late callbacks separately.
SRTC query deadlines are best effort and do not enter the loss check.

### Throughput settings

The default uses one encoder, demand-driven file creation and one checkpoint
per file. To tune the CPU path, pass the following options to `VortexStreams.record`.
This example assumes 128 × 256 UInt16 frames and a producer on CPU 1.

```julia
settings = (; block_rows = 64, rows_per_file = 16384, slots = 8, io_depth = 8,
            bit_width = 7, threads = 3, prepare_next = true, checkpoint_files = 1,
            worker_cpus = (2, 4, 5, 7))
```

Use `bit_width = 0` for raw storage. Only use seven bits for values in 0–127.
Raw storage still checksums the data and copies it to the registered output.
Direct acquisition eliminates the copy from a separate source array into the
recorder's input pool. A full block is 4 MiB here and a file holds 1 GiB of input.

The equivalent Rust configuration uses the recording module's `RecordingOptions`.

```rust
use vortex_stream::tensor_writer::recording::RecordingOptions;

let options = RecordingOptions {
    threads: 3,
    prepare_next: true,
    worker_cpus: vec![2, 4, 5, 7],
    ..RecordingOptions::new(8)
};
let mut recorder = StreamOptions::new(16384, 64)
    .record_with(session, directory, dtype, &[7], [7, 1, 1000], options)?;
```

- The encoder owns the registered I/O ring. Additional workers share raw
  copies or range checking and packing, plus page checksums. The barrier
  precedes each I/O submission. Short segments can run on the encoder alone.
- Omit `worker_cpus` for normal scheduling. On isolated Linux CPUs, assign
  one distinct allowed CPU per encoder participant, followed by one shared
  by the preparer and publisher. The recorder leaves the producer's affinity
  unchanged. Choose IDs appropriate to the host.
- With `prepare_next = true`, allow disk space for one additional full
  private file, sized for raw data with adaptive encoding. Creation, allocation
  and header writes overlap acquisition. Two registered file descriptors
  share the existing I/O buffers. Blocks for the next file can start while
  the last writes of the previous file complete. Its footer and syncs run
  on the publisher. Two reusable metadata pages bound this overlap.
  A slow device can still fill both the I/O window and the input pool.
- `checkpoint_files = N` groups directory and manifest syncs. Every file
  still receives a data sync when `sync = true`. Published rows can advance
  ahead of durable rows. Only durable rows have a completed checkpoint.
  A producer that pauses mid-group can wait indefinitely for a durability
  threshold unless it submits more data or finishes the recording. Clean
  stop checkpoints any partial group. Leave the interval at one with
  `sync = false`, which never acknowledges durability.

Budget input bytes as slots × block rows × the sum of uncompressed bytes
per tensor sample. Separately reserve up to `io_depth` page-rounded segments
sized for the largest encoded column, including trailer and padding. Adaptive
plans size segments for raw input. Parallel encoding also reserves eight
bytes per 4 KiB page of the largest registered segment for checksum scratch. Check the locked-memory limit for all
simultaneous writers and readers. For a burst of S samples and an interruption
of T seconds at rate R, budget at least ceil((R × T + S) / block_rows) **free**
slots in addition to those retained by the producer or worker. Measure the
worst service interruption with the actual storage, durability and producer.

## Reopen, verify and read

```julia
s = VortexStreams.snapshot(dir)
@assert VortexStreams.verify(s)
report = VortexStreams.recovery_report(s)
@assert report.gaps == [16:17]
@assert ismissing(VortexStreams.locate(s, 17))
@assert VortexStreams.locate(s, 18).row == 17

import DiskArrays

VortexStreams.open_tensor(s, :frames; max_files = 2, max_gather = 8) do cursor
    out = Array{UInt16}(undef, 128, 256, 4)
    VortexStreams.readrows!(out, cursor, [19, 1, 16, 1])
    @assert out[1, 1, :] == [18, 0, 8, 0]
    a = VortexStreams.diskarray(cursor)
    crop = Array{UInt16}(undef, 32, 32, 3)
    DiskArrays.readblock!(a, crop, 1:32, 1:32, 16:18)
    @assert crop == a[1:32, 1:32, 16:18]
    @assert VortexStreams.summarize(cursor, 16:18).sum == UInt128(44 * 128 * 256)
end
```

Use one cursor per task. Cache misses open and plan a file. Each resident
file has its own registered window and one cached block. Gathers sort a
bounded workspace by source row and scatter to the destination. Crops still
decode the touched blocks. Ordinary indexing allocates a result. The warmed
in-place paths reuse caller storage. `open_tensor` also accepts a single
planned CPU file. Use `Vortex.scan` for general table layouts.

Ticks are signed integers with a positive integer step within each block.
Keep irregular explicit timestamps in a tensor column or use one-row blocks.
`time_ranges!(ranges, s, lo, hi)` writes one dense range per matching run
of the half-open tick window into a vector of length `length(s.runs)` and
returns the number written. Runs can overlap in time. `locate` tests each
run exactly and resolves ties by earlier time and then lower sequence.
Source sequences and file ordinals start at zero. Julia dense rows start at
one and omit gaps.

`align_samples(left, right; direction = :nearest, tolerance = 2)` returns
a Tables.jl row table. Directions also include `:previous` and `:next`.
For different identified clocks provide a versioned `ClockMap` with
ordered, disjoint `ClockSegment` intervals. The slope is a positive
rational number of target ticks per source tick. Each interval has an
integer anchor at its first tick and an uncertainty in target ticks.
Missing calibration, excessive uncertainty and unmatched samples have
distinct quality codes. No extrapolation or interpolation is performed.

`VortexStreams.summarize(s, :frames)` merges exact unsigned counts, minima,
maxima and UInt128 sums in file order. With Vortex loaded on workers sharing
the same immutable directory, pass `executor = Distributed.pmap` and
`concurrency = 2`. The coordinator accepts each job once. A retry must
return an identical result for the same path, generation, column, file and
row range. Workers trust the caller's immutable-file contract. Verify before
dispatch if a file may have been replaced. Distributed scheduling allocates.

## Publication and recovery

The recorder exclusively creates `.pending` in the empty directory.
Even numbered files in this private directory may have incomplete writes
or no footer. For a prepared full file the encoder checks all data
completions before handing the footer to the publisher. Otherwise the
encoder writes the footer itself. The publisher syncs each complete file
and renames it without replacement.
It appends run records and a seal per file. At a checkpoint it syncs both
directories before appending the last seal, then syncs the manifest.
Unsynced mode skips all syncs. Use a directory whose
parent entry is already durable.

`manifest.vxr` contains little-endian 64-byte records chained by FNV-1a.
The header includes a recording nonce, clock, epoch, frequency and sync
policy including the checkpoint interval minus one. Each run includes a file ordinal, row offset, source sequence,
length and affine timestamps. A seal includes the final byte count and
a checksum. Single-threaded `VXREC001` computes XXH64 of the whole file.
Parallel `VXREC002` computes XXH64 over the header page, the ordered
little-endian XXH64 values of all 4096-byte segment pages including padding,
and the complete footer. All seeds are zero. The seal includes the footer
offset. This version requires an updated recording reader. Both versions
write ordinary Vortex files. The stop records the final offered sequence,
including trailing losses. Checksums detect accidental damage and provide
no authenticity guarantee.

1. Stop the producer. Keep all original files, including private paths.
2. Open a snapshot and inspect `recovery_report`. The snapshot pins the
   last complete sealed prefix at open. A torn or checksum-damaged index
   ignores the remaining suffix. A missing file in an uncheckpointed group
   can indicate a lost rename. Replay stops there if no subsequent checkpoint
   or clean stop survives. Missing checkpointed files and wrong sizes raise
   errors. A missing stop leaves the trailing loss unknown.
3. Run `verify` before trusting payloads. A failure identifies the affected
   file. Unsealed segments, orphans and partial files remain outside the
   snapshot. There is no automatic salvage or in-place repair.
4. To preserve a verified, synced generation elsewhere, call
   `VortexStreams.replicate(s, destination_url; max_object_bytes = 256 * 2^20)`.
   Use a new private destination prefix with create-only object support.
   An optional do block overlaps application work with the native upload
   worker. The call joins that worker before returning. One file at a time
   is read into memory and compared with its recorded checksum. The worker
   reads back the destination in bounded chunks and publishes the manifest
   last. A retry accepts only identical objects. Use a fresh prefix for a
   later generation. Remote SDKs, snapshot metadata and upload buffers allocate.
5. Start the next acquisition in a fresh directory with a new epoch when
   the clock resets. The sidecar has no migration or retention service.
   Retain the original build and generation when testing upgrades. Older
   software can still read the individual Vortex files.

## CUDA

`Vortex.cuwriter(...; pipeline = true)` groups column downloads on a
separate transfer stream. Each column has a reusable producer event.
Groups fence before the registered host slots enter io_uring. The call
retires source reads before returning. This path still stages on the host.
It operates independently of the CPU recording manifest.

`gds = true` instead requests a strict, experimental cuFile path. It
requires `direct_io = true`, compatible hardware, local ext4 or XFS, recent
cuFile headers and all host fallback options disabled. A registered GPU
scratch buffer receives a device copy of the payload plus host-supplied
metadata and padding. cuFile writes a complete aligned segment synchronously.
The CPU handles the footer and rotation. Setup still reserves the ordinary
writer window. A failed direct request raises an error. A failed retirement
fence can intentionally retain allocations until process exit. Stop using the
affected buffers and restart the worker process after a device fault.
