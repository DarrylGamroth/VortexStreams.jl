<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright the Vortex contributors
-->

# Independent timestamped tables in Vortex

This Linux proof of concept tests a storage question. Can a query find the
frames around an event while reading only the timestamps and selected
columns? Each feed has its own rows, schema, block size, rotation and
writer. The application supplies timestamps in a common clock domain.
There is no requirement to pad a sparse event table to the camera rate.
Use a pinned observation for multi-feed queries. Compare the feed clocks
and choose a common visible boundary before selecting rows.

## Choose a live reader

| Need | Writer | Reader and limits |
| --- | --- | --- |
| Recent data in one process | `MemoryFeed(...; blocks)` | Use the history passed to `record`. Old blocks expire on wrap. |
| Recent data in another process | `MemoryFeed(...; blocks, shared = true)` | Transfer the read-only descriptor from `memfd`. Attach with `history` and the same schema and geometry. |
| Persistent recording before the first seal | File feed with `live_blocks = 1, history_blocks = 0` | `history` reads the current published file checkpoint. |
| Persistence plus bounded history across rotation | Same file feed with positive `history_blocks` | `history` reads the encoded ring. The worker also writes files. |
| Reopen a past decision and verify its data | File feed with timestamp bounds | [Bounded observations](#bounded-row-observations) need the first timed seal. |

For the first four cases, [prepare a projection](README.md#volatile-streams-and-early-checkpoints)
and refresh its accepted-row bounds. Read within `batch_rows` and finish
using the borrowed columns before returning. A range can expire between
selection and read. Retry from a new selection only if a newer interval is
acceptable. For a fixed historical interval retain the files, use the sealed
index and record gaps explicitly. A volatile feed cannot be flushed into
a file recording after the fact. The history reader sees published blocks,
excluding in-progress previews.

## Clock and layout compatibility

Use `VortexStreams.clock_id(dataset)` or `VortexStreams.clock_id(feed)` during
setup to compare clock domains across processes. This reads the Rust dataset
marker. Equal IDs declare a shared clock. Calibration accuracy is an
application responsibility. The Rust equivalents are `Dataset::clock` and
`Table::clock`.

For indexed crops, enable `time_bounds = true` before recording. A batch
reader opened after the last seal prepares an extra projection if the final
file is shorter. Reopen an existing batch reader after refresh to pick up a
new short file. Use a timeline for older feeds without bounds or for
recordings that adapt the layout between files.

The reusable time-window reader checks the layout of the first sealed file.
This single-column reader can reject a short last file. For sealed
data use [planned tuple batches](#stream-planned-windows-in-batches)
to include a shorter last file, even for a one-field tuple.
Discard partial output on failure. For a mixed-layout interval, plan a
timeline window and project the selected column. Budget for setup allocations.

## Write and query

Choose fixed encodings per column. Fields omitted from both `compression`
and `bit_width` stay raw. Use a width only when every unsigned value fits.
The packed template reserves 128 bytes per bit per 1024 values, rounded
up to a whole group per block. For eight UInt32 quality flags a one-bit
payload occupies 128 bytes versus 32 raw, before metadata and alignment.
Prefer raw scalar metadata at that batch size. A tensor contributes all
its elements to the group, making even one frame a different tradeoff.
Check `Vortex.capabilities().compression` before using numeric plans. The
same settings work in `recording_capacity` and `record`. For example, a
feed with right-aligned UInt16 pixels and a UInt32 identifier could use

```julia
import VortexStreams as VS

layout = (; rows_per_file = 128, block_rows = 8, coalesce = true,
          compression = (; image = VS.lowbits(12), id = VS.delta(10)))
budget = VS.recording_capacity(camera; layout..., rate_hz = 500, seconds = 60)
VS.record(camera; layout..., time_bounds = true, live_blocks = 1) do writer
    # Fill blocks with VS.acquire! or write complete batches here.
end
```

| Plan | Meaning |
| --- | --- |
| `VS.packed(12)` | Reject unsigned values outside 12 bits |
| `VS.lowbits(12)` | Discard all higher bits of an unsigned value |
| `VS.zigzag(12)` | Map signed integers to unsigned codes and pack |
| `VS.delta(10)` | Pack FastLanes differences, using ZigZag for signed input |
| `VS.frameofreference(base, 10)` | Subtract a constant base and pack residuals |
| `VS.alp(16; exponent = 2, patches = 8)` | Pack decimal-scaled integers and retain up to eight exceptions per block |
| `VS.alprd(sample; patches = 8)` | Train on a nonempty matching float array and preserve IEEE bits |

Widths bound the encoded words after the transform. Test representative
data, including outliers. Exceeding a budget stops the background encoder
and the error propagates to the caller. Keep the timestamp raw. Use only
one of `compression` and `bit_width` per field. Shared pages reduce padding
for small adjacent fields. The Rust writer retains the compiled plan. A
shared follower learns the encoding at attachment and needs no sample.


Use a new directory on a local filesystem with io_uring and enough locked
memory for registered buffers. The two writers can run concurrently on
independent Julia threads.

```julia
import Vortex, VortexStreams
import Tables

root = mktempdir(pwd())
ds = VortexStreams.create(root)
camera = VortexStreams.create_table(ds, :camera; id = UInt32, image = (UInt16, 32, 32))
events = VortexStreams.create_table(ds, :events; code = UInt8)
opts = (; block_rows = 2, rows_per_file = 4, io_depth = 2)

VortexStreams.record(camera; opts..., bit_width = (; image = 7), time_bounds = true) do writer
    for start in (1, 3, 5)
        VortexStreams.acquire!(writer) do block
            for i in 1:2
                id = start + i - 1
                block.timestamp[i] = 100 * id
                block.id[i] = id
                fill!(view(block.image, :, :, i), id)
            end
        end
    end
end
VortexStreams.record(events; opts...) do writer
    Vortex.write(writer, (timestamp = Int64[150, 430], code = UInt8[5, 8]))
end

feeds = VortexStreams.tables(VortexStreams.open_dataset(root))
@assert Tables.schema(feeds.camera).names == (:timestamp, :id, :image)
VortexStreams.timeline(feeds.camera) do frames
    VortexStreams.timeline(feeds.events) do markers
        t = Vortex.read(VortexStreams.window(markers), :timestamp)[2]
        w = VortexStreams.window(frames, t; before = 150, after = 100)
        @assert Vortex.read(w, :id) == UInt32[3, 4, 5]
        @assert VortexStreams.asofjoin(w, markers; direction = :previous) == [1, 1, 2]
        VortexStreams.project(w, :image) do reader
            dest = Array{UInt16}(undef, size(reader))
            read!(reader, dest)
            @assert dest[1, 1, :] == [3, 4, 5]
        end
    end
end
```

The first column is a native, non-nullable Vortex timestamp at nanosecond
resolution without a time zone. The writer and planned projections use its
physical `Int64` values. All other columns are non-nullable numeric scalars
or fixed-shape tensors. The last Julia dimension indexes samples.
Unsigned fields can opt into a narrower packed width. Omit the width to
keep the original bits. The existing writer enforces the width.

- Time must be nondecreasing across blocks. Duplicate timestamps are legal.
  Both forms of `window` include the lower bound and exclude the upper bound.
  Event offsets and join tolerances accept integer nanoseconds or fixed
  `Dates.Period` values.
- `asofjoin!(rows, w, markers)` writes one-based row numbers in the right
  timeline. Zero means no match. Previous takes the last equal timestamp,
  next takes the first, and nearest prefers the earlier time on a tie.
  A tolerance limits distance. The default is unbounded.
- The default dataset clock ID is random. Only reuse a nonzero `clock_id`
  across datasets when the sources already share an epoch and rate. Joins
  reject different IDs. They do not estimate clock skew or fill gaps.
- While writers run, `VortexStreams.refresh!(frames)` extends the timeline through
  the latest sealed file. Previously selected windows keep their original
  rows. `VortexStreams.finished(frames)` reports a clean stop. There is no atomic
  snapshot across tables. A partial last block becomes visible at clean stop.
- `VortexStreams.foreachbatch(f, w; select = :id, filter = Vortex.col(:id) > UInt32(3))`
  opens one native scan over the selected accepted rows. An optional
  `limit` caps the total after filtering across all files. Use
  `Vortex.cuscan(f, w; select = :image)` with the CUDA extension to consume
  borrowed device tensors one file at a time. Iterate each plan and submit
  kernels via `Vortex.launch!`. `VortexStreams.curead!(dest, w, :image)` instead
  copies selected device slices into a preallocated dense CuArray. The GPU
  path requires direct I/O here. Host staging can still occur.

## Following sealed files

A recorder writes encoded blocks to a private file. Live checkpoints
advertise completed blocks to readers that understand the plan. At rotation
the publisher finishes the Vortex footer and renames the staged file into
the dataset. It then appends the block ranges and seal to the manifest.
The existing data blocks stay in place. A normal stop also publishes a
short final file. Use the manifest for discovery, since a directory scan
can see a filename before its seal.

A live refresh replaces published checkpoints with the same accepted
rows in the file index. While publication lags, the reader can bridge two
consecutive files. If the intervening file is missing it keeps the last
contiguous prefix until publication catches up. Refresh cannot extend
an existing snapshot. For example, a 64-row cut remains a 64-row cut
when those rows move into the sealed index. With syncing enabled,
`checkpoint_files` can group durability checkpoints across several seals.
Changing compression after publication requires a separate rewrite.

`time_bounds = true` records each block's first and last timestamp in
the stream manifest. It defaults to false for compatibility. Once the
writer has created the manifest, a second process can open a time index.
Use `VortexStreams.refresh!` to advance to a new sealed prefix. Before the first
seal, `isempty(index)` is true and `VortexStreams.latest(index)` is `nothing`.

For example, after the camera's first seal above, read two changing
half-open windows in nanoseconds into the same array:

```julia
VortexStreams.timeindex(feeds.camera; capacity = 4096) do index
    VortexStreams.project(index, :image; max_rows = 4) do reader
        dest = Array{eltype(reader)}(undef, size(reader))
        for start in (100, 200)
            VortexStreams.refresh!(index)
            n = read!(reader, dest, start, start + 300)
            @assert n == 3
            @assert dest[1, 1, n] == start ÷ 100 + 2
        end
    end
end
```

`capacity` is the total number of indexed blocks. Reopen with a larger
budget if it fills. `length(index)` counts rows. Only the first `n` samples
in the last dimension are valid after a read. Discard output on error.
The warmed reader reuses registered buffers across identical file layouts.
Use the timeline above for mixed layouts or a shorter last file, such as
the one containing rows 5 and 6 in this example.

### Filter before decoding images

Use `filter` with numeric column comparisons joined by `&`. For example, select
camera IDs 3 and 4 in the first file and summarize their 32×32 images.

```julia
VortexStreams.timeindex(feeds.camera; capacity = 4096) do index
    predicate = Vortex.col(:id) >= UInt32(3)
    VortexStreams.project(index, :image; filter = predicate) do reader
        VortexStreams.refresh!(index)
        stats = VortexStreams.summarize(reader, 100, 500)
        @assert stats == (; count = 2048, min = UInt16(3), max = UInt16(4),
                           sum = UInt128(7168))
    end
end
```

Keep the plan open for repeated queries. A reduction consumes all selected
elements without materializing a Julia array. An empty selection returns
`nothing`. Integer sums widen to `Int128` or `UInt128`. Floating sums
accumulate in `Float64` in physical order. Extrema and comparisons follow
Vortex total ordering. Use `max_rows` when also calling `read!`. It limits
the number of **matching** rows in the destination. Summaries can span
larger windows. For disjunctions or computed predicates use a general scan.

### Reduce selected coordinates

Both 0.1.3+0 providers include [window reductions](benchmark/REDUCTIONS.md). Check
`VS.has_window_reductions()` before requesting fast summation, caching
sealed summaries or mapping a window. Older providers retain their ordered
summaries and live cache. Select a raw Float32 field for this example.

```julia
import Vortex
import VortexStreams as VS

function analyze(reader, lo, hi)
    selected = VS.window(reader, lo, hi)
    stats = VS.summarize(selected)
    energy = mapreduce(abs2 ∘ Float64, +, selected; init = 0.0)
    above = mapreduce(x -> x > 0.1f0, +, selected; init = 0)
    return (; stats, energy, above)
end

VS.timeindex(commands; capacity = 4096) do index
    filter = Vortex.col(:quality) == UInt32(0)
    VS.project(index, :payload; filter, sum_order = :fast, summary_blocks = 128) do r
        first = analyze(r, lo, hi)
        VS.refresh!(r)
        second = analyze(r, lo, hi)
        return first, second, VS.block_counts(r).summaries
    end
end
```

Use `live = true` for contiguous published blocks after the first seal.
A window describes time bounds on the reader's current prefix. Reusing it
after refresh can include new matching data. Keep it on the opening task
inside the projection callback.

* The default `sum_order = :ordered` adds sequentially in Float64.
  `:fast` permits independent lanes on Float32. Use the default with
  caching off for reproducible physical-order sums.
* A positive `summary_blocks` reserves a fixed number of summaries.
  Each entry matches one physical block and the exact selected row range.
  Hits skip projected payload reads. Boundaries can still need timestamp
  reads. Caching groups additions by block, which can change rounding.
  Neither this cache nor fast summation applies to `mapreduce`.
* Rust handles the predicate, I/O and decoding. Whole selected 12-bit
  FastLanes tiles of UInt16 are summarized during unpacking. The native
  Float32 energy path widens before squaring. Custom Julia functions
  receive individual values in physical order through a loop over each
  borrowed span. Tensor row boundaries are implicit. An empty mapped
  selection returns `init`.
* Use isbits functions and a fixed isbits accumulator. Keep the operation
  allocation-free and warm it before timing. A callback must not reenter
  its index. Exceptions return to the caller after Rust releases the span.
  For general Julia array operations use [streaming batches](#stream-planned-windows-in-batches)
  instead.

### Repeat an observation across rotation

Choose the last 16 **accepted** rows, then apply the filter. A missing
position in the acquisition sequence is still missing. Matching 15 rows
does not cause the reader to search further back. Supply a reusable
`Vector{Float64}` for `tensor_sum` or `tensor_mean`.

```julia
import Vortex
import VortexStreams as VS

function recent_means!(out, camera; live = false)
    @assert length(out) == 16
    filter = (Vortex.col(:quality) == UInt32(0)) & (Vortex.col(:sequence) >= UInt64(1))
    field = Vortex.tensor_mean(Vortex.col(:payload))
    VS.timeindex(camera; capacity = 4096) do index
        VS.project(index, field; live, filter, max_rows = length(out)) do reader
            VS.refresh!(reader)
            cut = VS.snapshot(reader)
            length(cut) >= 16 || return nothing
            n = read!(cut, out; last = 16)
            # Only out[1:n] belongs to this answer.
            VS.refresh!(reader)
            @assert n == read!(cut, out, (length(cut) - 15):length(cut))
            return n
        end
    end
end
```

Keep both callbacks open around the query loop. A snapshot just records
the reader and exclusive row count. It does no I/O and expires with the
reader. Repeated timestamps cannot move the boundary. On a shared feed,
`live = true` requires the first full seal and a compatible writer. Reads
can use later immutable seals for the same ordinals. Retain the files and
check recording identity independently. This is a single-feed observation,
not a lease, provenance record or guarantee of durability. A final short
seal can require replanning. Discard output on error.

The direct plan supports one tensor expression and conjunctions of typed
comparisons. Use `Vortex.scan` for other expressions on sealed data, or use
the tuple plan below for several columns, crops and decimation.

### Match several fields across observations

Check `Vortex.capabilities().observations` for this API. Open a tuple
projection for each feed with the same key names. For example, use
`VS.project(index, (:acquisition, :revision); batch_rows = 64, live = true)`
with a do block. Live tuple projections also accept logical tensor crops
and flat slices. The Rust reader selects tiles for matching rows across
sealed files and live checkpoints. It also loads any exception buffers
needed to reconstruct the selected values.

```julia
function match_recent!(dest, keys, reference, probe)
    left = VS.snapshot(VS.refresh!(reference))
    right = VS.snapshot(VS.refresh!(probe))
    VS.index!(keys, VS.batches(left; last = min(1024, length(left))))
    return VS.lookup!(dest, keys, VS.batches(right; last = min(1024, length(right))))
end

VS.keyindex((:acquisition, :revision); capacity = 1024) do keys
    dest = Vector{Int}(undef, 1024)
    # Repeat inside the two projection callbacks, reusing keys and dest.
    n = match_recent!(dest, keys, camera_plan, slopes_plan)
    # dest[1:n] holds one-based reference positions in probe order.
end
```

Keys are tuples of non-null integers compared by value. A zero means no
match in this reference window. Duplicate reference keys are errors.
Positions count filtered results. Capacity bounds the reference row count
and each probe batch. Discard the output on error. Each snapshot advances
one feed independently. The application decides whether a missing match
should be retried, skipped or reported.

For sealed replay, omit `live = true` and open each plan after the final
seal. Index the reference with `VS.index!(keys, VS.batches(reference_cut))`
and probe with `VS.lookup!(dest, keys, VS.batches(probe_cut))`. If the
call returns `n`, use only `dest[1:n]`. The reference and
probe can have different lengths, including a partial final block.
For example, omitting acquisition 7 from a 63-row reference spanning
acquisitions 1 through 64 gives positions `[6, 0, 7]` for probes 6–8.
Keep original source ordinals for loss reconciliation. The standalone
`benchmarks/terminal_keys.jl` exercises this case with raw and packed keys.

### Stream planned windows in batches

Use a tuple of columns with `project` to prepare one Rust reader. The
following example reuses a two-row slot for the first four camera frames.
The three selected rows arrive in two batches.

```julia
VortexStreams.timeindex(feeds.camera; capacity = 4096) do index
    fields = (:timestamp, :id, :image => (1:8, 9:16))
    predicate = Vortex.col(:id) >= UInt32(2)
    VortexStreams.project(index, fields; batch_rows = 2, filter = predicate) do plan
        total = UInt64(0)
        for batch in VortexStreams.batches(plan, 100, 500)
            images = Vortex.tensorview(batch.image)
            @assert size(images) == (8, 8, length(batch.id))
            total += sum(images)
        end
        @assert total == 64 * (2 + 3 + 4)
    end
end
```

The first iteration pins a half-open window of sealed records. Refresh the
index before starting another window to include new seals. A window can
exceed the slot capacity, and breaking the loop stops further reads.
A sealed tuple plan supports uniform intermediate files and a shorter
final file visible at setup. The native reader prepares that file once,
including timestamp and predicate readers. Both time and accepted-row
windows stay on the planned path. If refresh reveals a new short file,
finish any older cuts and reopen the projection to include the new file.
Use a general scan for mixed intermediate layouts. If an older provider rejects a short
terminal file, update the registered packages and check for a library override.

Select a whole tensor by name, a logical crop using a tuple of one-based
ranges or a flat physical slice such as `:image => 17:8208`. Use one crop
convention per plan. A flat slice can cross image rows. For a projected
UInt64 counter, `batches(plan, start, stop; decimate = (:sequence, 4, 1))`
retains counters 1, 5, 9 and so on, even across gaps or file boundaries.
Rust runs the filter and decimation before reading the selected pixels.

Each batch is a Tables.jl column table. `Tables.schema(plan)` describes
the projected types. Timestamps are Int64 nanoseconds. Borrowed data
expires on advance, restart or callback exit. Copy individual columns
or `copy(Vortex.tensorview(batch.image))` to keep values. Collecting the
iterator directly retains expired views. Use one task and one active
iteration per plan. Plan setup and explicit copies allocate.

For numerical work, pass `images` directly to Julia reductions. For
example, `sum(Float64, images)` accumulates in Float64 and
`sum(x -> abs2(Float64(x)), images)` widens each pixel before squaring
it. Neither needs a converted copy. For elementwise work, use a fused
broadcast into an existing destination of the current batch shape.

### Bounded row observations

Check `VS.has_bounded_observations()` before using this API with a native
provider. After the first seal, open a reader with a row budget, an index
budget in blocks and a tuple of whole fields beginning with `:timestamp`.
Use `live = true` to include available shared checkpoints and previews.
Choose independent budgets per feed and reader. The index loads whole sealed
files for a selection. Reserve at least two complete files, even for a single row.
The first seal needs timestamp bounds. Open a sealed reader after a new
short terminal seal.

```julia
import VortexStreams as VS

camera = VS.open_dataset(ARGS[1])[:camera]
fields = (:timestamp, :id)
reference = VS.observations(camera, fields; rows = 64, blocks = 128, live = true) do reader
    VS.observe(reader; last = 64) do batch, cut
        @show VS.observation_rows(cut), VS.observation_bounds(cut), batch.id[end]
        cut
    end
end

# Once the selected rows have sealed, open a separately budgeted reader.
VS.observations(camera, fields; rows = 64, blocks = 128) do reader
    VS.reopen(reader, reference) do batch, cut
        @show VS.observation_rows(cut), batch.id[end]
    end
end
```

Use `VS.observe(reader, first_ns, end_ns; predecessor = true)` for a
half-open timestamp window and up to one preceding row. The predecessor
counts toward the row budget. Equal timestamps can cross seals.

Use `VS.observe(reader, 17:22) do batch, cut ... end` for an explicit
one-based inclusive range of physical accepted rows. To include a
predecessor, request its row in that range and include it in the budget.
Row ordinals stay fixed across rotations. Boundaries from
`VS.observation_bounds` are the last visible, checkpointed, sealed and known
durable row ordinals. A zero boundary indicates no rows known at that tier.
Visibility and durability are distinct.

The callback owns the borrow until it exits. It may keep the reference or
copy column values. The same reader can advance after the callback.
`VS.reconcile` verifies an earlier reference using current support at any
available tier. `VS.reopen` verifies against sealed files. Both require the
same projection and return a fresh reference and a borrowed batch to the
callback. Changed contents or identity, missing evidence, unavailable rows
and exhausted budgets produce a `VortexError` with the native cause.
`VS.observation_stats` reports reserved index and output bytes and cumulative
manifest and payload bytes read. Decode workspace and live mappings are
outside these counters. Use the other plans for filters and crops.

The reference binds the canonical feed path, recording header, schema,
ordered fields, absolute accepted rows and their projected bytes. Include
every field needed for replay. Calling `reopen` on a single row still
verifies the entire contributing file. References do not retain files,
establish durability or authenticate a hostile archive. The reference layout
is experimental and a moved dataset needs new references. See the
[callback benchmark](benchmark/observations.jl).

### Native scans over sealed files

Pass either a timeline window or a bounded time-index window to `Vortex.scan`
or `Vortex.read`. A time-index window sees the prefix at scan open. A
timeline window keeps its original accepted rows. Both use the index's
session and a Rust-owned source for the duration of the scan.

```julia
VortexStreams.timeindex(feeds.camera; capacity = 4096) do index
    w = VortexStreams.window(index, 300, 600)
    ids = Vortex.read(w; select = :id, filter = Vortex.col(:id) > UInt32(3), limit = 2)
    Vortex.scan(w; select = :id, reuse = true) do batches
        sum(batch -> sum(batch.id), batches; init = UInt64(0))
    end
end
```

Use the window for global selection. An additional `rows` keyword applies
within each file. `reuse` borrows output buffers and general Vortex scans
still allocate. Check `Vortex.capabilities().recording_source` when using a
previously built provider. For allocation-free operation use a prepared
`project` or `batches` reader. With DiskArrays.jl loaded, call
`VortexStreams.diskarray(reader)` inside the `batches` callback. The view
covers the planned crop and the sealed row count at construction. Its last
axis spans files. Reuse it for indexing and `DiskArrays.readblock!`.
The view owns one batch of scratch space and expires with the reader.

### Interactive SQL

The packaged CPU provider has no DuckDB adapter. These SQL examples
require a compatible provider with `Vortex.capabilities().duckdb === true`.

```julia
VortexStreams.timeindex(feeds.camera; capacity = 4096) do index
    sql = "SELECT count(*) AS n, sum(id)::BIGINT AS total FROM feed"
    VortexStreams.query(index, 300, 600, sql) do batch
        @assert Tables.rowtable(batch) == [(n = 3, total = 12)]
    end
end
```

Use trusted SQL. The `feed` relation uses the index's current sealed
prefix. Wait for one sealed file to supply the schema. Call
`VortexStreams.refresh!(index)` before a query that needs later seals.
Prefix a query with `EXPLAIN` to see which projections and filters reach
the Vortex scan. Simple queries use the prepared reader automatically.
Other sealed queries use DuckDB's `read_vortex` file adapter.
Tensors are flat arrays in physical order in DuckDB. The call
runs synchronously and yields Tables.jl column tables. SQL and conversion
allocate. Run analytics in a separate process for isolation from acquisition.
For a shared recording, use `query` on a prepared window after the first
seal. Check `Vortex.capabilities().window_sql` for provider support.
This example selects a crop from up to 128 accepted camera rows. Its
one-based range is relative to the entire observation.

```julia
VortexStreams.timeindex(feeds.camera; capacity = 4096) do index
    fields = (:id, :image => (1:8, 1:8))
    VortexStreams.project(index, fields; live = true, batch_rows = 32) do plan
        cut = VortexStreams.snapshot(VortexStreams.refresh!(plan))
        window = VortexStreams.batches(cut; last = min(128, length(cut)))
        sql = "SELECT id, list_sum(image)::BIGINT AS flux FROM feed ORDER BY id"
        VortexStreams.query(window, sql) do batch
            display(Tables.rowtable(batch))
        end
    end
end
```

The query restarts the window and invalidates earlier borrowed batches on
the plan. It sees only projected fields. A tensor appears flattened in
the crop's physical order. One statement covers all batches. For direct
analysis, iterate the same `window` and consume each lease before advancing.
Only an explicit refresh and a new snapshot can extend this observation.
Live visibility does not guarantee durability.

## Read a feed during acquisition

For a fixed-encoding feed on a local Linux filesystem, add `live_blocks = 1`
to the camera's `VortexStreams.record` call above to publish each completed block.
Zero (the default) disables sharing. A Rust producer can use
`Table::record_shared` with the same interval. File rotation and durable
checkpoints keep their own schedules.

In a second process, open the same dataset **while the writer is active**.
Use matching builds under the same user on Linux. Attachment needs access to
the writer's `/proc/<pid>/fd` directory to open its sealed status memfd.
The reader opens the Vortex data files read-only. This example returns the
latest frame ID and a pixel from that frame.

```julia
import Vortex, VortexStreams
function latest_sample(reader)
    VortexStreams.poll!(reader) || return nothing
    state = VortexStreams.checkpoint(reader)
    id = VortexStreams.readblock(reader, Val(:id))[end]
    pixel = VortexStreams.readblock(reader, Val(:image))[end][2, 3]
    return (; file = state.file, row = state.rows, id, pixel)
end

camera = VortexStreams.open_dataset(ARGS[1])[:camera]
VortexStreams.follow(camera; select = (:id, :image)) do reader
    while true
        sample = latest_sample(reader)
        isnothing(sample) || println(sample)
        VortexStreams.checkpoint(reader).connected || break
        sleep(0.001)
    end
end
```

`poll!` pins the latest prefix and, after rotation, its complete predecessor.
Both remain readable until the next poll. File numbers start at one, with
zero before the first checkpoint. Rows count from the start of that file.
`readblock(reader, Val(:image), i)` reads any one-based complete block up to
`state.rows ÷ state.block_rows` and defaults to the last one. Timestamp
blocks contain signed nanoseconds. Use the opening task and consume each
borrowed column or tensor before another read, poll or close. Copy values
that need a longer lifetime. Polling and specialized block reads reuse
storage after warm-up. Printing, sleeping and copying are outside that path.

To read across the rotation boundary, use the file number from the same
poll. Each read invalidates the previous borrow, so extract the value first.

```julia
function boundary_ids(reader)
    VortexStreams.poll!(reader)
    prior = VortexStreams.previous_checkpoint(reader)
    isnothing(prior) && return nothing
    left = VortexStreams.readblock(reader, Val(:id); file = prior.file)[end]
    right = VortexStreams.readblock(reader, Val(:id), 1)[1]
    return (left, right)
end
```

For timestamp queries, set `time_bounds = true` on the shared writer and
attach after the first full file seals. A live projection owns a separate
manifest cursor with the same block capacity. It includes only contiguous,
complete blocks, even when the predecessor is still awaiting publication.
The original `index` continues to describe sealed files. Use a capacity
large enough for the recording, including the initial file.

```julia
VortexStreams.timeindex(camera; capacity = 4096) do index
    VortexStreams.project(index, :id; live = true) do reader
        VortexStreams.refresh!(reader)
        t = VortexStreams.latest(reader)
        VortexStreams.summarize(reader, t - 199, t + 1)  # Last 200 ns, including t.
    end
end
```

Call `refresh!(reader)` before each new query. Set `max_rows`
when planning to reuse a destination with `read!` for individual values.
With `history_blocks = 0`, the writer uses the original `VXLIVE03`
status region. A positive value selects `VXLIVE04` and adds a bounded
shared cache of encoded blocks. Match the writer and reader builds.
Cache eviction and contention fall back to ordinary file reads. The
writer's separate uncompressed input cache remains process-local.

Slow readers can miss updates. Use the sealed timeline to fill gaps and
read a final short block. A disconnected writer may have stopped or crashed.
Check `VortexStreams.finished` on a refreshed timeline for a clean stop. Live data
is volatile and can be lost before durable publication.

## What the experiment measures

The [Rust implementation](https://github.com/DarrylGamroth/vortex-stream/blob/8d0a2b3fa167cbf041c840b8fc6c53eba7d6cd14/src/dataset/mod.rs)
uses the `tensor-writer` and `tensor-reader` features. `Dataset::create_table`
takes a native struct dtype. `Table::record` uses the same `StreamOptions`,
per-field width slice (zero for timestamps) and `RecordingOptions` as the
existing writer. Use `Recorder::acquire`, fill the typed columns, call
`Reservation::submit_timed` and finish explicitly. `Table::timeline` opens
the timestamp index. Rust windows and joins use zero-based rows with
`usize::MAX` for a miss. `Timeline::project` builds a reusable column reader.

Each table contains a native dtype in `schema.vxd` and ordinary numbered
Vortex files under `data/`. The experimental local catalog and manifest
are optional for reading an individual file. The manifest tracks source
ordinals and file boundaries. The exact times live in the timestamp column.
Use a fresh table per run. The catalog is local experimental metadata with
no compatibility or recovery guarantee.

Rust and Julia writers can [opt into timestamp bounds](#following-sealed-files)
for block pruning. Use a matching build of the shared library to read these
manifests. Julia's timeline still scans only timestamps in all sealed files. The index uses
eight bytes per timestamp plus block and manifest metadata. Refresh
replays the manifest and reads timestamps only from added files. A binary
search identifies the relevant files and blocks before payload decoding.
CPU projection retains a registered read plan per intersecting file and
copies selected slices into the destination. Bound window sizes to the
locked-memory budget. For tensors with non-native axes such as row-major
Rust images, the CPU projection also reserves one window-sized staging
array and reorders into the Julia destination on each read. Native axes
need no staging array. The writer and CUDA window restrictions are unchanged.

The warmed writer, idle refresh, window selection, in-place join and
repeated planned reads reuse storage. Schema discovery, index growth, new
plans, general scans, allocating convenience functions, error paths and
shutdown can allocate. Keep each scoped handle on its opening task.

### Rust camera interoperability check

The [standalone example](https://github.com/DarrylGamroth/vortex-stream/blob/8d0a2b3fa167cbf041c840b8fc6c53eba7d6cd14/benchmarks/examples/interop.rs)
writes packed images with signed nanosecond timestamps spanning two files.
Julia verifies the tensors, checks a cross-file query when DuckDB is available
and writes a derived table. The standalone reader then checks Julia's results.
With the Julia packages installed in the active project and the pinned
Rust repository checked out at `../vortex-stream`, run from this repository

```sh
cargo build --manifest-path ../vortex-stream/Cargo.toml --locked --release \
    -p vortex-stream-bench --example interop
fixture=$(mktemp -d /dev/shm/camera.XXXXXXXX)
interop=../vortex-stream/target/release/examples/interop
"$interop" write "$fixture"
julia --startup-file=no test/interop.jl "$fixture"
"$interop" verify "$fixture"
```

## Archive replay

Create a dataset on each mounted root with the same nonzero clock ID only
when their nanoseconds are aligned. Register each feed on its chosen root.
Each `record` call owns an independent stream. The catalog rejects duplicate
feed names and clock mismatches. Keep replicas outside the primary catalog.

```julia
catalog = VortexStreams.catalog(images, commands)
camera = catalog.feeds.scc
VortexStreams.timeindex(catalog; capacity = 65_536) do indices
    VortexStreams.candidate_files(indices, 0, 100_000_000)
end
```

Set `live_blocks = 1, time_bounds = true, history_blocks = 32` at recording
setup to enable bounded shared history. After one complete file seals,
an independent process can open the same feed and request a summary cache.

```julia
VortexStreams.timeindex(camera; capacity = 65_536) do index
    VortexStreams.project(index, :image; live = true, summary_blocks = 3002) do reader
        VortexStreams.refresh!(reader)
        stop = VortexStreams.latest(reader) + 1
        stats = VortexStreams.summarize(reader, stop - 100_000_000, stop)
        return stats, VortexStreams.block_counts(reader)
    end
end
```

Budget the index in blocks for the whole session, including previously
archived files. The summary cache only needs to cover the desired trailing
window. A 100 Hz feed with two-row blocks produces 3,000 blocks per minute.
The counters separate reused summaries, memory selections and file selections.
They exclude timestamp I/O.

Use a separate process or worker for archival. `poll!` returns the available
source and destination bytes and whether STOP has been replicated.
Polling, copying and syncing can block. Keep them off the acquisition thread.
The optional sleeping loop is application scheduling outside the measured
allocation-free native poll.

```julia
cold = VortexStreams.create(archive_path; clock_id = catalog.clock_id)
VortexStreams.archive(camera, cold; capacity = 65_536, reserve_bytes = 10^10) do cursor
    while !VortexStreams.poll!(cursor).finished
        sleep(0.1)
    end
end
```

The default keeps every original. Explicit `keep = 2` permits automatic
replacement of older verified hot files with links. This makes the archive
a required storage tier. Only use dedicated trusted local roots that stay
in place.

Use one-based accepted rows for repeated queries. Warm up each plan,
allocate buffers once, then reuse the row vector for subsequent permutations.

```julia
VortexStreams.timeindex(cold[:scc]; capacity = 65_536) do index
    ids = [9, 3, 9, 1]
    VortexStreams.batches(index, :image; capacity = 4, region = (101:120, 101:120)) do reader
        output = Array{eltype(reader)}(undef, size(reader))
        VortexStreams.readrows!(output, reader, ids)
    end
    ref = VortexStreams.provenance(index, 3:4; calibration = 7, transform = 1)
    @assert VortexStreams.resolve_source(camera, ref) == 3:4
end
```

With CUDA.jl loaded, `VortexStreams.gpu_batches` accepts the same arguments. Supply
a full batch in a preallocated CuArray on the active device. The extension
uses a reusable pinned host buffer and waits for the upload before returning.
This path works with the CPU FFI library. It does not require GPUDirect.
CPU destinations may contain fewer rows than the plan capacity.

`VortexStreams.Exposure(start, stop, sequence, generation, phase)` uses signed
nanoseconds with an exclusive stop. `VortexStreams.pair_status(a, b)` distinguishes
valid 0→1 pairs, invalid time order, gaps, generation changes, mixed phases
and wrong phase order. `VortexStreams.exposure_mean!(dest, a, starts, stops, values)`
averages held Float32 command columns into Float64 values with weights equal
to their overlap with the exposure. Reject a false return and discard the
output. Supply explicit ends and split generations before integrating.

A source reference is a named tuple of seven UInt64 values. Store them as
ordinary columns alongside each derived product. Prefix names for multiple
dependencies. Stored row bounds are zero-based and half-open. Keep the
source feed identity, transform version, crop bounds and calibration registry
with the application. A source generation pins one manifest prefix. Use
separate references for shuffled samples rather than a range enclosing gaps.
