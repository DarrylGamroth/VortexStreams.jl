# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors

"""Bounded acquisition and live and archived Vortex datasets."""
module VortexStreams

import Dates
import Tables
import Vortex
import Vortex: read, write
using Vortex: BatchColumn, BoolView, ErrorRef, Expression, Handle, Lease, NativeArray,
              PRIMITIVES, Tensor, TensorCursor, TensorSource, TensorStream, Timestamp,
              View, VortexError, WriteColumn, bind!, borrowed_tensor_type, check_column,
              check_input, check_live, check_scan, checked, child_arrays, close_tensor_stream,
              empty_tensors, field_type, foreach_column, julia_type,
              libvortex, map_fields, native_type, next_tensor_rows!, open_tensor_stream, scan,
              table_array, tensor_batch, tensor_column, tensors, with_expressions,
              with_session, writer_plan

function __init__()
    Vortex.require_stream()
end

include("compression.jl")
include("recording.jl")
include("tensor_file.jl")
include("analysis.jl")
include("dataset.jl")
include("time_index.jl")
include("replay.jl")
include("live.jl")
include("window_batches.jl")
include("observations.jl")

end
