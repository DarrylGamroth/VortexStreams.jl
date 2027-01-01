# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors

module VortexStreamsCUDAExt

import CUDA
import CUDA.CUDACore as Driver
import Vortex
import VortexStreams
using CUDA: CuArray, CuPtr
using Vortex: Tensor, VortexError

cuda_extension() = Base.get_extension(Vortex, :VortexCUDAExt)

# A scoped planned stream per intersecting file. Clip the borrowed device
# pointer to the selected rows before exposing it to a consumer kernel.
struct DeviceWindow{S,W,F}
    read_block::F
    stream::S
    window::W
    blocks::UnitRange{Int}
end

Base.IteratorSize(::Type{<:DeviceWindow}) = Base.SizeUnknown()
Base.IteratorEltype(::Type{<:DeviceWindow}) = Base.EltypeUnknown()

@inline function Base.iterate(plan::DeviceWindow, i = first(plan.blocks))
    i in plan.blocks || return nothing
    block = VortexStreams.block_info(plan.window.index, i)
    return plan.read_block(plan.stream, block, plan.window.rows), i + 1
end


function Vortex.cuscan(f, w::VortexStreams.FeedWindow; select::Symbol, io_depth::Int = 1)
    index = w.index
    VortexStreams.check_index(index)
    i = first(w.blocks)
    while i <= last(w.blocks)
        file = VortexStreams.block_info(index, i).file
        j = i + 1
        while j <= last(w.blocks) && VortexStreams.block_info(index, j).file == file
            j += 1
        end
        path = VortexStreams.feed_path(index.feed, file)
        Vortex.cuscan(path; select, planned = true, reuse = true, direct_io = true,
                      io_depth) do stream
            expected = fieldtype(feed_type(index.feed), select)
            cuda_extension().eltype_for_stream(stream) === expected || throw(VortexError("CUDA schema mismatch"))
            f(DeviceWindow(cuda_extension().window_batch!, stream, w, i:(j - 1)))
        end
        i = j
    end
    return nothing
end

feed_type(::VortexStreams.Feed{R}) where {R} = R

function VortexStreams.curead!(dest::CuArray{T,N}, w::VortexStreams.FeedWindow, column::Symbol) where {T,N}
    VortexStreams.check_index(w.index)
    R = fieldtype(feed_type(w.index.feed), column)
    R <: Tensor || throw(ArgumentError("expected a tensor field"))
    element, shape = VortexStreams.feed_shape(R)
    T === element && size(dest) == (shape..., length(w)) ||
        throw(DimensionMismatch("CUDA window destination"))
    CUDA.device(dest) == CUDA.device() || throw(ArgumentError("wrong destination device"))
    GC.@preserve dest begin
        offset = 0
        Vortex.cuscan(w; select = column) do plan
            for batch in plan
                b = batch.batches
                bytes = length(batch) * sizeof(T)
                bytes <= sizeof(dest) - offset || throw(VortexError("oversized CUDA window"))
                # The clipped CuDeviceArray is contiguous in Julia order.
                ptr = reinterpret(CuPtr{UInt8}, pointer(batch.data))
                Driver.cuMemcpyDtoDAsync_v2(pointer(dest) + offset, ptr, bytes, b.stream)
                offset += bytes
            end
        end
        offset == sizeof(dest) || throw(VortexError("incomplete CUDA window"))
    end
    return dest
end

struct DeviceBatchReader{R,A,C}
    reader::R
    staging::A
    context::C
end

Base.size(plan::DeviceBatchReader) = size(plan.staging)
Base.eltype(plan::DeviceBatchReader) = eltype(plan.staging)

function VortexStreams.gpu_batches(f, index::VortexStreams.TimeIndex, column::Symbol; kwargs...)
    return VortexStreams.batches(index, column; kwargs...) do reader
        staging = Array{eltype(reader)}(undef, size(reader))
        CUDA.pin(staging)
        return f(DeviceBatchReader(reader, staging, CUDA.context()))
    end
end

function VortexStreams.readrows!(dest::CuArray, plan::DeviceBatchReader,
                          rows::AbstractVector{<:Integer})
    CUDA.context() == plan.context == CUDA.context(dest) ||
        throw(ArgumentError("changed CUDA context"))
    size(dest) == size(plan) && eltype(dest) === eltype(plan) ||
        throw(DimensionMismatch("expected a full device batch"))
    VortexStreams.readrows!(plan.staging, plan.reader, rows)
    # CUDA.jl waits for pinned input to be reusable before returning.
    return copyto!(dest, plan.staging)
end

end
