# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors

module VortexStreamsDiskArraysExt

import DiskArrays
import VortexStreams

struct DiskTensor{T,N,A} <: DiskArrays.AbstractDiskArray{T,N}
    cursor::A
end

function VortexStreams.diskarray(a::VortexStreams.TensorFile{T,N}) where {T,N}
    VortexStreams.check_file(a)
    return DiskTensor{T,N,typeof(a)}(a)
end

Base.size(a::DiskTensor) = size(a.cursor)
DiskArrays.haschunks(::DiskTensor) = DiskArrays.Chunked()

function DiskArrays.eachchunk(a::DiskTensor)
    spatial = map(n -> DiskArrays.RegularChunks(n, 0, n), Base.front(size(a)))
    samples = DiskArrays.IrregularChunks(copy(a.cursor.offsets))
    return DiskArrays.GridChunks(spatial..., samples)
end

function DiskArrays.readblock!(a::DiskTensor{T,N}, out,
                               ranges::Vararg{AbstractUnitRange,N}) where {T,N}
    return VortexStreams.readblock!(a.cursor, out, ranges...)
end

struct DiskBatch{T,N,R} <: DiskArrays.AbstractDiskArray{T,N}
    reader::R
    scratch::Array{T,N}
    dims::NTuple{N,Int}
end

"""Expose a planned crop across sealed files. The view expires with the reader."""
function VortexStreams.diskarray(r::VortexStreams.BatchReader{T,N}) where {T,N}
    VortexStreams.check_index(r.index)
    r.handle == C_NULL && throw(ArgumentError("inactive batch reader"))
    dims = (Base.front(size(r))..., length(r.index))
    return DiskBatch{T,N,typeof(r)}(r, Array{T,N}(undef, size(r)), dims)
end

Base.size(a::DiskBatch) = a.dims
DiskArrays.haschunks(::DiskBatch) = DiskArrays.Chunked()
DiskArrays.eachchunk(a::DiskBatch) = DiskArrays.GridChunks(a, size(a.reader))

function DiskArrays.readblock!(a::DiskBatch{T,N}, out,
                               ranges::Vararg{AbstractUnitRange,N}) where {T,N}
    checkbounds(a, ranges...)
    size(out) == map(length, ranges) || throw(DimensionMismatch("block size"))
    isempty(out) && return out
    rows = last(ranges)
    capacity = size(a.scratch, N)
    if out isa Array{T,N} && length(rows) <= capacity &&
       Base.front(size(out)) == Base.front(size(a))
        return VortexStreams.readrows!(out, a.reader, rows)
    end
    for start in first(rows):capacity:last(rows)
        batch = start:min(start + capacity - 1, last(rows))
        VortexStreams.read_batch_prefix!(a.scratch, a.reader, batch)
        offset = firstindex(out, N) + start - first(rows)
        target = CartesianIndices((Base.front(axes(out))..., offset:(offset + length(batch) - 1)))
        source = CartesianIndices((Base.front(ranges)..., Base.OneTo(length(batch))))
        copyto!(out, target, a.scratch, source)
    end
    return out
end

end
