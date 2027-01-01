# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors

# Training samples are kept alive through setup. Only the descriptor crosses
# the ABI, and Rust owns the prepared compressor when setup returns.
struct Encoding{S}
    kind::UInt8
    bits::UInt8
    exponent::UInt8
    factor::UInt8
    patches::Csize_t
    reference::UInt64
    sample::S
end

function encoding(kind, bits; exponent = 0, factor = 0, patches = 0,
                  reference = 0, sample = nothing)
    patches >= 0 || throw(ArgumentError("negative exception budget"))
    ref = reference < 0 ? reinterpret(UInt64, Int64(reference)) : UInt64(reference)
    return Encoding{typeof(sample)}(kind, bits, exponent, factor, patches, ref, sample)
end

"""Pack unsigned words, rejecting values outside the declared width."""
packed(bits::Integer) = encoding(1, bits)

"""Keep only the low bits of unsigned words. This discards high bits."""
lowbits(bits::Integer) = encoding(2, bits)

"""ZigZag encode signed words and pack the resulting unsigned values."""
zigzag(bits::Integer) = encoding(3, bits)

"""Pack FastLanes differences, applying ZigZag to signed differences."""
delta(bits::Integer) = encoding(4, bits)

"""Subtract a constant integer reference before packing the residuals."""
frameofreference(base::Integer, bits::Integer) = encoding(5, bits; reference = base)

"""Pack signed ALP integers with a fixed exception budget per block."""
alp(bits::Integer; exponent::Integer = 0, factor::Integer = 0, patches::Integer = 0) =
    encoding(6, bits; exponent, factor, patches)

"""Train lossless ALP-RD on native floats during setup. Reserve patches per block."""
function alprd(sample::AbstractArray{T}; patches::Integer = 0) where {T<:Union{Float32,Float64}}
    isempty(sample) && throw(ArgumentError("empty ALP-RD training sample"))
    return encoding(7, 0; patches, sample = collect(vec(sample)))
end

struct ColumnEncoding
    kind::UInt8
    bits::UInt8
    exponent::UInt8
    factor::UInt8
    patches::Csize_t
    reference::UInt64
    sample::View
end

function column_encodings(examples, compression::NamedTuple, coalesce)
    isempty(compression) && !coalesce && return nothing
    Vortex.capabilities().compression ||
        throw(VortexError("the loaded library lacks stream compression support"))
    all(in(keys(examples)), keys(compression)) ||
        throw(ArgumentError("unknown compression column"))
    descriptors = ColumnEncoding[]
    for name in keys(examples)
        spec = get(compression, name, encoding(0, 0))
        spec isa Encoding || throw(ArgumentError("expected a compression plan for $name"))
        sample = spec.sample
        view = if isnothing(sample)
            View(C_NULL, 0)
        else
            eltype(sample) === eltype(examples[name]) ||
                throw(ArgumentError("training sample type differs from $name"))
            View(Ptr{UInt8}(pointer(sample)), sizeof(sample))
        end
        push!(descriptors, ColumnEncoding(spec.kind, spec.bits, spec.exponent, spec.factor,
                                          spec.patches, spec.reference, view))
    end
    return descriptors
end
