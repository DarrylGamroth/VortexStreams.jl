# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors

"""Whether the loaded provider supports fast summaries, sealed caching and mapped folds."""
has_window_reductions() = window_reductions

function require_window_reductions()
    has_window_reductions() ||
        throw(VortexError("this provider lacks planned window reductions"))
end

struct ReductionWindow{R}
    reader::R
    start::Int64
    stop::Int64
end

"""
    window(reader::WindowReader, start, stop)

Describe the selected coordinates in the half-open nanosecond window for
`summarize` or `mapreduce`. Evaluating the selection reads the reader's current
prefix. Use it only within the `project` callback.
"""
function window(r::WindowReader, start, stop)
    check_index(r.index)
    r.handle == C_NULL && throw(ArgumentError("inactive window reader"))
    return ReductionWindow(r, nanoseconds(start), nanoseconds(stop))
end

summarize(w::ReductionWindow) = summarize(w.reader, w.start, w.stop)

# Only bits cross this boundary. The callback sees a borrowed byte span and
# returns its result through the same stack slot before the next span arrives.
struct FoldState{T,F,O,A}
    map::F
    reduce::O
    value::A
end

function fold_span(state::Ptr{FoldState{T,F,O,A}}, failure::FoldFailure, data::Ptr{T},
                   bytes::Csize_t)::Cint where {T,F,O,A}
    try
        iszero(rem(bytes, sizeof(T))) || error("incomplete projected coordinate")
        s = unsafe_load(state)
        value = s.value
        for i in 1:(Int(bytes) ÷ sizeof(T))
            value = s.reduce(value, s.map(unsafe_load(data, i)))::A
        end
        unsafe_store!(state, FoldState{T,F,O,A}(s.map, s.reduce, value))
        return 0
    catch ex
        # Never unwind through Rust. Propagate the original exception once
        # the reader is released and the native error has been consumed.
        failure.exception = Some(ex)
        return 1
    end
end

"""
    mapreduce(f, op, window(reader, start, stop); init)

Fold projected coordinates in physical order after applying the reader filter.
The initial value is returned for an empty window. Use bits-only callables and
an isbits accumulator of fixed type. Callbacks must not reenter the index.
After warm-up the fold allocates no output buffer. User functions must also
avoid allocations. For Float32 input, `abs2 ∘ Float64` with `+` and a Float64
initial value runs entirely in Rust, widening each coordinate before squaring.
"""
function Base.mapreduce(f::F, op::O, w::ReductionWindow{<:WindowReader{T}};
                        init) where {F,O,T}
    r = w.reader
    index = r.index
    check_index(index)
    r.handle == C_NULL && throw(ArgumentError("inactive window reader"))
    require_window_reductions()
    if T === Float32 && f === (abs2 ∘ Float64) && op === (+) && init isa Float64
        result = Ref(init)
        checked(index.err, @ccall libvortex.vx_window_reader_energy_f32(
            r.handle::Handle, index.handle::Handle, w.start::Int64, w.stop::Int64,
            result::Ref{Float64}, index.err::ErrorRef)::Cint)
        return result[]
    end
    # Type objects in a composed function need not be stored in the fold state.
    f === (abs2 ∘ Float64) && return fold_window(x -> abs2(Float64(x)), op, w, init)
    return fold_window(f, op, w, init)
end

function fold_window(f::F, op::O, w::ReductionWindow{<:WindowReader{T}},
                     init::A) where {T,F,O,A}
    T in PRIMITIVES && Base.ENDIAN_BOM == 0x04030201 ||
        throw(ArgumentError("expected little-endian primitive coordinates"))
    isbitstype(FoldState{T,F,O,A}) ||
        throw(ArgumentError("expected isbits functions and accumulator"))
    r = w.reader
    index = r.index
    state = Ref(FoldState{T,F,O,A}(f, op, init))
    callback = @cfunction(fold_span, Cint,
                          (Ptr{FoldState{T,F,O,A}}, Ref{FoldFailure}, Ptr{T}, Csize_t))
    index.visiting = true
    try
        checked(index.err, @ccall libvortex.vx_window_reader_visit(
            r.handle::Handle, index.handle::Handle, w.start::Int64, w.stop::Int64,
            callback::Ptr{Cvoid}, state::Ref{FoldState{T,F,O,A}}, r.failure::Ref{FoldFailure},
            index.err::ErrorRef)::Cint)
        return state[].value
    catch
        isnothing(r.failure.exception) && rethrow()
        throw(something(r.failure.exception))
    finally
        index.visiting = false
        r.failure.exception = nothing
    end
end
