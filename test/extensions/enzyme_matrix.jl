# Feature matrix of the Enzyme extension: one small kernel per kernel feature, kind of
# control flow, math function, argument activity and mode. Each cell differentiates a launch
# in forward and in reverse mode and checks the result against central finite differences
# of the launch itself.
#
# A back end passes the cells that are known to fail as `broken` (they are run, and must
# fail) and the ones that cannot be run as `skipped`. `enzyme_matrix_status` prints the
# outcome of every cell, to bring these tables up to date.

using Test
using Enzyme
using KernelAbstractions
using KernelAbstractions: @atomic
using LinearAlgebra: dot, norm
import Adapt
import Random
import SpecialFunctions

# Launches

function matrix_launch(backend, kernel!, ndrange, args...)
    kernel!(backend)(args...; ndrange)
    KernelAbstractions.synchronize(backend)
    return
end

# `sizes` is `(ndrange, workgroupsize)`
function matrix_launch_grouped(backend, kernel!, sizes, args...)
    kernel!(backend, sizes[2])(args...; ndrange = sizes[1])
    KernelAbstractions.synchronize(backend)
    return
end

# The ndrange is fixed when the kernel is constructed (#924)
function matrix_launch_static(backend, kernel!, sizes, args...)
    kernel!(backend, sizes[2], sizes[1])(args...)
    KernelAbstractions.synchronize(backend)
    return
end

# The kernel argument `(x, s)` is built in the differentiated function from an array and an
# active scalar, so that Enzyme annotates it `MixedDuplicated`.
function matrix_launch_mixed(backend, kernel!, ndrange, y, x, s)
    kernel!(backend)(y, (x, s); ndrange)
    KernelAbstractions.synchronize(backend)
    return
end

# Kernel features

@kernel function matrix_linear!(y, x)
    I = @index(Global, Linear)
    @inbounds y[I] = x[I]^2 + y[I] * x[I]
end

@kernel function matrix_cartesian!(y, x)
    I = @index(Global, Cartesian)
    @inbounds y[I] = x[I]^2 * I[1] + x[I[1], 1] * y[I]
end

@kernel function matrix_local!(y, x)
    I = @index(Global, Linear)
    i = @index(Local, Linear)
    @inbounds y[I] = x[I]^2 * i + y[I]
end

@kernel function matrix_group!(y, x)
    I = @index(Global, Linear)
    g = @index(Group, Linear)
    @inbounds y[I] = x[I]^2 * g + y[I]
end

@kernel function matrix_local_group_cartesian!(y, x)
    I = @index(Global, Cartesian)
    i = @index(Local, Cartesian)
    g = @index(Group, Cartesian)
    @inbounds y[I] = x[I]^2 * i[2] + g[1] * x[I] * y[I]
end

@kernel function matrix_synchronize!(y, x)
    I = @index(Global, Linear)
    t = @inbounds x[I]^2
    @synchronize
    @inbounds y[I] = t * x[I] + y[I]
end

# Each work-item reads what another work-item of its group wrote
@kernel function matrix_localmem!(y, x)
    N = @uniform prod(@groupsize())
    I = @index(Global, Linear)
    i = @index(Local, Linear)
    shared = @localmem eltype(x) (N,)
    @inbounds begin
        shared[i] = x[I]^2
        @synchronize
        y[I] = shared[N - i + 1] * x[I]
    end
end

@kernel function matrix_private!(y, x)
    I = @index(Global, Linear)
    scratch = @private eltype(x) (2,)
    @inbounds begin
        scratch[1] = x[I]
        scratch[2] = x[I]^2
        y[I] = scratch[1] * scratch[2] + y[I]
    end
end

# `y` has 8 elements and is shorter than the ndrange, so several work-items update each one
@kernel function matrix_atomic!(y, x)
    I = @index(Global, Linear)
    j = (I - 1) % 8 + 1
    @inbounds @atomic y[j] += x[I]^2
end

# Every work-item reads `x[1]`, so that the reverse pass accumulates into one adjoint from
# all of them
@kernel function matrix_shared_read!(y, x)
    I = @index(Global, Linear)
    @inbounds y[I] = x[I]^2 * x[1]
end

@kernel function matrix_rand!(y, x)
    Random.seed!(1234)
    I = @index(Global, Linear)
    @inbounds y[I] = x[I]^2 * rand(eltype(x))
end

@kernel unsafe_indices = true function matrix_unsafe_indices!(y, x)
    N = @uniform prod(@groupsize())
    g = @index(Group, Linear)
    i = @index(Local, Linear)
    I = (g - 1) * N + i
    if I <= length(y)
        @inbounds y[I] = x[I]^2 + y[I] * x[I]
    end
end

@kernel function matrix_tuple!(y, xs)
    I = @index(Global, Linear)
    @inbounds y[I] = xs[1][I]^2 * xs[2][I]
end

# The array is selected at run time (#997)
@kernel function matrix_tuple_dynamic!(y, xs)
    I = @index(Global, Linear)
    a = (I - 1) % 2 + 1
    @inbounds y[I] = xs[a][I]^2
end

# Control flow. The loops iterate a contraction, so that the result stays bounded for every
# trip count, and read a column of `x` that belongs to the work-item.

@inline matrix_step(s, x) = s * (1 - x^2) + x

@kernel function matrix_loop_constant!(y, x)
    I = @index(Global, Linear)
    s = zero(eltype(y))
    for j in 1:4
        s = @inbounds matrix_step(s, x[j, I])
    end
    @inbounds y[I] = s
end

# A constant trip count that is too large to unroll
@kernel function matrix_loop_constant_large!(y, x)
    I = @index(Global, Linear)
    s = zero(eltype(y))
    for j in 1:1000
        s = @inbounds matrix_step(s, x[(j - 1) % 8 + 1, I])
    end
    @inbounds y[I] = s
end

@kernel function matrix_loop_argument!(y, x, N)
    I = @index(Global, Linear)
    s = zero(eltype(y))
    for j in 1:N
        s = @inbounds matrix_step(s, x[j, I])
    end
    @inbounds y[I] = s
end

@kernel function matrix_loop_size!(y, x)
    I = @index(Global, Linear)
    s = zero(eltype(y))
    for j in 1:size(x, 1)
        s = @inbounds matrix_step(s, x[j, I])
    end
    @inbounds y[I] = s
end

@kernel function matrix_loop_index!(y, x)
    I = @index(Global, Linear)
    s = zero(eltype(y))
    for j in 1:I
        s = @inbounds matrix_step(s, x[j, I])
    end
    @inbounds y[I] = s
end

# The reproducer of #988
@kernel function matrix_loop_data!(y, x, n)
    I = @index(Global, Linear)
    s = zero(eltype(y))
    for j in 1:(@inbounds n[I])
        s = @inbounds matrix_step(s, x[j, I])
    end
    @inbounds y[I] = s
end

@kernel function matrix_loop_while!(y, x)
    I = @index(Global, Linear)
    s = zero(eltype(y))
    while s < 2
        s = @inbounds s * (1 + x[1, I]^2) + x[1, I]
    end
    @inbounds y[I] = s
end

@kernel function matrix_branch!(y, x)
    I = @index(Global, Linear)
    @inbounds y[I] = x[I] > 0.5 ? x[I]^2 : -3 * x[I] * y[I]
end

# Paths that throw: a bounds check, and the check for a division by zero
@kernel function matrix_boundscheck!(y, x)
    I = @index(Global, Linear)
    y[I] = x[I]^2 + y[I] * x[I]
end

@kernel function matrix_division!(y, x)
    I = @index(Global, Linear)
    j = (I - 1) % length(x) + 1
    @inbounds y[I] = x[j]^2 + y[I] * x[j]
end

# `@synchronize` in a kernel whose work-items compute their own bounds check (#584)
@kernel unsafe_indices = true function matrix_unsafe_synchronize!(y, x)
    N = @uniform prod(@groupsize())
    g = @index(Group, Linear)
    i = @index(Local, Linear)
    I = (g - 1) * N + i
    t = I <= length(y) ? (@inbounds x[I]^2) : zero(eltype(x))
    @synchronize
    if I <= length(y)
        @inbounds y[I] = t * x[I] + y[I]
    end
end

# Argument activity

@kernel function matrix_const!(y, @Const(x))
    I = @index(Global, Linear)
    @inbounds y[I] = x[I]^2 + y[I] * x[I]
end

@kernel function matrix_scalar!(y, s)
    I = @index(Global, Linear)
    @inbounds y[I] = y[I] * s + s^2
end

struct MatrixPair{A}
    y::A
    x::A
end
Adapt.@adapt_structure MatrixPair

@kernel function matrix_struct!(p)
    I = @index(Global, Linear)
    @inbounds p.y[I] = p.x[I]^2 + p.y[I] * p.x[I]
end

@kernel function matrix_mixed!(y, p)
    I = @index(Global, Linear)
    @inbounds y[I] = p[1][I]^2 * p[2] + y[I]
end

# Math. `autodiff_deferred` in a kernel, which is the pattern of EnzymeAD/Enzyme.jl#4132, and
# much cheaper to compile than the derivative of a launch.

@kernel function matrix_deferred_reverse!(dx, @Const(x), f)
    I = @index(Global, Linear)
    @inbounds dx[I] = Enzyme.autodiff_deferred(Reverse, Const(f), Active, Active(x[I]))[1][1]
end

@kernel function matrix_deferred_forward!(dx, @Const(x), f)
    I = @index(Global, Linear)
    @inbounds dx[I] = Enzyme.autodiff_deferred(Forward, Const(f), Duplicated, Duplicated(x[I], one(eltype(x))))[1]
end

@kernel function matrix_math!(y, x, f)
    I = @index(Global, Linear)
    @inbounds y[I] = f(x[I])
end

# A function that calls `f`. With `f` itself as the function to differentiate, Enzyme does not
# go through the method that the back end overrides it with.
struct MatrixCall{F}
    f::F
end
(call::MatrixCall)(x) = call.f(x)

matrix_cube(x) = x * x * x
matrix_fma(x) = fma(x, x, x)
matrix_muladd(x) = muladd(x, x, x)
matrix_pown(x) = x^Int32(3)
matrix_ldexp(x) = ldexp(x, Int32(3))
function matrix_sincos(x)
    s, c = sincos(x)
    return s * c
end

# `(name, f, (lo, hi))`: `f(T)` is the function of one argument to call, and the
# interval is where its arguments are taken from. The intervals stay away from singularities,
# and their sample points from the jumps and kinks of the functions. A function of two
# arguments is differentiated in each one, with the other one fixed.
#
# The functions that SPIRVIntrinsics lowers to a math built-in for which EnzymeAD/Enzyme#3954
# adds a derivative
const MATRIX_MATH = (
    ("acos", Returns(acos), (-0.8, 0.8)), ("acosh", Returns(acosh), (1.2, 3.0)),
    ("asin", Returns(asin), (-0.8, 0.8)), ("asinh", Returns(asinh), (-2.0, 2.0)),
    ("atan", Returns(atan), (-2.0, 2.0)), ("atanh", Returns(atanh), (-0.8, 0.8)),
    ("cbrt", Returns(cbrt), (0.2, 2.0)), ("ceil", Returns(ceil), (0.1, 0.9)),
    ("cos", Returns(cos), (-2.0, 2.0)), ("cosh", Returns(cosh), (-2.0, 2.0)),
    ("cospi", Returns(cospi), (-0.8, 0.8)),
    ("erf", Returns(SpecialFunctions.erf), (-2.0, 2.0)),
    ("erfc", Returns(SpecialFunctions.erfc), (-2.0, 2.0)),
    ("exp", Returns(exp), (-2.0, 2.0)), ("exp2", Returns(exp2), (-2.0, 2.0)),
    ("exp10", Returns(exp10), (-1.0, 1.0)), ("expm1", Returns(expm1), (-2.0, 2.0)),
    ("abs", Returns(abs), (-0.85, 0.9)), ("floor", Returns(floor), (0.1, 0.9)),
    ("log", Returns(log), (0.2, 3.0)), ("log2", Returns(log2), (0.2, 3.0)),
    ("log10", Returns(log10), (0.2, 3.0)), ("log1p", Returns(log1p), (-0.5, 2.0)),
    ("round", Returns(round), (0.1, 0.9)), ("sin", Returns(sin), (-2.0, 2.0)),
    ("sinh", Returns(sinh), (-2.0, 2.0)), ("sinpi", Returns(sinpi), (-0.8, 0.8)),
    ("sqrt", Returns(sqrt), (0.2, 3.0)), ("tan", Returns(tan), (-1.0, 1.0)),
    ("tanh", Returns(tanh), (-2.0, 2.0)), ("trunc", Returns(trunc), (0.1, 0.9)),
    ("pow, base", T -> Base.Fix2(^, T(1.7)), (0.3, 2.0)),
    ("pow, exponent", T -> Base.Fix1(^, T(1.7)), (0.5, 2.5)),
    ("atan2, first argument", T -> Base.Fix2(atan, T(1.7)), (0.3, 2.0)),
    ("atan2, second argument", T -> Base.Fix1(atan, T(1.7)), (0.3, 2.0)),
    ("hypot", T -> Base.Fix2(hypot, T(1.7)), (0.3, 2.0)),
    ("max", T -> Base.Fix2(max, T(1.13)), (0.3, 2.0)),
    ("min", T -> Base.Fix2(min, T(1.13)), (0.3, 2.0)),
    ("copysign, magnitude", T -> Base.Fix2(copysign, T(-1.7)), (-0.85, 0.9)),
    ("copysign, sign", T -> Base.Fix1(copysign, T(1.7)), (-0.85, 0.9)),
    ("fma", Returns(matrix_fma), (0.3, 2.0)),
)
# The ones it leaves out, and functions that are not lowered to a built-in
const MATRIX_MATH_OTHER = (
    ("polynomial", Returns(matrix_cube), (0.3, 2.0)),
    ("pown", Returns(matrix_pown), (0.3, 2.0)), ("ldexp", Returns(matrix_ldexp), (0.3, 2.0)),
    ("sincos", Returns(matrix_sincos), (-2.0, 2.0)), ("tanpi", Returns(tanpi), (-0.4, 0.4)),
    ("gamma", Returns(SpecialFunctions.gamma), (1.2, 3.0)),
    ("loggamma", Returns(SpecialFunctions.loggamma), (1.2, 3.0)),
    ("muladd", Returns(matrix_muladd), (0.3, 2.0)),
)

# Cells

# A launch `launch(backend, kernel, sizes, args...)` to differentiate. `args(T)` builds the
# arguments on the host. An argument that holds arrays of floating-point numbers is
# `Duplicated`, unless its position is in `constant`. A floating-point scalar, or an isbits
# struct of them, is `Const`, unless its position is in `active`.
struct MatrixCell
    name::String
    launch::Any
    kernel::Any
    sizes::Any
    args::Any
    constant::Tuple
    active::Tuple
end
MatrixCell(name, launch, kernel, sizes, args; constant = (), active = ()) =
    MatrixCell(name, launch, kernel, sizes, args, constant, active)

# Equidistant points in the interior of `(lo, hi)`
matrix_ramp(::Type{T}, dims...; lo = 0.1, hi = 0.9) where {T} =
    T[lo + (hi - lo) * (i - 0.5) / prod(dims) for i in LinearIndices(dims)]

matrix_args_yx(T) = (matrix_ramp(T, 32; lo = 0.3, hi = 0.7), matrix_ramp(T, 32))
matrix_args_loop(T) = (matrix_ramp(T, 8; lo = 0.3, hi = 0.7), matrix_ramp(T, 8, 8))

const MATRIX_BASELINE = MatrixCell("linear index", matrix_launch, matrix_linear!, 32, matrix_args_yx)

const MATRIX_FEATURES = (
    MATRIX_BASELINE,
    MatrixCell(
        "Cartesian index", matrix_launch, matrix_cartesian!, (4, 8),
        T -> (matrix_ramp(T, 4, 8; lo = 0.3, hi = 0.7), matrix_ramp(T, 4, 8))
    ),
    MatrixCell("local index", matrix_launch_grouped, matrix_local!, (32, 16), matrix_args_yx),
    MatrixCell("group index", matrix_launch_grouped, matrix_group!, (32, 16), matrix_args_yx),
    MatrixCell(
        "local and group Cartesian index", matrix_launch_grouped, matrix_local_group_cartesian!,
        ((4, 8), (2, 4)), T -> (matrix_ramp(T, 4, 8; lo = 0.3, hi = 0.7), matrix_ramp(T, 4, 8))
    ),
    MatrixCell("static workgroupsize", matrix_launch_grouped, matrix_linear!, (32, 16), matrix_args_yx),
    MatrixCell("static ndrange", matrix_launch_static, matrix_linear!, (32, 16), matrix_args_yx),
    MatrixCell("@synchronize", matrix_launch_grouped, matrix_synchronize!, (32, 16), matrix_args_yx),
    MatrixCell("@localmem", matrix_launch_grouped, matrix_localmem!, (32, 16), matrix_args_yx),
    MatrixCell("@private", matrix_launch_grouped, matrix_private!, (32, 16), matrix_args_yx),
    MatrixCell(
        "atomics", matrix_launch, matrix_atomic!, 32,
        T -> (matrix_ramp(T, 8; lo = 0.3, hi = 0.7), matrix_ramp(T, 32))
    ),
    MatrixCell("read shared by work-items", matrix_launch, matrix_shared_read!, 32, matrix_args_yx),
    MatrixCell("RNG", matrix_launch, matrix_rand!, 32, matrix_args_yx),
    # an ndrange that the workgroups don't cover
    MatrixCell("unsafe_indices", matrix_launch_grouped, matrix_unsafe_indices!, (24, 16), matrix_args_yx),
    MatrixCell(
        "tuple of arrays", matrix_launch, matrix_tuple!, 32,
        T -> (matrix_ramp(T, 32), (matrix_ramp(T, 32), matrix_ramp(T, 32; lo = 0.3, hi = 0.7)))
    ),
    MatrixCell(
        "tuple of arrays, run-time index", matrix_launch, matrix_tuple_dynamic!, 32,
        T -> (matrix_ramp(T, 32), (matrix_ramp(T, 32), matrix_ramp(T, 32; lo = 0.3, hi = 0.7)))
    ),
)

const MATRIX_CONTROL_FLOW = (
    MatrixCell("loop, constant trip count", matrix_launch, matrix_loop_constant!, 8, matrix_args_loop),
    MatrixCell("loop, large constant trip count", matrix_launch, matrix_loop_constant_large!, 8, matrix_args_loop),
    MatrixCell(
        "loop, trip count from an argument", matrix_launch, matrix_loop_argument!, 8,
        T -> (matrix_args_loop(T)..., 6)
    ),
    MatrixCell("loop, trip count from an array size", matrix_launch, matrix_loop_size!, 8, matrix_args_loop),
    MatrixCell("loop, trip count from the index", matrix_launch, matrix_loop_index!, 8, matrix_args_loop),
    MatrixCell(
        "loop, trip count from data", matrix_launch, matrix_loop_data!, 8,
        T -> (matrix_args_loop(T)..., [3, 1, 8, 5, 2, 7, 4, 6])
    ),
    MatrixCell("while loop", matrix_launch, matrix_loop_while!, 8, matrix_args_loop),
    MatrixCell("branch on data", matrix_launch, matrix_branch!, 32, matrix_args_yx),
    MatrixCell("bounds check", matrix_launch, matrix_boundscheck!, 32, matrix_args_yx),
    MatrixCell("integer division that can throw", matrix_launch, matrix_division!, 32, matrix_args_yx),
    # an ndrange that the workgroups don't cover, so that the last one has padding work-items
    MatrixCell("@synchronize with padding work-items", matrix_launch_grouped, matrix_synchronize!, (24, 16), matrix_args_yx),
    MatrixCell("@synchronize with unsafe_indices", matrix_launch_grouped, matrix_unsafe_synchronize!, (24, 16), matrix_args_yx),
)

const MATRIX_ACTIVITY = (
    MatrixCell("Const array", matrix_launch, matrix_linear!, 32, matrix_args_yx; constant = (2,)),
    MatrixCell("@Const argument, Duplicated", matrix_launch, matrix_const!, 32, matrix_args_yx),
    MatrixCell("@Const argument, Const", matrix_launch, matrix_const!, 32, matrix_args_yx; constant = (2,)),
    MatrixCell("Const scalar", matrix_launch, matrix_scalar!, 32, T -> (matrix_ramp(T, 32), T(1.3))),
    MatrixCell("Active scalar", matrix_launch, matrix_scalar!, 32, T -> (matrix_ramp(T, 32), T(1.3)); active = (2,)),
    MatrixCell("struct of arrays", matrix_launch, matrix_struct!, 32, T -> (MatrixPair(matrix_args_yx(T)...),)),
    MatrixCell(
        "NamedTuple of arrays", matrix_launch, matrix_struct!, 32,
        T -> ((; y = matrix_ramp(T, 32; lo = 0.3, hi = 0.7), x = matrix_ramp(T, 32)),)
    ),
    MatrixCell(
        "MixedDuplicated", matrix_launch_mixed, matrix_mixed!, 32,
        T -> (matrix_args_yx(T)..., T(1.3)); active = (3,)
    ),
)

# Arguments, shadows and directions

matrix_map(f, x::AbstractArray) = f(x)
matrix_map(f, x::Union{Tuple, NamedTuple}) = map(a -> matrix_map(f, a), x)
matrix_map(f, x::MatrixPair) = MatrixPair(matrix_map(f, x.y), matrix_map(f, x.x))
matrix_map(f, x) = x

# The floating-point type that an element of type `E` is made of: `E` itself, or the type of
# all the fields of an isbits struct such as a static vector. `nothing` for other types.
matrix_float(::Type{T}) where {T <: AbstractFloat} = T
function matrix_float(::Type{E}) where {E}
    (isbitstype(E) && fieldcount(E) > 0) || return nothing
    Ts = map(matrix_float, fieldtypes(E))
    return allequal(Ts) ? first(Ts) : nothing
end

# The floating-point numbers of an array on the host, as a vector
matrix_numbers(a::Array) = reinterpret(matrix_float(eltype(a)), vec(a))

# `f(a, k)` for the `k`th array of floating-point numbers in `arg`, `g(a)` for other arrays
function matrix_map_floats(f, g, arg)
    k = Ref(0)
    return matrix_map(arg) do a
        matrix_float(eltype(a)) !== nothing ? f(a, k[] += 1) : g(a)
    end
end

# The arrays of floating-point numbers in an argument
matrix_leaves(x::AbstractArray) = matrix_float(eltype(x)) !== nothing ? (x,) : ()
matrix_leaves(x::Union{Tuple, NamedTuple}) = mapreduce(matrix_leaves, (a, b) -> (a..., b...), values(x); init = ())
matrix_leaves(x::MatrixPair) = (x.y, x.x)
matrix_leaves(x) = ()

# Direction `d` for the `k`th array of the argument at position `i`
matrix_direction(::Type{T}, dims::Tuple, d, i, k) where {T} =
    T[cos(0.7 * j + 1.9 * d + 0.3 * i + 0.11 * k) for j in LinearIndices(dims)]

# A scalar argument: a floating-point number, or an isbits struct of them that is not an
# array. Its numbers as a vector, the scalar of the type of `arg` with other numbers, and
# direction `d` for it at position `i`.
matrix_isscalar(arg) = !(arg isa AbstractArray) && matrix_float(typeof(arg)) !== nothing
matrix_scalar_numbers(arg) = collect(reinterpret(matrix_float(typeof(arg)), [arg]))
matrix_scalar(arg, numbers) = only(reinterpret(typeof(arg), numbers))
matrix_scalar_direction(arg, d, i) =
    matrix_direction(matrix_float(typeof(arg)), (length(matrix_scalar_numbers(arg)),), d, i, 0)

# The array `a` of the host moved by `ε` in that direction. `a` is not used for `ε = nothing`.
function matrix_moved(a::Array, ε, d, i, k)
    numbers = matrix_numbers(a)
    direction = matrix_direction(eltype(numbers), size(numbers), d, i, k)
    moved = ε === nothing ? direction : numbers .+ ε .* direction
    return collect(reshape(reinterpret(eltype(a), moved), size(a)))
end

# The arguments on the back end, moved by `ε` in direction `d`. `d == 0` leaves them alone.
function matrix_arguments(cell, ArrayT, ::Type{T}; ε = zero(T), d = 0) where {T}
    host = cell.args(T)
    return ntuple(length(host)) do i
        arg = host[i]
        if matrix_isscalar(arg)
            (d != 0 && i in cell.active) || return arg
            matrix_scalar(arg, matrix_scalar_numbers(arg) .+ ε .* matrix_scalar_direction(arg, d, i))
        else
            moved = d != 0 && !(i in cell.constant)
            matrix_map_floats(ArrayT, arg) do a, k
                ArrayT(moved ? matrix_moved(a, ε, d, i, k) : a)
            end
        end
    end
end

# Shadows of the arguments that hold direction `d`. `nothing` for a constant argument.
function matrix_shadows(cell, ArrayT, ::Type{T}, d) where {T}
    host = cell.args(T)
    return ntuple(length(host)) do i
        arg = host[i]
        (i in cell.constant || isempty(matrix_leaves(arg))) && return nothing
        matrix_map_floats(ArrayT, arg) do a, k
            ArrayT(matrix_moved(a, nothing, d, i, k))
        end
    end
end

# The arrays of the arguments that are not constant, as one vector on the host
function matrix_state(cell, ::Type{T}, args) where {T}
    state = T[]
    for i in eachindex(args)
        i in cell.constant && continue
        for leaf in matrix_leaves(args[i])
            append!(state, matrix_numbers(Array(leaf)))
        end
    end
    return state
end

function matrix_primal(cell, backend, ArrayT, ::Type{T}; ε = zero(T), d = 0) where {T}
    args = matrix_arguments(cell, ArrayT, T; ε, d)
    cell.launch(backend(), cell.kernel, cell.sizes, args...)
    return matrix_state(cell, T, args)
end

# Central finite difference of the launch in direction `d`
function matrix_finite_difference(cell, backend, ArrayT, ::Type{T}, d) where {T}
    ε = cbrt(eps(T))
    return (matrix_primal(cell, backend, ArrayT, T; ε, d) .- matrix_primal(cell, backend, ArrayT, T; ε = -ε, d)) ./ 2ε
end

# The error of the finite difference is of order `eps(T)^(2/3)`
matrix_tolerance(::Type{T}) where {T} = 1000 * eps(T)^(2 / 3)

matrix_annotation(arg, shadows::Tuple{Nothing, Vararg{Nothing}}) = Const(arg)
matrix_annotation(arg, shadows::Tuple{Any}) = Duplicated(arg, shadows[1])
matrix_annotation(arg, shadows::Tuple) = BatchDuplicated(arg, shadows)

function matrix_autodiff(mode, cell, backend, annotated)
    result = Enzyme.autodiff(
        mode, Const(cell.launch), Const(backend()), Const(cell.kernel), Const(cell.sizes), annotated...
    )
    KernelAbstractions.synchronize(backend())
    return result
end

# Checks. They return `nothing`, or a description of what is wrong.

# Forward mode: the tangent of every direction against the finite difference
function matrix_forward(cell, backend, ArrayT, ::Type{T}; mode = Forward, width = 1) where {T}
    args = matrix_arguments(cell, ArrayT, T)
    shadows = ntuple(d -> matrix_shadows(cell, ArrayT, T, d), width)
    annotated = ntuple(length(args)) do i
        if i in cell.active
            matrix_annotation(args[i], ntuple(d -> matrix_scalar(args[i], matrix_scalar_direction(args[i], d, i)), width))
        else
            matrix_annotation(args[i], map(s -> s[i], shadows))
        end
    end
    matrix_autodiff(mode, cell, backend, annotated)

    tol = matrix_tolerance(T)
    primal = matrix_primal(cell, backend, ArrayT, T)
    isapprox(matrix_state(cell, T, args), primal; rtol = tol) || return "wrong primal"
    for d in 1:width
        tangent = matrix_state(cell, T, shadows[d])
        expected = matrix_finite_difference(cell, backend, ArrayT, T, d)
        isapprox(tangent, expected; rtol = tol, atol = tol * (1 + norm(primal))) ||
            return "wrong tangent in direction $d: off by $(norm(tangent - expected)) of $(norm(expected))"
    end
    return nothing
end

# Reverse mode: `dot(w, J * v) == dot(J' * w, v)` for the adjoint `J' * w` of every seed `w`,
# with `J * v` from finite differences in three directions `v`
function matrix_reverse(cell, backend, ArrayT, ::Type{T}; mode = Reverse, width = 1) where {T}
    isempty(cell.active) || width == 1 || error("no batches of active scalars")
    args = matrix_arguments(cell, ArrayT, T)
    seeds = ntuple(d -> matrix_state(cell, T, matrix_shadows(cell, ArrayT, T, 100 + d)), width)
    shadows = ntuple(d -> matrix_shadows(cell, ArrayT, T, 100 + d), width)
    annotated = ntuple(length(args)) do i
        i in cell.active ? Active(args[i]) : matrix_annotation(args[i], map(s -> s[i], shadows))
    end
    # after the three constant arguments of the launch
    scalar_adjoints = matrix_autodiff(mode, cell, backend, annotated)[1][4:end]

    tol = matrix_tolerance(T)
    primal = matrix_primal(cell, backend, ArrayT, T)
    isapprox(matrix_state(cell, T, args), primal; rtol = tol) || return "wrong primal"
    for d in 1:width, dv in 1:3
        adjoint = matrix_state(cell, T, shadows[d])
        v = matrix_state(cell, T, matrix_shadows(cell, ArrayT, T, dv))
        Jv = matrix_finite_difference(cell, backend, ArrayT, T, dv)
        expected = dot(seeds[d], Jv)
        actual = dot(adjoint, v)
        for i in cell.active
            actual += dot(matrix_scalar_numbers(scalar_adjoints[i]), matrix_scalar_direction(args[i], dv, i))
        end
        abs(actual - expected) <= tol * (abs(expected) + norm(seeds[d]) * (1 + norm(primal))) ||
            return "wrong adjoint of seed $d in direction $dv: $actual instead of $expected"
    end
    return nothing
end

# `autodiff_deferred` of `f` in a kernel against its derivative on the host
function matrix_deferred(kernel!, f, interval, backend, ArrayT, ::Type{T}) where {T}
    x = matrix_ramp(T, 16; lo = interval[1], hi = interval[2])
    dx = ArrayT(zeros(T, 16))
    kernel!(backend())(dx, ArrayT(x), f; ndrange = 16)
    KernelAbstractions.synchronize(backend())
    expected = map(xi -> Enzyme.autodiff(Reverse, Const(f), Active, Active(xi))[1][1], x)
    return isapprox(Array(dx), expected; rtol = sqrt(eps(T))) ? nothing :
        "wrong derivative: off by $(norm(Array(dx) - expected)) of $(norm(expected))"
end

# The cells of the matrix as `(; group, name, mode, T, check)`. The cells that are not about
# the element type use the last one of `eltypes`.
function matrix_cases(backend, ArrayT, eltypes)
    cases = NamedTuple[]
    function both_modes!(group, cell, T)
        push!(cases, (; group, cell.name, mode = "forward", T, check = () -> matrix_forward(cell, backend, ArrayT, T)))
        push!(cases, (; group, cell.name, mode = "reverse", T, check = () -> matrix_reverse(cell, backend, ArrayT, T)))
        return
    end

    for (group, cells) in (
            "kernel features" => MATRIX_FEATURES,
            "control flow" => MATRIX_CONTROL_FLOW,
            "argument activity" => MATRIX_ACTIVITY,
        )
        for cell in cells
            both_modes!(group, cell, last(eltypes))
        end
    end

    for T in eltypes, (group, specs) in ("math" => MATRIX_MATH, "math, other" => MATRIX_MATH_OTHER)
        for (name, f, interval) in specs
            push!(cases, (; group, name, mode = "forward", T, check = () -> matrix_deferred(matrix_deferred_forward!, MatrixCall(f(T)), interval, backend, ArrayT, T)))
            push!(cases, (; group, name, mode = "reverse", T, check = () -> matrix_deferred(matrix_deferred_reverse!, MatrixCall(f(T)), interval, backend, ArrayT, T)))
        end
    end

    # The settings of the mode are passed on to the kernel
    for T in eltypes
        for (name, forward, reverse, width) in (
                ("default", Forward, Reverse, 1),
                ("batch", Forward, Reverse, 2),
                ("runtime activity", Enzyme.set_runtime_activity(Forward), Enzyme.set_runtime_activity(Reverse), 1),
                ("strong zero", Enzyme.set_strong_zero(Forward), Enzyme.set_strong_zero(Reverse), 1),
            )
            push!(cases, (; group = "modes", name, mode = "forward", T, check = () -> matrix_forward(MATRIX_BASELINE, backend, ArrayT, T; mode = forward, width)))
            push!(cases, (; group = "modes", name, mode = "reverse", T, check = () -> matrix_reverse(MATRIX_BASELINE, backend, ArrayT, T; mode = reverse, width)))
        end
    end

    # A math built-in in a differentiated launch, where the other math cells use
    # `autodiff_deferred` in a kernel
    math = MatrixCell(
        "math built-in in a launch", matrix_launch, matrix_math!, 16,
        T -> (zeros(T, 16), matrix_ramp(T, 16; lo = 0.2, hi = 3.0), sqrt)
    )
    both_modes!("usage", math, last(eltypes))
    return cases
end

# The entry of a table of cells for a case. A key is `(name,)`, `(name, mode)` or
# `(name, mode, T)`, where a shorter one stands for all the cells it is a prefix of.
function matrix_lookup(table, case)
    for key in ((case.name, case.mode, case.T), (case.name, case.mode), (case.name,))
        haskey(table, key) && return table[key]
    end
    return nothing
end

"""
    enzyme_matrix_testsuite(backend, ArrayT; eltypes, broken, skipped)

Test the feature matrix. `broken` and `skipped` map the cells that are known to fail, and
the ones that cannot be run (a crash, or a failure that is not deterministic), to the reason.
"""
function enzyme_matrix_testsuite(
        backend, ArrayT; eltypes = (Float32, Float64),
        broken = Dict{Tuple, String}(), skipped = Dict{Tuple, String}(),
    )
    return matrix_test(matrix_cases(backend, ArrayT, eltypes), broken, skipped)
end

function matrix_test(cases, broken, skipped)
    @testset "$group" for group in unique(case.group for case in cases)
        for case in cases
            case.group == group || continue
            @testset "$(case.name), $(case.mode), $(case.T)" begin
                if matrix_lookup(skipped, case) !== nothing
                    @test_skip case.check() === nothing
                else
                    @test case.check() === nothing broken = (matrix_lookup(broken, case) !== nothing)
                end
            end
        end
    end
    return
end

"""
    enzyme_matrix_status(backend, ArrayT; eltypes, skipped, io)

Run every cell of the feature matrix and print its outcome.
"""
function enzyme_matrix_status(
        backend, ArrayT; eltypes = (Float32, Float64), skipped = Dict{Tuple, String}(), io = stdout,
    )
    return matrix_status(matrix_cases(backend, ArrayT, eltypes), skipped, io)
end

function matrix_status(cases, skipped, io)
    for case in cases
        print(io, case.group, " | ", case.name, " | ", case.mode, " | ", case.T, " | ")
        flush(io)
        outcome = if matrix_lookup(skipped, case) !== nothing
            "skipped"
        else
            try
                something(case.check(), "pass")
            catch err
                "error: " * first(split(sprint(showerror, err), '\n'))
            end
        end
        println(io, outcome)
        flush(io)
    end
    return
end

# The cells that fail on the CPU back end (PoCL). Measured with Enzyme 0.13.222.
const POCL_ENZYME_BROKEN = let broken = Dict{Tuple, String}()
    # The augmented forward pass caches the values of a loop in memory from `malloc` or
    # `realloc`, unless the loop is unrolled
    for name in (
            "loop, large constant trip count", "loop, trip count from an argument",
            "loop, trip count from an array size", "loop, trip count from the index",
            "loop, trip count from data", "while loop",
        )
        broken[(name, "reverse")] = "call to malloc or realloc (#988)"
    end
    # The same for the atomic update, which passes before Julia 1.12
    if VERSION >= v"1.12"
        broken[("atomics", "reverse")] = "call to malloc"
    end
    broken[("@localmem", "reverse")] = "wrong adjoint"
    broken[("RNG",)] = "the launch fails with CL_INVALID_KERNEL_ARGS"
    for name in ("unsafe_indices", "@synchronize with padding work-items", "@synchronize with unsafe_indices")
        broken[(name, "reverse")] = "wrong primal when the workgroups don't cover the ndrange (#584)"
    end
    broken[("integer division that can throw",)] = "call to jl_throw"
    # `--check-bounds=yes`, which `Pkg.test` sets, keeps the bounds check of the tuple
    if Base.JLOptions().check_bounds == 1
        broken[("tuple of arrays, run-time index",)] = "call to jl_throw"
    end
    broken[("Active scalar", "reverse")] = "Active kernel arguments are not supported (#979)"
    broken[("MixedDuplicated", "reverse")] = "MethodError when the MixedDuplicated argument is converted for the back end (#979)"
    broken
end

# The cells that cannot be run on the CPU back end
const POCL_ENZYME_SKIPPED = Dict{Tuple, String}()

# No derivative for the OpenCL math built-ins: EnzymeAD/Enzyme.jl#4132, fixed by
# EnzymeAD/Enzyme#3954 for the functions in `MATRIX_MATH`. Before Julia 1.12, the code that
# Enzyme generates to report the missing derivative fails the LLVM verifier, which aborts
# the process.
let table = VERSION < v"1.12" ? POCL_ENZYME_SKIPPED : POCL_ENZYME_BROKEN
    reason = "no derivative for the math built-in (EnzymeAD/Enzyme.jl#4132)"
    for (name, _, _) in (MATRIX_MATH..., MATRIX_MATH_OTHER...)
        name in ("round", "max", "min", "polynomial") && continue
        table[(name,)] = reason
    end
    table[("math built-in in a launch",)] = reason
end
