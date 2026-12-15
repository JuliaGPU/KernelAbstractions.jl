using Test
using Enzyme
using KernelAbstractions

@kernel function square!(A)
    I = @index(Global, Linear)
    @inbounds A[I] *= A[I]
end

function square_caller(A, backend)
    kernel = square!(backend)
    kernel(A, ndrange = size(A))
    KernelAbstractions.synchronize(backend)
    return
end

# The ndrange is fixed when the kernel is constructed, so the launch does not pass one
function square_static_caller(A, backend)
    kernel = square!(backend, 32, size(A))
    kernel(A)
    KernelAbstractions.synchronize(backend)
    return
end

@kernel function mul!(A, B)
    I = @index(Global, Linear)
    @inbounds A[I] *= B
end

function mul_caller(A, B, backend)
    kernel = mul!(backend)
    kernel(A, B, ndrange = size(A))
    KernelAbstractions.synchronize(backend)
    return
end

struct AffineParams{T}
    scale::T
    offset::T
    n::Int
end

@kernel function affine!(A, p)
    I = @index(Global, Linear)
    @inbounds A[I] = p.scale * A[I] + p.offset
end

function affine_caller(A, p, backend)
    kernel = affine!(backend)
    kernel(A, p, ndrange = size(A))
    KernelAbstractions.synchronize(backend)
    return
end

@kernel function scale_typed!(A, ::Type{T}) where {T}
    I = @index(Global, Linear)
    @inbounds A[I] *= T(2)
end

function scale_typed_caller(A, ::Type{T}, backend) where {T}
    kernel = scale_typed!(backend)
    kernel(A, T, ndrange = size(A))
    KernelAbstractions.synchronize(backend)
    return
end

# `T` is the element type of the arrays, for back ends without `Float64`
function enzyme_testsuite(backend, ArrayT, supports_reverse = true, T = Float64)
    @testset "kernels" begin
        A = ArrayT{T}(undef, 64)
        dA = ArrayT{T}(undef, 64)

        if supports_reverse

            A .= (1:1:64)
            dA .= 1

            Enzyme.autodiff(Reverse, square_caller, Duplicated(A, dA), Const(backend()))
            @test all(dA .≈ (2:2:128))

            A .= (1:1:64)
            dA .= 1

            Enzyme.autodiff(Reverse, square_static_caller, Duplicated(A, dA), Const(backend()))
            @test all(dA .≈ (2:2:128))

            # The adjoint of an active argument is the sum over the work-items
            A .= (1:1:64)
            dA .= 1

            _, dB, _ = Enzyme.autodiff(Reverse, mul_caller, Duplicated(A, dA), Active(T(1.2)), Const(backend()))[1]

            @test dB isa T
            @test dB ≈ sum(1:1:64)
            @test all(dA .≈ T(1.2))

            # Batches: one adjoint per lane
            A .= (1:1:64)
            dA1 = similar(A)
            dA2 = similar(A)
            dA1 .= 1
            dA2 .= 2

            _, dBs, _ = Enzyme.autodiff(Reverse, mul_caller, BatchDuplicated(A, (dA1, dA2)), Active(T(1.2)), Const(backend()))[1]

            @test dBs isa NTuple{2, T}
            @test dBs[1] ≈ sum(1:1:64)
            @test dBs[2] ≈ 2 * sum(1:1:64)
            @test all(dA1 .≈ T(1.2))
            @test all(dA2 .≈ T(2.4))

            # Many work-items accumulate into the adjoint concurrently
            C = ArrayT{T}(undef, 2^16)
            dC = similar(C)
            C .= 1
            dC .= 1

            _, dB, _ = Enzyme.autodiff(Reverse, mul_caller, Duplicated(C, dC), Active(T(1.2)), Const(backend()))[1]
            @test dB ≈ 2^16

            # Structs accumulate field by field, and fields that aren't floats have no adjoint
            A .= (1:1:64)
            dA .= 1

            _, dp, _ = Enzyme.autodiff(Reverse, affine_caller, Duplicated(A, dA), Active(AffineParams{T}(2, 1, 3)), Const(backend()))[1]

            @test dp isa AffineParams{T}
            @test dp.scale ≈ sum(1:1:64)
            @test dp.offset ≈ 64
            @test dp.n == 0
            @test all(dA .≈ 2)

            # The strong zero setting is passed on to the kernel: the adjoint of `A[I] * B`
            # with `B = Inf` and a zero adjoint of the result is `0 * Inf = NaN` without it
            # and zero with it
            A .= 1
            dA .= 0

            Enzyme.autodiff(Reverse, mul_caller, Duplicated(A, dA), Const(T(Inf)), Const(backend()))
            @test all(isnan, dA)

            if isdefined(Enzyme, :set_strong_zero)
                A .= 1
                dA .= 0

                Enzyme.autodiff(Enzyme.set_strong_zero(Reverse), mul_caller, Duplicated(A, dA), Const(T(Inf)), Const(backend()))
                @test all(iszero, dA)
            end
        end

        A .= (1:1:64)
        dA .= 1

        Enzyme.autodiff(Forward, square_caller, Duplicated(A, dA), Const(backend()))
        KernelAbstractions.synchronize(backend())
        @test all(dA .≈ 2:2:128)

        # Type arguments of kernels
        A .= (1:1:64)
        dA .= 1

        Enzyme.autodiff(Forward, scale_typed_caller, Duplicated(A, dA), Const(T), Const(backend()))
        KernelAbstractions.synchronize(backend())
        @test all(dA .≈ 2)
        @test all(A .≈ 2:2:128)

        # The strong zero setting is passed on to the kernel: the tangent of `A[I] * B` with
        # `B = Inf` in direction zero is `0 * Inf = NaN` without it and zero with it
        A .= 1
        dA .= 0

        Enzyme.autodiff(Forward, mul_caller, Duplicated(A, dA), Const(T(Inf)), Const(backend()))
        KernelAbstractions.synchronize(backend())
        @test all(isnan, dA)

        # Strong zero is not available in the Enzyme versions for Julia < 1.10
        if isdefined(Enzyme, :set_strong_zero)
            A .= 1
            dA .= 0

            Enzyme.autodiff(Enzyme.set_strong_zero(Forward), mul_caller, Duplicated(A, dA), Const(T(Inf)), Const(backend()))
            KernelAbstractions.synchronize(backend())
            @test all(iszero, dA)
        end
    end
    return
end

# Loops whose reverse-mode derivative caches a value in every iteration

@kernel function loop_argument!(y, x, N)
    I = @index(Global, Linear)
    s = zero(eltype(y))
    for _ in 1:N
        s = @inbounds s * (1 - x[I]^2) + x[I]
    end
    @inbounds y[I] = s
end

@kernel function loop_while!(y, x)
    I = @index(Global, Linear)
    s = zero(eltype(y))
    while s < 2
        s = @inbounds s * (1 + x[I]^2) + x[I]
    end
    @inbounds y[I] = s
end

function loop_argument_caller(y, x, N, backend)
    kernel = loop_argument!(backend)
    kernel(y, x, N, ndrange = size(y))
    KernelAbstractions.synchronize(backend)
    return
end

function loop_while_caller(y, x, backend)
    kernel = loop_while!(backend)
    kernel(y, x, ndrange = size(y))
    KernelAbstractions.synchronize(backend)
    return
end

function loop_argument_adjoint(x, N)
    s, ds = zero(x), zero(x)
    for _ in 1:N
        ds = ds * (1 - x^2) - 2 * s * x + 1
        s = s * (1 - x^2) + x
    end
    return ds
end

# For back ends where the rule allocates the tape of the kernel before the launch, which
# needs an Enzyme with `set_preallocated_tape`
function enzyme_preallocated_tape_testsuite(backend, ArrayT, T = Float64)
    @testset "preallocated tape" begin
        x = ArrayT{T}(undef, 16)
        dx = ArrayT{T}(undef, 16)
        y = ArrayT{T}(undef, 16)
        dy = ArrayT{T}(undef, 16)
        x0 = collect(range(T(0.3), T(0.9), length = 16))

        # The size of the tape follows the trip count; none is needed without iterations
        @testset "trip count $N" for N in (0, 1, 7, 100)
            copyto!(x, x0)
            fill!(dx, 0)
            fill!(dy, 1)
            Enzyme.autodiff(
                Reverse, loop_argument_caller, Duplicated(y, dy), Duplicated(x, dx),
                Const(N), Const(backend())
            )
            @test Array(dx) ≈ loop_argument_adjoint.(x0, N)
        end

        # The size of the tape has to be known before the launch
        copyto!(x, x0)
        fill!(dx, 0)
        fill!(dy, 1)
        @test_throws "cannot preallocate" Enzyme.autodiff(
            Reverse, loop_while_caller, Duplicated(y, dy), Duplicated(x, dx), Const(backend())
        )
    end
    return
end
