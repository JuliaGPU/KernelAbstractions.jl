using Test
using Adapt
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

# An array together with scalars. Enzyme passes such an argument to the rule of the launch as
# `MixedDuplicated`: the array has a shadow, and the scalars have adjoints.
struct AffineArray{A, T}
    data::A
    params::AffineParams{T}
end
Adapt.@adapt_structure AffineArray

@kernel function affine_copy!(B, a)
    I = @index(Global, Linear)
    @inbounds B[I] = a.params.scale * a.data[I] + a.params.offset
end

# `a` is a `Ref`, so that it can be `Duplicated`
function affine_copy_caller(B, a, backend)
    kernel = affine_copy!(backend)
    kernel(B, a[], ndrange = size(B))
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

            # Mixed arguments: the shadow of the array, and the sum over the work-items for
            # the scalars, added to the shadow that the caller passed
            A .= (1:1:64)
            dA .= 0
            B = similar(A)
            dB = similar(A)
            dB .= 1
            a = Ref(AffineArray(A, AffineParams{T}(2, 1, 3)))
            da = Ref(AffineArray(dA, AffineParams{T}(0, 10, 0)))

            Enzyme.autodiff(Reverse, affine_copy_caller, Duplicated(B, dB), Duplicated(a, da), Const(backend()))

            @test all(B .≈ (3:2:129))
            @test all(dA .≈ 2)
            @test da[].data === dA
            @test da[].params.scale ≈ sum(1:1:64)
            @test da[].params.offset ≈ 10 + 64
            @test da[].params.n == 0

            # Many work-items accumulate into the adjoints of the scalars concurrently
            C .= 1
            dC .= 0
            D = similar(C)
            dD = similar(C)
            dD .= 1
            c = Ref(AffineArray(C, AffineParams{T}(2, 1, 3)))
            dc = Ref(AffineArray(dC, AffineParams{T}(0, 0, 0)))

            Enzyme.autodiff(Reverse, affine_copy_caller, Duplicated(D, dD), Duplicated(c, dc), Const(backend()))

            @test all(dC .≈ 2)
            @test dc[].params.scale ≈ 2^16
            @test dc[].params.offset ≈ 2^16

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
