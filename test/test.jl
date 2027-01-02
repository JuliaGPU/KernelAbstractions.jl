using KernelAbstractions
using KernelAbstractions.NDIteration
using InteractiveUtils
using LinearAlgebra
using SparseArrays
using Adapt
using StaticArrays

identity(x) = x

struct UnknownAbstractVector <: AbstractVector{Float32}  # issue #588
end

# A user struct opted into `adapt`, as data passed to backends often is.
struct AdaptWrapper{T}
    x::T
end
Adapt.@adapt_structure AdaptWrapper

@eval @kernel function interpolated_module_kernel(a)
    I = @index(Global, Linear)
    a[I] = $(Base).abs(-1)
end

function unittest_testsuite(Backend, backend_str, backend_mod, BackendArrayT; skip_tests = Set{String}())
    @conditional_testset "partition" skip_tests begin
        backend = Backend()
        let kernel = KernelAbstractions.Kernel{typeof(backend), StaticSize{(64,)}, DynamicSize, typeof(identity)}(backend, identity)
            iterspace, dynamic = KernelAbstractions.partition(kernel, (128,), nothing)
            @test length(blocks(iterspace)) == 2
            @test dynamic isa NoDynamicCheck

            iterspace, dynamic = KernelAbstractions.partition(kernel, (129,), nothing)
            @test length(blocks(iterspace)) == 3
            @test dynamic isa DynamicCheck

            iterspace, dynamic = KernelAbstractions.partition(kernel, (129,), (64,))
            @test length(blocks(iterspace)) == 3
            @test dynamic isa DynamicCheck

            @test_throws ErrorException KernelAbstractions.partition(kernel, (129,), (65,))
            @test KernelAbstractions.backend(kernel) == backend
        end
        let kernel = KernelAbstractions.Kernel{typeof(backend), StaticSize{(64,)}, StaticSize{(128,)}, typeof(identity)}(backend, identity)
            iterspace, dynamic = KernelAbstractions.partition(kernel, (128,), nothing)
            @test length(blocks(iterspace)) == 2
            @test dynamic isa NoDynamicCheck

            iterspace, dynamic = KernelAbstractions.partition(kernel, nothing, nothing)
            @test length(blocks(iterspace)) == 2
            @test dynamic isa NoDynamicCheck

            @test_throws ErrorException KernelAbstractions.partition(kernel, (129,), nothing)
            @test KernelAbstractions.backend(kernel) == backend
        end
        let kernel = KernelAbstractions.Kernel{typeof(backend), StaticSize{(64,)}, DynamicSize, typeof(identity)}(backend, identity)
            iterspace, dynamic = KernelAbstractions.partition(kernel, (-63:64,), nothing)
            @test length(blocks(iterspace)) == 2
            @test dynamic isa NoDynamicCheck
            @test offsets(iterspace) == (-64,)
            @test iterspace.mapping isa DynamicOffset

            iterspace, dynamic = KernelAbstractions.partition(kernel, CartesianIndices((0:128,)), (64,))
            @test length(blocks(iterspace)) == 3
            @test dynamic isa DynamicCheck
            @test offsets(iterspace) == (-1,)

            iterspace, dynamic = KernelAbstractions.partition(kernel, 0:127, nothing)
            @test length(blocks(iterspace)) == 2
            @test offsets(iterspace) == (-1,)

            iterspace, dynamic = KernelAbstractions.partition(kernel, (128,), nothing)
            @test iterspace.mapping === nothing

            # a range in place of the workgroup size is taken as its length
            iterspace, dynamic = KernelAbstractions.partition(kernel, (-63:64,), (-63:0,))
            @test length(blocks(iterspace)) == 2
        end
        let kernel = KernelAbstractions.Kernel{typeof(backend), StaticSize{(64,)}, StaticSize{(-63:64,)}, typeof(identity)}(backend, identity)
            iterspace, dynamic = KernelAbstractions.partition(kernel, nothing, nothing)
            @test length(blocks(iterspace)) == 2
            @test dynamic isa NoDynamicCheck
            @test offsets(iterspace) == (-64,)
            @test iterspace.mapping isa StaticOffset

            iterspace, dynamic = KernelAbstractions.partition(kernel, (-63:64,), nothing)
            @test length(blocks(iterspace)) == 2

            @test_throws ErrorException KernelAbstractions.partition(kernel, (128,), nothing)
            @test_throws ErrorException KernelAbstractions.partition(kernel, (-62:65,), nothing)
        end
        let kernel = KernelAbstractions.Kernel{typeof(backend), StaticSize{(64,)}, StaticSize{(128,)}, typeof(identity)}(backend, identity)
            iterspace, dynamic = KernelAbstractions.partition(kernel, (1:128,), nothing)
            @test length(blocks(iterspace)) == 2
            @test iterspace.mapping === nothing
        end
    end

    @kernel function index_linear_global(A)
        I = @index(Global, Linear)
        A[I] = I
    end
    @kernel function index_linear_local(A)
        I = @index(Global, Linear)
        i = @index(Local, Linear)
        A[I] = i
    end
    @kernel function index_linear_group(A)
        I = @index(Global, Linear)
        i = @index(Group, Linear)
        A[I] = i
    end
    @kernel function index_cartesian_global(A)
        I = @index(Global, Cartesian)
        A[I] = I
    end
    @kernel function index_cartesian_local(A)
        I = @index(Global, Cartesian)
        i = @index(Local, Cartesian)
        A[I] = i
    end
    @kernel function index_cartesian_group(A)
        I = @index(Global, Cartesian)
        i = @index(Group, Cartesian)
        A[I] = i
    end

    @conditional_testset "get_backend" skip_tests begin
        backend = Backend()
        backendT = typeof(backend).name.wrapper # To look through CUDABackend{true, false}
        @test backend isa backendT

        unified = KernelAbstractions.supports_unified(backend)
        @test unified isa Bool
        U = allocate(backend, Float32, 5; unified)
        if unified
            @test U[3] isa Float32
        else
            @test_throws ErrorException U[3]
        end

        x = allocate(backend, Float32, 5)
        A = allocate(backend, Float32, 5, 5)
        @test @inferred(KernelAbstractions.get_backend(A)) isa backendT
        @test @inferred(KernelAbstractions.get_backend(view(A, 2:4, 1:3))) isa backendT
        @test @inferred(KernelAbstractions.get_backend(Diagonal(x))) isa backendT
        @test @inferred(KernelAbstractions.get_backend(Tridiagonal(A))) isa backendT
        @test_throws ArgumentError KernelAbstractions.get_backend(UnknownAbstractVector())  # issue #588

        # VERSION >= v"1.11"
        @static if isdefined(Core, :Memory)
            M = Memory{Float32}(undef, 5)
            @test @inferred(KernelAbstractions.get_backend(M)) isa CPU
            @test @inferred(KernelAbstractions.get_backend(view(M, 2:4))) isa CPU
        end
    end

    @conditional_testset "sparse" skip_tests begin
        backend = Backend()
        backendT = typeof(backend).name.wrapper # To look through CUDABackend{true, false}
        @test backend isa backendT

        A = allocate(backend, Float32, 5, 5)
        @test @inferred(KernelAbstractions.get_backend(sparse(A))) isa backendT
    end

    @conditional_testset "StaticArrays" skip_tests begin
        backend = Backend()
        backendT = typeof(backend).name.wrapper # To look through CUDABackend{true, false}
        @test backend isa backendT

        @test KernelAbstractions.get_backend(@MMatrix [1.0]) isa CPU
        @test_throws ArgumentError KernelAbstractions.get_backend(@SMatrix [1.0])

        A = allocate(backend, Float32, 5, 5)
        @test @inferred(KernelAbstractions.get_backend(SizedMatrix{5, 5}(A))) isa backendT
    end

    @conditional_testset "adapt" skip_tests begin
        backend = Backend()
        backendT = typeof(backend).name.wrapper # To look through CUDABackend{true, false}
        x = allocate(backend, Float32, 5)
        @test adapt(CPU(), x) isa Array
        y = adapt(backend, Array{Float32}(undef, 5))
        @test typeof(y) == typeof(x)

        # Data round-trips between the host and the backend.
        host = rand(Float32, 5)
        dev = adapt(backend, host)
        @test KernelAbstractions.get_backend(dev) isa backendT
        @test Array(dev) == host
        @test adapt(CPU(), dev) == host
        @test adapt(backend, dev) === dev

        # Scalars pass through, and Adapt.jl traverses the structure around the arrays.
        @test adapt(backend, 1.0f0) === 1.0f0
        nt = adapt(backend, (a = host, b = 1.0f0))
        @test typeof(nt.a) == typeof(dev)
        @test nt.b === 1.0f0
        @test typeof(adapt(backend, AdaptWrapper(host)).x) == typeof(dev)
        v = adapt(backend, view(host, 2:4))
        @test v isa SubArray
        @test typeof(parent(v)) == typeof(dev)
    end

    # TODO: add test for _group and _local_cartesian
    @conditional_testset "indextest" skip_tests begin
        backend = Backend()
        A = allocate(backend, Int, 16, 16)
        index_linear_global(backend, 8)(A, ndrange = length(A))
        synchronize(backend)
        @test all(Array(A) .== LinearIndices(A))

        # linear index for n > 1 dims
        A = allocate(backend, Int, 40, 40, 40)
        index_linear_global(backend)(A, ndrange = size(A))
        synchronize(backend)
        @test all(Array(A) .== LinearIndices(A))

        A = allocate(backend, Int, 8)
        index_linear_local(backend, 8)(A, ndrange = length(A))
        synchronize(backend)
        @test all(Array(A) .== 1:8)

        A = allocate(backend, Int, 16)
        index_linear_local(backend, 8)(A, ndrange = length(A))
        synchronize(backend)
        @test all(Array(A)[1:8] .== 1:8)
        @test all(Array(A)[9:16] .== 1:8)

        A = allocate(backend, Int, 8, 2)
        index_linear_local(backend, 8)(A, ndrange = length(A))
        synchronize(backend)
        @test all(Array(A)[1:8] .== 1:8)
        @test all(Array(A)[9:16] .== 1:8)

        A = allocate(backend, CartesianIndex{2}, 16, 16)
        index_cartesian_global(backend, 8)(A, ndrange = size(A))
        synchronize(backend)
        @test all(Array(A) .== CartesianIndices(A))

        A = allocate(backend, CartesianIndex{1}, 16, 16)
        index_cartesian_global(backend, 8)(A, ndrange = length(A))
        synchronize(backend)
        @test all(Array(A)[:] .== CartesianIndices((length(A),)))

        # Non-multiplies of the workgroupsize
        A = allocate(backend, Int, 7, 7)
        index_linear_global(backend, 8)(A, ndrange = length(A))
        synchronize(backend)
        @test all(Array(A) .== LinearIndices(A))

        A = allocate(backend, Int, 5)
        index_linear_local(backend, 8)(A, ndrange = length(A))
        synchronize(backend)
        @test all(Array(A) .== 1:5)
    end

    @conditional_testset "2D ndrange with scalar workgroupsize" skip_tests begin
        # A scalar workgroupsize combined with a 2D ndrange pads the first
        # dimension of the iteration space to a multiple of the workgroupsize.
        # The padded work items must be masked, otherwise their linear index
        # reaches past `prod(dims)` (issue #613).
        backend = Backend()
        dims = (33, 32)
        wgsize = 16
        padding = cld(dims[1], wgsize) * wgsize - dims[1]
        A = KernelAbstractions.zeros(backend, Int, prod(dims) + padding)
        index_linear_global(backend, wgsize)(A, ndrange = dims)
        synchronize(backend)
        @test all(Array(A)[1:prod(dims)] .== 1:prod(dims))
        @test all(Array(A)[(prod(dims) + 1):end] .== 0)
    end

    @kernel function constarg(A, @Const(B))
        I = @index(Global)
        @inbounds A[I] = B[I]
    end

    @kernel function constarg2d(A, @Const(B))
        i, j = @index(Global, NTuple)
        @inbounds A[i, j] = B[i, j]
    end

    @conditional_testset "Const" skip_tests begin
        let kernel = constarg(Backend(), 8, (1024,))
            # this is poking at internals
            iterspace = NDRange{1, StaticSize{(128,)}, StaticSize{(8,)}}()
            ctx = KernelAbstractions.mkcontext(kernel, nothing, iterspace)
            AT = BackendArrayT{Float32, 2, 1} # AS 1
            # the launch constifies `@Const` arguments before passing them to the kernel
            CT = Base.promote_op(KernelAbstractions.constify, AT)
            IR = sprint() do io
                backend_mod.code_llvm(
                    io, kernel.f, (typeof(ctx), AT, CT),
                    kernel = true, optimize = true,
                    # the annotation we look for on POCL is metadata, which is only
                    # printed in raw mode
                    raw = backend_str == "CPU",
                )
            end
            if backend_str == "CPU"
                @test occursin("!invariant.load", IR)
            elseif backend_str == "CUDA"
                # how the load is expressed in LLVM IR depends on the CUDA.jl and LLVM
                # versions, so check that it goes through the read-only cache in PTX
                PTX = sprint() do io
                    backend_mod.code_ptx(io, kernel.f, (typeof(ctx), AT, CT), kernel = true)
                end
                @test occursin("ld.global.nc", PTX)
            elseif backend_str == "ROCM"
                @test occursin("addrspace(4)", IR)
            else
                @test_skip false
            end
        end

        # a constified argument must still read back the values it was given,
        # both linearly and as an N-d index
        A = KernelAbstractions.zeros(Backend(), Float32, 1024)
        B = KernelAbstractions.ones(Backend(), Float32, 1024)
        constarg(Backend(), 8)(A, B, ndrange = length(A))
        synchronize(Backend())
        @test all(Array(A) .== 1.0f0)

        A = KernelAbstractions.zeros(Backend(), Float32, 32, 32)
        B = KernelAbstractions.ones(Backend(), Float32, 32, 32)
        constarg2d(Backend(), (8, 8))(A, B, ndrange = size(A))
        synchronize(Backend())
        @test all(Array(A) .== 1.0f0)

        # wrapped arrays are rebuilt around the constified array, and objects whose
        # constructors validate their arguments can be passed too
        host = Float32.(reshape(1:25, 5, 5))
        dev = adapt(Backend(), host)
        args = Any[
            (vec(view(dev, 1:4, 1:4)), vec(view(host, 1:4, 1:4))),
            (reshape(view(dev, 1:4, 1:4), 2, 8), reshape(view(host, 1:4, 1:4), 2, 8)),
            (reshape(view(dev, :, 2:3), 2, 5), reshape(view(host, :, 2:3), 2, 5)),
            (PermutedDimsArray(dev, (2, 1)), PermutedDimsArray(host, (2, 1))),
            (StepRangeLen(0.0f0, 0.5f0, 16), collect(StepRangeLen(0.0f0, 0.5f0, 16))),
        ]
        if KernelAbstractions.supports_float64(Backend())
            # indexing these computes in Float64
            push!(args, (LinRange(0.0f0, 7.5f0, 16), collect(LinRange(0.0f0, 7.5f0, 16))))
            push!(args, (range(0.0f0, step = 0.1f0, length = 16), collect(range(0.0f0, step = 0.1f0, length = 16))))
        end
        for (B, ref) in args
            A = KernelAbstractions.zeros(Backend(), Float32, size(B))
            if ndims(B) == 1
                constarg(Backend(), 8)(A, B, ndrange = size(A))
            else
                constarg2d(Backend(), (4, 4))(A, B, ndrange = size(A))
            end
            synchronize(Backend())
            @test Array(A) == ref
        end
    end

    @kernel function kernel_val!(a, ::Val{m}) where {m}
        I = @index(Global)
        @inbounds a[I] = m
    end

    A = KernelAbstractions.zeros(Backend(), Int64, 1024)
    kernel_val!(Backend())(A, Val(3), ndrange = size(A))
    synchronize(Backend())
    @test all((a) -> a == 3, Array(A))

    @kernel function kernel_empty()
        nothing
    end

    @conditional_testset "CPU synchronization" skip_tests begin
        kernel_empty(CPU(), 1)(ndrange = 1)
        synchronize(CPU())
    end

    @conditional_testset "Zero iteration space $Backend" skip_tests begin
        kernel_empty(Backend(), 1)(ndrange = 1)
        kernel_empty(Backend(), 1)(ndrange = 0)
        synchronize(Backend())

        kernel_empty(Backend(), 1)(ndrange = 0)
        synchronize(Backend())
    end

    @conditional_testset "fallback test: callable types" skip_tests begin
        @eval begin
            function f end
            @kernel function (a::typeof(f))(x, ::Val{m}) where {m}
                I = @index(Global)
                @inbounds x[I] = m
            end
            @kernel function (a::typeof(f))(x, ::Val{1})
                I = @index(Global)
                @inbounds x[I] = 1
            end
            x = [1, 2, 3]
            env = f(CPU())(x, Val(4); ndrange = length(x))
            synchronize(CPU())
            @test x == [4, 4, 4]

            x = [1, 2, 3]
            env = f(CPU())(x, Val(1); ndrange = length(x))
            synchronize(CPU())
            @test x == [1, 1, 1]
        end
    end

    @conditional_testset "priority" skip_tests begin
        KernelAbstractions.priority!(Backend(), :normal)
        KernelAbstractions.priority!(Backend(), :high)
        KernelAbstractions.priority!(Backend(), :low)

        @test_throws ErrorException KernelAbstractions.priority!(Backend(), :default)
    end

    function f(KernelAbstractions.@context, a)
        I = @index(Global, Linear)
        a[I] = 1
        return
    end
    @kernel cpu = false function context_kernel(a)
        f(KernelAbstractions.@context, a)
    end

    @testset "No CPU kernel" begin
        A = KernelAbstractions.zeros(Backend(), Int64, 1024)
        context_kernel(Backend())(A, ndrange = size(A))
        synchronize(Backend())
        @test all((a) -> a == 1, Array(A))
    end

    @testset "Module interpolated into a kernel" begin
        A = KernelAbstractions.zeros(Backend(), Int64, 1024)
        interpolated_module_kernel(Backend())(A, ndrange = size(A))
        synchronize(Backend())
        @test all((a) -> a == 1, Array(A))
    end

    @testset "functional" begin
        @test KernelAbstractions.functional(Backend()) isa Union{Missing, Bool}
    end

    @testset "empty arrays" begin
        backend = Backend()
        @test size(allocate(backend, Float32, 0)) == (0,)
        @test size(allocate(backend, Float32, 3, 0)) == (3, 0)
        @test size(allocate(backend, Float32, 0, 9)) == (0, 9)
        @test size(KernelAbstractions.zeros(backend, Float32, 0)) == (0,)
        @test size(KernelAbstractions.zeros(backend, Float32, 3, 0)) == (3, 0)
        @test size(KernelAbstractions.zeros(backend, Float32, 0, 9)) == (0, 9)
    end

    @testset "Malformed allocations" begin
        backend = Backend()
        @test_throws MethodError KernelAbstractions.zeros(backend, 2, 2)
        @test_throws MethodError KernelAbstractions.ones(backend, 2, 2)
        @test_throws MethodError KernelAbstractions.allocate(backend, 2, 2)
    end

    @kernel cpu = false function gpu_return_kernel!(x)
        i = @index(Global)
        if i ≤ (length(x) ÷ 2)
            x[i] = 1
            return
        end
    end
    @testset "GPU kernel return statement" begin
        A = KernelAbstractions.zeros(Backend(), Int64, 1024)
        gpu_return_kernel!(Backend())(A; ndrange = length(A))
        synchronize(Backend())
        Ah = Array(A)
        @test all(a -> a == 1, @view(Ah[1:(length(A) ÷ 2)]))
        @test all(a -> a == 0, @view(Ah[(length(A) ÷ 2 + 1):end]))
    end

    @testset "`@kernel` as a closure" begin
        function foo()
            @kernel function kernel(A)
                i = @index(Global)
                A[i] = 1
            end
            return kernel
        end
        ftypes = fieldtypes(typeof(foo()))
        @test !any(T -> T <: Core.Box, ftypes)
        @test all(ftypes) do T
            !any(T -> T <: Core.Box, fieldtypes(T))
        end
    end

    # from https://github.com/JuliaGPU/KernelAbstractions.jl/issues/652
    @kernel function unaliased_accumulate!(output, input, n)
        i, j = @index(Global, NTuple)

        for k in j:n
            output[i, j] += input[i, k]
        end
    end

    @kernel function unaliased_accumulate_local!(output, input, n)
        i, j = @index(Global, NTuple)

        # Use local accumulator
        sum_val = zero(eltype(output))
        for k in j:n
            sum_val += input[i, k]
        end
        output[i, j] = sum_val
    end

    @testset "unaliased accumulate" begin
        backend = Backend()
        N = 8
        M = 5

        input = Float32[i + k for i in 1:M, k in 1:N]

        reference = zeros(Float32, M, N)
        for i in 1:M
            for j in 1:N
                for k in j:N
                    reference[i, j] += input[i, k]
                end
            end
        end

        # Allocate device arrays
        input = adapt(backend, input)
        output = KernelAbstractions.zeros(backend, Float32, M, N)

        # Perform accumulation
        unaliased_accumulate!(backend)(output, input, N; ndrange = size(output))
        @test adapt(Array, output) == reference

        fill!(output, 0)
        unaliased_accumulate_local!(backend)(output, input, N; ndrange = size(output))
        @test adapt(Array, output) == reference
    end

    # from https://github.com/JuliaGPU/KernelAbstractions.jl/issues/760
    @kernel function ifelse_pick!(out, x, y, flag)
        i = @index(Global, Linear)
        @inbounds out[i] = ifelse(flag[i], x[i], y[i])
    end

    @testset "ifelse on aggregate types" begin
        backend = Backend()
        eltypes = [ComplexF32]
        KernelAbstractions.supports_float64(backend) && push!(eltypes, ComplexF64)
        @testset "$T" for T in eltypes
            n = 8
            x = rand(T, n)
            y = rand(T, n)
            flag = rand(Bool, n)
            dx = adapt(backend, x)
            dy = adapt(backend, y)
            dflag = adapt(backend, flag)
            out = KernelAbstractions.zeros(backend, T, n)
            ifelse_pick!(backend, 4)(out, dx, dy, dflag; ndrange = n)
            synchronize(backend)
            @test Array(out) == ifelse.(flag, x, y)
        end
    end

    # https://github.com/JuliaGPU/KernelAbstractions.jl/issues/855
    @kernel function index_only!(A)
        i = @index(Global, Linear)
        A[i] = @index(Group, Linear)
    end

    @kernel function index_reordered!(A)
        i = @index(Global, Linear)
        A[i] = -1
        A[i] = @index(Group, Linear)
    end

    @kernel function index_nested!(A)
        i = @index(Global, Linear)
        A[i] = 2 * @index(Group, Linear)
    end

    @kernel function index_sync!(A, B)
        i = @index(Global, Linear)
        A[i] = @index(Local, Linear)
        @synchronize
        B[i] = A[i] + @index(Group, Linear)
    end

    @testset "`@index` on the right-hand side of a non-variable assignment (#855)" begin
        backend = Backend()
        expected = [1, 1, 1, 1, 2, 2, 2, 2]

        A = KernelAbstractions.zeros(backend, Int, 8)
        index_only!(backend, 4)(A; ndrange = 8)
        synchronize(backend)
        @test adapt(Array, A) == expected

        A = KernelAbstractions.zeros(backend, Int, 8)
        index_reordered!(backend, 4)(A; ndrange = 8)
        synchronize(backend)
        @test adapt(Array, A) == expected

        A = KernelAbstractions.zeros(backend, Int, 8)
        index_nested!(backend, 4)(A; ndrange = 8)
        synchronize(backend)
        @test adapt(Array, A) == 2 .* expected

        A = KernelAbstractions.zeros(backend, Int, 8)
        B = KernelAbstractions.zeros(backend, Int, 8)
        index_sync!(backend, 4)(A, B; ndrange = 8)
        synchronize(backend)
        @test adapt(Array, A) == [1, 2, 3, 4, 1, 2, 3, 4]
        @test adapt(Array, B) == [2, 3, 4, 5, 3, 4, 5, 6]
    end

    # https://github.com/JuliaGPU/KernelAbstractions.jl/issues/916
    @kernel function mul_with_overflow!(prod, overflow, @Const(a), @Const(b))
        i = @index(Global, Linear)
        @inbounds prod[i], overflow[i] = Base.mul_with_overflow(a[i], b[i])
    end

    @kernel function checked_mul!(c, @Const(a), @Const(b))
        i = @index(Global, Linear)
        @inbounds c[i] = Base.checked_mul(a[i], b[i])
    end

    @kernel function rational_muladd!(c, @Const(a), @Const(b))
        i = @index(Global, Linear)
        @inbounds c[i] = a[i] * b[i] + a[i]
    end

    @conditional_testset "multiplication with overflow" skip_tests begin
        backend = Backend()
        @testset "$T" for T in (Int32, Int64, UInt32, UInt64)
            m = typemax(T)
            half = m ÷ T(2) + one(T)
            pairs = Tuple{T, T}[(0, m), (2, 3), (half, 2), (m, m)]
            if T <: Signed
                append!(pairs, [(-1, 1), (-2, 3), (-half, 2), (-half, -2), (typemin(T), -1)])
            end
            a, b = first.(pairs), last.(pairs)
            expected = Base.mul_with_overflow.(a, b)

            prod = KernelAbstractions.zeros(backend, T, length(pairs))
            overflow = KernelAbstractions.zeros(backend, Bool, length(pairs))
            mul_with_overflow!(backend)(prod, overflow, adapt(backend, a), adapt(backend, b); ndrange = length(pairs))
            synchronize(backend)
            @test adapt(Array, prod) == first.(expected)
            @test adapt(Array, overflow) == last.(expected)

            fits = .!last.(expected)
            c = KernelAbstractions.zeros(backend, T, count(fits))
            checked_mul!(backend)(c, adapt(backend, a[fits]), adapt(backend, b[fits]); ndrange = count(fits))
            synchronize(backend)
            @test adapt(Array, c) == a[fits] .* b[fits]
        end

        # On Julia 1.10, `Rational` arithmetic only compiles on back ends that override
        # `Base.__throw_rational_argerror_typemin`, e.g. by stacking GPUToolbox's
        # `throw_overrides` like the CPU back end does.
        if VERSION >= v"1.11" || backend isa CPU
            a = [1 // 2, -3 // 4, 5 // 6]
            b = [2 // 3, 4 // 5, -6 // 7]
            c = KernelAbstractions.zeros(backend, Rational{Int}, length(a))
            rational_muladd!(backend)(c, adapt(backend, a), adapt(backend, b); ndrange = length(a))
            synchronize(backend)
            @test adapt(Array, c) == a .* b .+ a
        end
    end

    return
end
