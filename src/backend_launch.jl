###
# Launching `@kernel` kernels on a KernelInterface backend
#
# Every backend implementing KernelInterface launches `@kernel` kernels with the methods
# below. Backends customize them through the hooks documented in `implementations.md`
# (`compiler_options`, and KernelInterface's `launch_configuration`) instead of
# reimplementing the launch.
###

"""
    mkcontext(kernel::Kernel, ndrange, iterspace, [launch]; subgroups = nothing)

The hidden context argument for launching `kernel` over `ndrange`, partitioned as
`iterspace`, with the launch configuration `launch` (see [`select_launch`](@ref)) and the
backend's sub-group capabilities `subgroups` (see [`kernel_subgroups`](@ref)).
"""
mkcontext(kernel::Kernel, _ndrange, iterspace) =
    CompilerMetadata{ndrange(kernel), DynamicCheck}(_ndrange, iterspace)
mkcontext(kernel::Kernel, _ndrange, iterspace, launch; subgroups = nothing) =
    CompilerMetadata{ndrange(kernel), DynamicCheck}(_ndrange, iterspace; launch, subgroups)

"""
    kernel_subgroups(kernel::Kernel)

The sub-group capabilities of the backend of `kernel` that its work-group collectives can
use, a [`SubgroupCapabilities`](@ref), or `nothing` if the backend has none, or if the kernel
doesn't use collectives (which doesn't depend on the backend, so that launching other
kernels doesn't query it).
"""
kernel_subgroups(kernel::Kernel) =
    uses_collectives(kernel.f) ? subgroup_capabilities(backend(kernel)) : nothing
mkcontext(kernel::Kernel, I, _ndrange, iterspace, ::Dynamic) where {Dynamic} =
    CompilerMetadata{ndrange(kernel), Dynamic}(I, _ndrange, iterspace)

"""
    launch_config(kernel::Kernel, ndrange, workgroupsize)

Normalize the launch arguments of `kernel`, and partition the `ndrange`. Returns the
`ndrange` (`nothing` if it's static), the `workgroupsize` (`nothing` if it will be tuned),
the iteration space and whether it needs bounds checks. If the workgroup size will be
tuned, the iteration space is preliminary: it uses the extents of the `ndrange` as the
workgroup size.
"""
function launch_config(kernel::Kernel, _ndrange, _workgroupsize)
    if _ndrange isa Integer
        _ndrange = (_ndrange,)
    end
    if _workgroupsize isa Integer
        _workgroupsize = (_workgroupsize,)
    end

    iterspace, dynamic = if workgroupsize(kernel) <: DynamicSize && _workgroupsize === nothing
        # use the extents of the ndrange as preliminary workgroupsize for autotuning
        partition(kernel, _ndrange, extents(something(_ndrange, static_ndrange(kernel))))
    else
        # this also checks that a given ndrange agrees with a static one
        partition(kernel, _ndrange, _workgroupsize)
    end
    if ndrange(kernel) <: StaticSize
        _ndrange = nothing
    end

    return _ndrange, _workgroupsize, iterspace, dynamic
end

"""
    compiler_options(kernel::Kernel)::NamedTuple

Backend-specific compiler options for compiling `kernel` with
[`KI.kernel_function`](@ref KernelInterface.kernel_function), e.g. a hint derived from its
static workgroup size (CUDA.jl passes `maxthreads`). Backends **may** implement this for
their backend type; the default is no options.
"""
compiler_options(::Kernel) = (;)

# `compile(args...)` with the options `kernel` is compiled with: the backend's, and those the
# kernel was constructed with, which backends can't drop by implementing `compiler_options`.
@inline function with_kernel_options(compile::C, kernel::Kernel, args...) where {C}
    return compile(args...; compiler_options(kernel)..., kernel.options...)
end

static_ndrange(kernel::Kernel) = ndrange(kernel) <: StaticSize ? get(ndrange(kernel)) : nothing

# the product of `dims`, saturated at `typemax(Int)`
function saturated_prod(dims::Dims)
    n = 1
    for d in dims
        n, overflow = Base.mul_with_overflow(n, d)
        overflow && return typemax(Int)
    end
    return n
end

argconvert(kernel::Kernel{<:KI.Backend}, arg) = KI.argconvert(backend(kernel), arg)

# The arguments are passed on as a tuple: Julia doesn't turn a splat of more than 32
# elements into a direct call, and a method with both varargs and keyword arguments splats
# them into its body. So the keyword method is defined explicitly, as Base does for
# `invokelatest`.
(obj::Kernel{<:KI.Backend})(args::Vararg{Any, N}) where {N} = launch_tuple(obj, args)
Core.kwcall(kwargs::NamedTuple, obj::Kernel{<:KI.Backend}, args::Vararg{Any, N}) where {N} =
    launch_tuple(obj, args; kwargs...)

# strip singleton functions (like those of `@kernel`) to share launch code across kernels
# with the same backend and static sizes. hooks can't dispatch on such a function's type;
# callables with state keep theirs (see `test/launch.jl`).
@inline sizes_only(obj::Kernel{B, WS, ND, F}) where {B, WS, ND, F} =
    Base.issingletontype(F) ? similar(obj, nothing) : obj

function launch_tuple(obj::Kernel, args::Tuple; ndrange = nothing, workgroupsize = nothing)
    given = (ndrange, workgroupsize)
    skip, ndrange, workgroupsize, iterspace = launch_setup(sizes_only(obj), ndrange, workgroupsize)
    if skip
        # nothing to launch for an empty ndrange, and normally nothing to compile either.
        # a precompile workload however launches kernels to cache them for later launches,
        # which don't have to be empty (hidden from inference, see below)
        generating_output() && Base.inferencebarrier(compile_skipped)(obj, args, given...)
        return nothing
    end

    # launch on an N-d grid, computing indices in a narrow type, if possible. this doesn't
    # depend on the tuned workgroup size, so the context (and thus the kernel) doesn't either.
    # (not done by `launch_setup`: the launch mode isn't inferred concretely, so returning
    # it would box the result)
    launch = @noinline select_launch(sizes_only(obj), workgroupsize, iterspace)
    T = narrow_index_type(backend(obj))
    if launch === NDLaunch{T}()
        # the common case, specialized statically
        launch_kernel(obj, NDLaunch{T}(), ndrange, workgroupsize, iterspace, args)
    else
        # the other modes are rare: hide the callee from inference, so that it doesn't
        # analyze the whole launch chain for each of them when compiling every kernel
        Base.inferencebarrier(launch_kernel)(obj, launch, ndrange, workgroupsize, iterspace, args)
    end
    return nothing
end

"""
    KernelAbstractions.compile(kernel, args...; ndrange = nothing, workgroupsize = nothing)

Compile `kernel` for a launch with the arguments `args`, without launching it. A later
launch with arguments of the same types, e.g. `kernel(args...; ndrange)`, uses the compiled
kernel. The keyword arguments are those of the launch. Only the types of `args` matter, and
the `ndrange` may be empty: a compiled kernel doesn't depend on the extents of the `ndrange`
(unless the kernel has a static one), as long as the iteration space fits the launch grid
of the backend (see [`select_launch`](@ref)).

This is for kernels that a precompile workload can't launch, e.g. because launching them
has side effects, or because the workload has no data for them. Whether the compiled
kernel ends up in a package image is up to the backend.

A launch with an empty `ndrange` doesn't run or compile anything, except while Julia
generates a package image (or a system image), where it compiles the kernel as this
function does. So a precompile workload also covers the kernels whose `ndrange` happens to
be empty in the workload. A kernel that fails to compile there is reported with a warning.

!!! note
    On the CPU backend, a launch runs a kernel without bounds checks if its workgroups
    cover the `ndrange` exactly. This function compiles the variant that a launch over
    `ndrange` uses, and both variants if the `ndrange` is empty.
"""
function compile(
        obj::Kernel{<:KI.Backend}, args::Vararg{Any, N};
        ndrange = nothing, workgroupsize = nothing
    ) where {N}
    compile_tuple(obj, args, ndrange, workgroupsize)
    return nothing
end

# the part of `launch_tuple` and `launch_kernel` up to the compiled kernel
@noinline function compile_tuple(obj::Kernel, args::Tuple, ndrange, _workgroupsize)
    empty, ndrange, _workgroupsize, iterspace = launch_setup(sizes_only(obj), ndrange, _workgroupsize)
    launch = select_launch(sizes_only(obj), _workgroupsize, iterspace)
    b = backend(obj)
    ctx = mkcontext(obj, ndrange, iterspace, launch; subgroups = kernel_subgroups(obj))
    _, tt = prepare_arguments(b, obj.f, ctx, args)
    if !skip_bounds_check(b)
        KI.kernel_function(b, obj.f, tt; compiler_options(obj)...)
    elseif empty
        # which variant a launch uses depends on the extents of its ndrange
        kernel_function_as(b, obj.f, tt, tt; compiler_options(obj)...)
        kernel_function_as(b, obj.f, without_bounds_check(tt), tt; compiler_options(obj)...)
    else
        tuned = workgroupsize(obj) <: DynamicSize && _workgroupsize === nothing
        range = something(ndrange, static_ndrange(obj))
        unchecked, _, _ = expect_coverage(b, launch, range, iterspace, tuned)
        compiled_tt = unchecked ? without_bounds_check(tt) : tt
        kernel_function_as(b, obj.f, compiled_tt, tt; compiler_options(obj)...)
    end
    return nothing
end

# whether Julia generates a package image or a system image, i.e. whether the code that
# runs is (part of) a precompile workload
generating_output() = ccall(:jl_generating_output, Cint, ()) == 1

# compile a kernel whose launch was skipped. this only saves a compilation later: a kernel
# that fails to compile doesn't fail the launch, which doesn't run it
@noinline function compile_skipped(obj::Kernel, args::Tuple, ndrange, workgroupsize)
    try
        compile_tuple(obj, args, ndrange, workgroupsize)
    catch err
        @warn "Failed to compile a kernel launched with an empty ndrange during precompilation" kernel = obj.f exception = (err, catch_backtrace())
    end
    return nothing
end

# The parts of the launch that don't depend on the arguments are kept out of
# `launch_tuple` and `launch_kernel`, which are compiled for every kernel.

# normalize the launch arguments, and tell whether there is nothing to launch. (returning
# `nothing` instead would box the result when the iteration space holds an array)
@noinline function launch_setup(obj::Kernel, ndrange, workgroupsize)
    ndrange, workgroupsize, iterspace, dynamic = launch_config(obj, ndrange, workgroupsize)
    skip = any(iszero, size(blocks(iterspace)))
    return skip, ndrange, workgroupsize, iterspace
end

function launch_kernel(obj::Kernel, launch, ndrange, _workgroupsize, iterspace, args::Tuple)
    # a constant `nothing` for kernels without collectives; for kernels with, the call below
    # is a function barrier that makes the rest of the launch type stable
    subgroups = kernel_subgroups(obj)
    launch_kernel(obj, launch, subgroups, ndrange, _workgroupsize, iterspace, args, false)
    return nothing
end

function launch_kernel(
        obj::Kernel, launch, subgroups, ndrange, _workgroupsize, iterspace, args::Tuple,
        checked::Bool
    )
    b = backend(obj)

    # this might not be the final context, since we may tune the workgroupsize
    ctx = mkcontext(obj, ndrange, iterspace, launch; subgroups)
    kernel_args, tt = prepare_arguments(b, obj.f, ctx, args)

    # on PoCL, a launch without a partial workgroup runs a kernel without the bounds check,
    # which keeps PoCL's loop over the work-items free of control flow, and thus
    # vectorizable without masking (or at all, on targets without masked memory accesses).
    # elsewhere, the check is cheap and a second kernel would cost compile time. to only
    # compile the kernel that the launch needs, a tuned workgroup size is predicted from the
    # device's limits. the unchecked kernel is launched with the context of the checked one,
    # which only differs in its type, so that the code launching or looking up either is
    # compiled once.
    tuned = workgroupsize(obj) <: DynamicSize && _workgroupsize === nothing
    range = something(ndrange, static_ndrange(obj))
    # predicted workgroup size (`expected`) and per-dimension sizes (`predicted`)
    unchecked, expected, predicted = if !checked && skip_bounds_check(b)
        expect_coverage(b, launch, range, iterspace, tuned)
    else
        false, 0, size(workitems(iterspace))
    end
    kernel = if skip_bounds_check(b)
        # hide the check type from inference, so that the lookup compiles once for both
        compiled_tt = Base.compilerbarrier(:type, unchecked ? without_bounds_check(tt) : tt)::Type
        with_kernel_options(kernel_function_as, obj, b, obj.f, compiled_tt, tt)
    else
        # infer the kernel's type, avoiding dynamic dispatch in the rest of the launch
        with_kernel_options(KI.kernel_function, obj, b, obj.f, tt)
    end

    # tune the workgroup size, keeping the context type (and thus the kernel) the same
    threads = if !tuned
        nothing
    elseif expected > 0 && tunes_as_expected(kernel)
        expected
    else
        KI.launch_configuration(kernel; nitems = saturated_prod(extents(range))).workgroupsize
    end
    ctx, groups, items = launch_geometry(sizes_only(obj), launch, subgroups, ndrange, iterspace, ctx, threads)

    # partial workgroups need bounds checks. if kernel-specific tuning adds them unexpectedly,
    # relaunch checked; otherwise, split-capable backends can run full workgroups unchecked.
    # reuse coverage only if workgroup sizes match the prediction; custom `partition` may
    # change them.
    if !checked && skip_bounds_check(b) && bounded(range, iterspace) &&
            !(size(workitems(__iterspace(ctx))) == predicted ? unchecked : covers(range, ctx))
        unchecked &&
            return launch_kernel(obj, launch, subgroups, ndrange, _workgroupsize, iterspace, args, true)
        extent = split_extent(size(cartesian(range)), items)
        if extent !== nothing && split_launch(b, launch, kernel)
            full_tt = Base.compilerbarrier(:type, without_bounds_check(tt))::Type
            full = with_kernel_options(kernel_function_as, obj, b, obj.f, full_tt, tt)
            if prod(items) <= KI.max_work_group_size(full)
                launch_split(full, kernel, extent, groups, items, prepend(ctx, kernel_args))
                return nothing
            end
        end
    end

    KI.check_work_group_size(kernel, items)
    KI.launch(kernel, groups, items, prepend(ctx, kernel_args))
    return nothing
end

# whether launches of `@kernel` kernels on `backend` skip the bounds check when the
# workgroups cover the ndrange exactly, compiling a separate kernel for those launches.
# those backends implement `kernel_function_as` and `expected_workgroupsize`.
skip_bounds_check(backend) = backend isa POCL.POCLBackend

"""
    kernel_function_as(backend, f, compiled_tt, tt; kwargs...)

`KI.kernel_function(backend, f, compiled_tt; kwargs...)`, as a kernel that is launched with
arguments of the types `tt`, which only differ from `compiled_tt` in the type parameters of
the context. Backends for which `skip_bounds_check` holds implement it, without
specializing on `compiled_tt`.
"""
function kernel_function_as end

"""
    split_launch(backend, launch, checked)::Bool

Whether to run full workgroups unchecked and partial ones with `checked`, using
[`launch_split`](@ref). A backend may decline early launches to avoid compiling an unchecked
variant for kernels used only once. Only called if `skip_bounds_check(backend)`.
"""
split_launch(backend, launch, checked) = false

# map `dims` to the launch grid, or return `nothing` if partial workgroups aren't confined
# to its edges. beyond 3 dimensions, `nd_grid` folds later dimensions into the third,
# placing partial third-dimension workgroups inside the grid.
function split_extent(dims::Dims{N}, items::Dims{3}) where {N}
    N > 3 && dims[3] % items[3] != 0 && return nothing
    return KI.pad3(nd_grid(dims))
end

"""
    launch_split(kernel, checked, extent, groups, items, args)

Run `groups` workgroups of `items` work-items as one launch. Workgroups entirely within
`extent` (the ndrange mapped by `split_extent`) use the unchecked `kernel`; the rest use
`checked`. Both take `args` with the same layout (see `kernel_function_as`). A backend may
fall back to `checked` for every workgroup. Only called if [`split_launch`](@ref) returned
`true`.
"""
function launch_split end

"""
    expected_workgroupsize(backend, nitems)

The workgroup size that `KI.launch_configuration` normally tunes for a launch of `nitems`
work-items, computed without a kernel. Only called if `skip_bounds_check(backend)`.
"""
function expected_workgroupsize end

"""
    tunes_as_expected(kernel)::Bool

Whether [`expected_workgroupsize`](@ref) predicts the size from `KI.launch_configuration`,
so tuning can be skipped (e.g. when kernel and device limits match).
Only called if `skip_bounds_check(backend)`.
"""
tunes_as_expected(kernel) = false

# the argument types `tt` of a launch, with `NoDynamicCheck` in the type of the context
# (which `argconvert` doesn't change) instead of `DynamicCheck`. computed from the types, as
# constructing the context takes more host code to compile for every kernel.
@generated function without_bounds_check(::Type{TT}) where {TT <: Tuple}
    C = TT.parameters[1]
    @assert C <: CompilerMetadata && C.parameters[2] === DynamicCheck
    params = Any[C.parameters...]
    params[2] = NoDynamicCheck
    return :($(Tuple{CompilerMetadata{params...}, TT.parameters[2:end]...}))
end

# whether the work-items of `iterspace` that are outside of the `range` (the ndrange) are
# those of partial workgroups: the iteration space is one that `partition` creates (a custom
# one may map work-items outside of the ndrange), over `CartesianIndices`
bounded(range, iterspace) = builtin(iterspace) && cartesian(range) isa CartesianIndices

# whether workgroups of `items` work-items, partitioning the `range`, which is `bounded`,
# cover it exactly
covers(range, items::Dims) =
    all(map((n, i) -> iszero(NDIteration.fldmod_extent(n, i)[2]), size(cartesian(range)), items))
# (kept out of `launch_kernel`, which is compiled for every kernel)
@noinline covers(range, ctx::CompilerMetadata) = covers(range, size(workitems(__iterspace(ctx))))

# whether the workgroups of a launch over `range`, partitioned as `iterspace` or with a
# `tuned` size, should cover it exactly (see `bounded` and `covers`), plus the predicted
# tuned size (0 if not `tuned`) and per-dimension workgroup sizes
@noinline function expect_coverage(b, launch, range, iterspace, tuned::Bool)
    expected = tuned ? expected_workgroupsize(b, saturated_prod(extents(range))) : 0
    bounded(range, iterspace) || return false, expected, size(workitems(iterspace))
    items = tuned ? launch_workgroupsize(b, launch, expected, range) : size(workitems(iterspace))
    return covers(range, items), expected, items
end

# the context and launch geometry, re-partitioned for the tuned workgroup size `threads`
@noinline function launch_geometry(
        obj::Kernel, launch, subgroups, ndrange, iterspace, ctx, threads
    )
    if threads !== nothing
        range = something(ndrange, static_ndrange(obj))
        iterspace, _ = partition(obj, ndrange, launch_workgroupsize(backend(obj), launch, threads, range))
        ctx = mkcontext(obj, ndrange, iterspace, launch; subgroups)
    end

    # the geometry is valid by construction, except for the kernel's limits
    groups = size(blocks(iterspace))
    items = size(workitems(iterspace))
    if launch isa NDLaunch
        groups, items = KI.pad3(nd_grid(groups)), KI.pad3(nd_grid(items))
    else
        groups, items = (prod(groups), 1, 1), (prod(items), 1, 1)
    end
    return ctx, groups, items
end

# The helpers below avoid splatting the arguments, and `map`, which isn't type stable for 32
# or more elements.

# Wrap the arguments the kernel marks `@Const` in a `ConstArg`, and return them together
# with the types of the converted arguments, which the kernel is compiled for. Converting a
# `ConstArg` constifies the converted argument, so each argument only needs to be converted
# once, to find the kernel method's `@Const` mask and to compute its type.
@inline @generated function prepare_arguments(backend, f, ctx, args::Tuple)
    n = fieldcount(args)
    converted = [Symbol(:arg, i) for i in 1:n]
    conversions = (:($(converted[i]) = KI.argconvert(backend, args[$i])) for i in 1:n)
    return KI.inline_body(
        quote
            converted_ctx = KI.argconvert(backend, ctx)
            $(conversions...)
            mask = f(ConstArgs(), $(converted...))
            return mark_constargs(mask, args),
                argument_types(mask, converted_ctx, ($(converted...),))
        end
    )
end

# a kernel with varargs can have more arguments than its mask
is_constarg(mask, i) = i <= length(mask) && mask[i]

# no argument is marked, or the generator of a generated kernel failed, which compiling it
# reports
mark_constargs(_, args::Tuple) = args
@inline @generated function mark_constargs(::Val{mask}, args::Tuple) where {mask}
    marked = (is_constarg(mask, i) ? :(ConstArg(args[$i])) : :(args[$i]) for i in 1:fieldcount(args))
    return KI.inline_body(:(($(marked...),)))
end

# `Tuple{map(Core.Typeof, (ctx, args...))...}`, with the `@Const` arguments constified
@inline @generated function argument_types(mask, ctx, args::Tuple)
    marked = mask <: Val ? mask.parameters[1] : ()
    types = (
        is_constarg(marked, i) ? :(Core.Typeof(constify(args[$i]))) : :(Core.Typeof(args[$i]))
            for i in 1:fieldcount(args)
    )
    return KI.inline_body(:(Tuple{Core.Typeof(ctx), $(types...)}))
end

# `(ctx, args...)`
@inline @generated function prepend(ctx, args::Tuple)
    argexprs = (:(args[$i]) for i in 1:fieldcount(args))
    return KI.inline_body(:((ctx, $(argexprs...))))
end
