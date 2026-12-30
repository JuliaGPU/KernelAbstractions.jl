module KernelAbstractions

export @kernel
export @Const, @localmem, @private, @uniform, @synchronize
export @index, @groupsize, @ndrange
export @print
export Backend, CPU
export synchronize, get_backend, allocate
export foreach_index

import PrecompileTools

import Atomix: @atomic, @atomicswap, @atomicreplace

using MacroTools
using Adapt

using KernelInterface: KernelInterface, Backend, get_backend, functional, synchronize, versioninfo, supports_unified, supports_float64, supports_atomics, copyto!, allocate, zeros, ones, device, device!, ndevices, priority!, pagelock!, unsafe_free!, record_event, wait_event
import KernelInterface as KI
export KernelInterface

# `GPU` is deprecated in 0.10, and backends now subtype `Backend` directly. Keep the name
# working for code written against 0.9, both `x::GPU` and `struct MyBackend <: GPU`.
Base.@deprecate_binding GPU Backend

"""
    @kernel function f(args) end

Takes a function definition and generates a [`Kernel`](@ref KernelAbstractions.Kernel) constructor from it.
The enclosed function is allowed to contain kernel language constructs.
In order to call it the kernel has first to be specialized on the backend
and then invoked on the arguments.

# Kernel language

- [`@Const`](@ref)
- [`@index`](@ref)
- [`@groupsize`](@ref)
- [`@ndrange`](@ref)
- [`@localmem`](@ref)
- [`@private`](@ref)
- [`@uniform`](@ref)
- [`@synchronize`](@ref)
- [`@print`](@ref)
- [`@groupreduce`](@ref)
- [`@groupscan`](@ref)

# Kernel constructor

After defining a kernel function `f`, call `f(backend[, workgroupsize[, ndrange]])` to obtain a
[`Kernel`](@ref KernelAbstractions.Kernel) specialized for that backend. Workgroup size and `ndrange` can be fixed at
construction time (enabling size-specific compile-time optimizations and fewer runtime checks,
at the cost of recompilation when the sizes change) or supplied at launch:

```julia
f(backend)                    # dynamic workgroup size and ndrange
f(backend, 64)                # static workgroup size of 64
f(backend, 64, 1024)          # static workgroup size and ndrange
f(backend, 64, (128, 128))    # multi-dimensional ndrange
```

# Example

```julia
using KernelAbstractions

@kernel function vecadd(A, @Const(B))
    I = @index(Global)
    @inbounds A[I] += B[I]
end

dev = CPU()
A = ones(1024)
B = rand(1024)
vecadd(dev, 64)(A, B, ndrange=length(A))
synchronize(dev)
```
"""
macro kernel(expr)
    return __kernel(expr, __source__, __module__, #=force_inbounds=# false, #=unsafe_indices=# false, #=generated=# false)
end

"""
    @kernel config function f(args) end

This allows for the following configurations:

1. `cpu={true, false}`: **Deprecated** in KernelAbstractions 0.10; this option is ignored.
2. `inbounds={false, true}`: Enables a forced `@inbounds` macro around the function definition in the case the user is using too many `@inbounds` already in their kernel. Note that this can lead to incorrect results, crashes, etc and is fundamentally unsafe. Be careful!
3. `unsafe_indices={false, true}`: Disables the implicit validation of indices, users must avoid `@index(Global)`.
4. `generated={false, true}`: Turns the kernel into a [generated function](https://docs.julialang.org/en/v1/manual/metaprogramming/#Generated-functions), see *Generated* below.

- [`@context`](@ref)

!!! warning
    This is an experimental feature.

### Generated

With `generated=true` the kernel body is treated as a quoted expression, so `\$` interpolation is
available and `where`-parameters are bound to their values, e.g. to unroll a loop `\$N` times:

```julia
@kernel generated = true function kernel_unroll!(a, ::Val{N}) where {N}
    @unroll \$N for i in 1:5
        @inbounds a[i] = i * \$N
    end
end
```

This is meant for macros that need a literal, such as `@unroll \$N`, `Base.Cartesian.@nexprs \$N`
or `@ntuple \$N`; plain `where`-parameters are compile-time constants in every kernel already.
Configuration parameters must therefore be passed as types (`::Val{N}`) to be usable inside `\$`.
Inside `\$(...)` the argument names refer to the *types* of the arguments, not their values,
as in any generated function, and the body cannot contain closures, comprehensions or
generators (`x -> ...`, `do` blocks, `[f(i) for i in ...]`); use the Cartesian macros above instead.
"""
macro kernel(ex...)
    if length(ex) == 1
        return __kernel(ex[1], __source__, __module__, false, false, false)
    else
        unsafe_indices = false
        force_inbounds = false
        generated = false
        for i in 1:(length(ex) - 1)
            if ex[i] isa Expr && ex[i].head == :(=) &&
                    ex[i].args[1] == :cpu && ex[i].args[2] isa Bool
                #deprecated
            elseif ex[i] isa Expr && ex[i].head == :(=) &&
                    ex[i].args[1] == :inbounds && ex[i].args[2] isa Bool
                force_inbounds = ex[i].args[2]
            elseif ex[i] isa Expr && ex[i].head == :(=) &&
                    ex[i].args[1] == :unsafe_indices && ex[i].args[2] isa Bool
                unsafe_indices = ex[i].args[2]
            elseif ex[i] isa Expr && ex[i].head == :(=) &&
                    ex[i].args[1] == :generated && ex[i].args[2] isa Bool
                generated = ex[i].args[2]
            else
                error(
                    "Configuration should be of form:\n" *
                        "* `cpu=false`\n" *
                        "* `inbounds=true`\n" *
                        "* `unsafe_indices=true`\n" *
                        "* `generated=true`\n" *
                        "got `", ex[i], "`",
                )
            end
        end
        return __kernel(ex[end], __source__, __module__, force_inbounds, unsafe_indices, generated)
    end
end

"""
    @Const(A)

`@Const` is an argument annotiation that asserts that the memory reference
by `A` is both not written to as part of the kernel and that it does not alias
any other memory in the kernel.

The kernel receives such an argument with the backend's read-only array type, so a type
annotation on it has to accept that type, e.g., `@Const(A::AbstractArray{T})`. Which
arguments are read-only is determined by the kernel method the arguments select before
that, so kernel methods should not dispatch on the read-only type.

!!! danger
    Violating those constraints will lead to arbitrary behaviour.

    As an example given a kernel signature `kernel(A, @Const(B))`, you are not
    allowed to call the kernel with `kernel(A, A)` or `kernel(A, view(A, :))`.
"""
macro Const end

###
# Kernel language
# - @localmem
# - @private
# - @uniform
# - @synchronize
# - @index
# - @groupsize
# - @ndrange
###

"""
    groupsize(ctx)

Return the workgroup size as a tuple.
"""
function groupsize end

"""
    ndrange(ctx)

Return the launch `ndrange` as a tuple.
"""
function ndrange end

"""
    @groupsize()

Query the workgroupsize on the backend. This function returns
a tuple corresponding to kernel configuration. In order to get
the total size you can use `prod(@groupsize())`.
"""
macro groupsize()
    return :($groupsize($(esc(:__ctx__))))
end

"""
    @ndrange()

Query the ndrange on the backend. This function returns
a tuple corresponding to kernel configuration.
"""
macro ndrange()
    return :($size($ndrange($(esc(:__ctx__)))))
end

"""
    @localmem T dims

Declare storage that is local to a workgroup.

Like [`@uniform`](@ref), the allocation is also executed by padding work-items that fall
outside of the `ndrange`.
"""
macro localmem(T, dims)
    return :($(KI.localmemory)($(esc(T)), Val($(esc(dims)))))
end

"""
    @private T dims

Declare storage that is private to each work-item. It is preserved across
[`@synchronize`](@ref) statements.

This returns a statically sized `StaticArraysCore.StaticArray` (a
[`KernelAbstractions.PrivateArray`](@ref)) in stack storage, which supports indexing and
in-place operations on non-overlapping regions. Load StaticArrays for static-array arithmetic,
slicing and unrolled whole-array reductions. Without it, these fall back to generic
`AbstractArray` methods: operations that return a new array fail to compile, and reductions
may spill to local memory or fail to compile, depending on the back-end and size.

Assignment shares storage, and each `@private` declaration reuses its storage across loop
iterations. `copy`, `similar` and other operations that allocate are not guaranteed to work,
and neither is assigning between overlapping views of the same array.
"""
macro private(T, dims)
    if dims isa Integer
        dims = (dims,)
    end
    return :($Scratchpad($(esc(:__ctx__)), $(esc(T)), Val($(esc(dims)))))
end

"""
    @private var = expr

Equivalent to [`@uniform`](@ref) `var = expr`. Ordinary variables are already private to
each work-item, and keep their value across [`@synchronize`](@ref) statements.
"""
macro private(expr)
    return esc(expr)
end

"""
    @uniform expr

Evaluate `expr` on every work-item of the workgroup, including padding work-items that
fall outside of the `ndrange`. This only applies to `@uniform` statements at the top level
of the kernel, or directly in control flow that contains a [`@synchronize`](@ref).
Elsewhere, `@uniform` has no effect.

When the `ndrange` is not a multiple of the workgroup size, `@kernel` only runs the
kernel body on work-items inside the `ndrange`. Padding work-items do still need to
reach every [`@synchronize`](@ref), so control flow that contains a `@synchronize`
runs on all work-items. Values used by such control flow, like the bounds of a loop,
must therefore be computed with `@uniform`:

```julia
@kernel function f(A, n)
    i = @index(Global)
    @uniform iterations = 2n
    for j in 1:iterations
        A[i] += j
        @synchronize()
    end
end
```

`@uniform` statements are hoisted to the start of the code between two `@synchronize`
statements. `expr` must be safe to evaluate on padding work-items, so it should not
depend on the work-item's index.
"""
macro uniform(value)
    return esc(value)
end

"""
    @synchronize()

After a `@synchronize` statement all read and writes to global and local memory
from each thread in the workgroup are visible in from all other threads in the
workgroup.

`@synchronize` must be reached by all work-items of a workgroup. To ensure that padding
work-items outside of the `ndrange` reach it too, `@kernel` treats it specially, so it
has to appear directly in the kernel body, and not in a function called by the kernel
(unless the kernel uses `unsafe_indices=true`). Control flow containing it must be
uniform across the workgroup, see [`@uniform`](@ref).
"""
macro synchronize()
    return :($__synchronize())
end

"""
    @synchronize(cond)

After a `@synchronize` statement all read and writes to global and local memory
from each thread in the workgroup are visible in from all other threads in the
workgroup. `cond` is not allowed to have any visible sideffects.

# Platform differences
  - `GPU`: This synchronization will only occur if the `cond` evaluates.
  - `CPU`: This synchronization will always occur.

!!! warning
    This variant of the `@synchronize` macro violates the requirement that `@synchronize` must be encountered
    by all workitems of a work-group executing the kernel or by none at all.
    Since v`0.9.34` this version of the macro is deprecated and lowers to `@synchronize()`
"""
macro synchronize(cond)
    return :($__synchronize())
end

"""
    @context()

Access the hidden context object used by KernelAbstractions.

!!! compat "KernelAbstractions 0.10"
    `@context` is supported on all backends since KernelAbstractions 0.10.

```
function f(@context, a)
    I = @index(Global, Linear)
    a[I]
end

@kernel function my_kernel(a)
    f(@context, a)
end
```
"""
macro context()
    return esc(:(__ctx__))
end

"""
    @print(items...)

This is a unified print statement.

# Platform differences
  - `GPU`: This will reorganize the items to print via `@cuprintf`
  - `CPU`: This will call `print(items...)`
"""
macro print(items...)

    args = Union{Val, Expr, Symbol}[]

    items = [items...]
    while true
        isempty(items) && break

        item = popfirst!(items)

        # handle string interpolation
        if isa(item, Expr) && item.head == :string
            items = vcat(item.args, items)
            continue
        end

        # expose literals to the generator by using Val types
        if isbits(item) # literal numbers, etc
            push!(args, Val(item))
        elseif isa(item, QuoteNode) # literal symbols
            push!(args, Val(item.value))
        elseif isa(item, String) # literal strings need to be interned
            push!(args, Val(Symbol(item)))
        else # actual values that will be passed to printf
            push!(args, item)
        end
    end

    return :($__print($(map(esc, args)...)))
end

"""
    @index

The `@index` macro can be used to give you the index of a workitem within a kernel
function. It supports both the production of a linear index or a cartesian index.
A cartesian index is a general N-dimensional index that is derived from the iteration space.

# Index granularity

  - `Global`: Used to access global memory.
  - `Group`: The index of the `workgroup`.
  - `Local`: The within `workgroup` index.

# Index kind

  - `Linear`: Produces an `Int64` that can be used to linearly index into memory.
  - `Cartesian`: Produces a `CartesianIndex{N}` that can be used to index into memory.
  - `NTuple`: Produces a `NTuple{N}` that can be used to index into memory.

If the index kind is not provided it defaults to `Linear`, this is subject to change.

# Examples

```julia
@index(Global, Linear)
@index(Global, Cartesian)
@index(Local, Cartesian)
@index(Group, Linear)
@index(Local, NTuple)
@index(Global)
```
"""
macro index(locale, args...)
    if !(locale === :Global || locale === :Local || locale === :Group)
        error("@index requires as first argument either :Global, :Local or :Group")
    end

    if length(args) >= 1
        if args[1] === :Cartesian ||
                args[1] === :Linear ||
                args[1] === :NTuple
            indexkind = args[1]
            args = args[2:end]
        else
            indexkind = :Linear
        end
    else
        indexkind = :Linear
    end

    index_function = Symbol(:__index_, locale, :_, indexkind)
    return Expr(:call, GlobalRef(KernelAbstractions, index_function), esc(:__ctx__), map(esc, args)...)
end

###
# Internal kernel functions
###

# The index functions dispatch on the launch configuration of the context (see
# `launch.jl`). A context without one was launched on a 1-D grid, and is indexed in `Int`.
@inline index_launch(ctx) = something(__launch(ctx), LinearLaunch{Int}())

@inline __index_Local_Linear(ctx) = local_linear(ctx, index_launch(ctx))
@inline __index_Group_Linear(ctx) = group_linear(ctx, index_launch(ctx))
@inline __index_Global_Linear(ctx) = global_linear(ctx, index_launch(ctx))
@inline __index_Local_Cartesian(ctx) = local_cartesian(ctx, index_launch(ctx))
@inline __index_Group_Cartesian(ctx) = group_cartesian(ctx, index_launch(ctx))
@inline __index_Global_Cartesian(ctx) = global_cartesian(ctx, index_launch(ctx))

@inline __index_Local_NTuple(ctx, I...) = Tuple(__index_Local_Cartesian(ctx, I...))
@inline __index_Group_NTuple(ctx, I...) = Tuple(__index_Group_Cartesian(ctx, I...))
@inline __index_Global_NTuple(ctx, I...) = Tuple(__index_Global_Cartesian(ctx, I...))

struct ConstAdaptor end

"""
    adapt(backend::Backend, x)

Convert `x` such that its array storage lives on `backend`. This is an extension of
[Adapt.jl](https://github.com/JuliaGPU/Adapt.jl), and lets code move data to a backend
without knowing the backend's array type:

```julia
using Adapt
x = adapt(CUDABackend(), rand(Float32, 8))  # a CuArray
y = adapt(CPU(), x)                         # an Array again
```
!!! note
    Backend implementations **must** implement `Adapt.adapt_storage(::NewBackend, x)`.
    Adapt.jl's fallback is the identity, so a backend that omits this method silently
    leaves data where it is. The recommended definition delegates to the backend's array
    type, so that `adapt(backend, x)` behaves exactly like `adapt(BackendArray, x)`:

    ```julia
    Adapt.adapt_storage(::CUDABackend, x) = adapt(CuArray, x)
    ```

!!! compat "KernelAbstractions 0.10"
    `adapt(backend, x)` has been supported by the GPU backends since KernelAbstractions
    0.9, but is only documented, and required of every backend, since 0.10.
"""
Adapt.adapt_storage(::Backend, x)

constify(arg) = adapt(ConstAdaptor(), arg)

# A `@Const` argument is wrapped in a `ConstArg` when launching the kernel, so that the
# backend's argument conversion constifies it right after converting it. That keeps Adapt.jl's
# rules, which rebuild wrappers through validating constructors, out of device code, and
# leaves converting (and tracking) the argument itself to the backend.
struct ConstArg{T}
    x::T
end
Adapt.adapt_structure(to, arg::ConstArg) = constify(adapt(to, arg.x))

# Calling a kernel function with `ConstArgs()` instead of its context, on the host, returns
# which of its arguments are marked `@Const`: `Val(mask)`, with a `Bool` per argument, or
# `nothing` if none are. `@kernel` checks for it at the top of every kernel method, so that
# the answer comes from the method the converted arguments dispatch to. For the actual
# context, the check is folded away.
struct ConstArgs end

include("nditeration.jl")
using .NDIteration
import .NDIteration: get

###
# Kernel closure struct
###

"""
    Kernel{Backend, WorkgroupSize, NDRange, Func, Options}

Host-side handle for a kernel specialized on a backend, workgroup size, and `ndrange`. It
also holds the compiler options the kernel was constructed with, such as the sub-group width
it requested (`my_kernel(backend; sub_group_size = W)`).

Kernels are created by calling a [`@kernel`](@ref) function on a backend, for example
`my_kernel(CUDABackend(), 256)`. The returned object is callable:

```julia
kernel = my_kernel(backend, 64)
kernel(A, B, ndrange=length(A))   # launch asynchronously
synchronize(backend)
```

Use [`workgroupsize`](@ref KernelAbstractions.workgroupsize), [`ndrange`](@ref KernelAbstractions.ndrange),
and [`backend`](@ref KernelAbstractions.backend) to inspect a kernel's static configuration.

Kernels are launched on any backend that implements [KernelInterface](@ref kernelinterface);
see the [notes for backend implementations](@ref implementations_notes).
"""
struct Kernel{Backend, WorkgroupSize <: _Size, NDRange <: _Size, Fun, Options <: NamedTuple}
    backend::Backend
    f::Fun
    # compiler options passed to `KI.kernel_function`. their names are part of the type, so
    # that a kernel without a request doesn't compile the path for one.
    options::Options
end
Kernel{B, WS, ND, F}(backend, f, options::O = (;)) where {B, WS, ND, F, O} =
    Kernel{B, WS, ND, F, O}(backend, f, options)

function Base.similar(kernel::Kernel{D, WS, ND}, f::F) where {D, WS, ND, F}
    return Kernel{D, WS, ND, F}(kernel.backend, f, kernel.options)
end

"""
    workgroupsize(kernel::Kernel)

Return the static workgroup size type parameter of `kernel` (`StaticSize` or `DynamicSize`).
"""
function workgroupsize(::Kernel{D, WorkgroupSize}) where {D, WorkgroupSize}
    return WorkgroupSize
end

"""
    ndrange(kernel::Kernel)

Return the static `ndrange` type parameter of `kernel` (`StaticSize` or `DynamicSize`).
"""
function ndrange(::Kernel{D, WorkgroupSize, NDRange}) where {D, WorkgroupSize, NDRange}
    return NDRange
end

"""
    backend(kernel::Kernel)

Return the [`Backend`](@ref) that `kernel` was constructed for.
"""
function backend(kernel::Kernel)
    return kernel.backend
end

"""
    partition(kernel, ndrange, workgroupsize)

Partition the iteration space of `kernel` into workgroups.

Returns the blocked iteration space, and `DynamicCheck()` if dynamic bounds-checking is
required for the last (possibly partial) workgroup, or `NoDynamicCheck()` otherwise.

Specialize on the type of `ndrange` to launch kernels over an iteration space of your own,
see [`NDRange`](@ref KernelAbstractions.NDIteration.NDRange).
"""
@inline function partition(kernel, ndrange, workgroupsize)
    static_ndrange = KernelAbstractions.ndrange(kernel)
    static_workgroupsize = KernelAbstractions.workgroupsize(kernel)
    ndrange = NDIteration.normalize_ndrange(ndrange)
    workgroupsize = NDIteration.normalize_workgroupsize(workgroupsize)

    if ndrange === nothing && static_ndrange <: DynamicSize ||
            workgroupsize === nothing && static_workgroupsize <: DynamicSize
        errmsg = """
            Can not partition kernel!

            You created a dynamically sized kernel, but forgot to provide runtime
            parameters for the kernel. Either provide them statically if known
            or dynamically.
            NDRange(Static):  $(static_ndrange)
            NDRange(Dynamic): $(ndrange)
            Workgroupsize(Static):  $(static_workgroupsize)
            Workgroupsize(Dynamic): $(workgroupsize)
        """
        error(errmsg)
    end

    if static_ndrange <: StaticSize
        if ndrange !== nothing && !NDIteration.same_axes(ndrange, get(static_ndrange))
            error("Static NDRange ($static_ndrange) and launch NDRange ($ndrange) differ")
        end
        ndrange = get(static_ndrange)
    end

    if static_workgroupsize <: StaticSize
        if workgroupsize !== nothing && workgroupsize != get(static_workgroupsize)
            error("Static WorkgroupSize ($static_workgroupsize) and launch WorkgroupSize $(workgroupsize) differ")
        end
        workgroupsize = get(static_workgroupsize)
    end

    @assert workgroupsize !== nothing
    @assert ndrange !== nothing
    blocks, workgroupsize, dynamic = NDIteration.partition(extents(ndrange), workgroupsize)

    # the number of blocks is only static if the workgroup size is too: a backend that tunes
    # the workgroup size would otherwise change the type of the kernel's context
    if static_ndrange <: StaticSize && static_workgroupsize <: StaticSize
        static_blocks = StaticSize{blocks}
        blocks = nothing
    else
        static_blocks = DynamicSize
        blocks = CartesianIndices(blocks)
    end
    if static_ndrange <: StaticSize
        mapping = NDIteration.static_mapping(ndrange)
    else
        mapping = NDIteration.dynamic_mapping(ndrange)
    end

    if static_workgroupsize <: StaticSize
        static_workgroupsize = StaticSize{workgroupsize} # we might have padded workgroupsize
        workgroupsize = nothing
    else
        workgroupsize = CartesianIndices(workgroupsize)
    end

    iterspace = NDRange{length(ndrange), static_blocks, static_workgroupsize}(blocks, workgroupsize, mapping)
    return iterspace, dynamic
end

function construct(
        backend::B, ::S, ::NDRange, xpu_name::XPUName; sub_group_size = nothing
    ) where {B <: Backend, S <: _Size, NDRange <: _Size, XPUName}
    # passed on unconverted, so that the backend rejects widths it doesn't offer
    options = sub_group_size === nothing ? (;) : (; sub_group_size)
    return Kernel{B, S, NDRange, XPUName, typeof(options)}(backend, xpu_name, options)
end

###
# Compiler
###

include("compiler.jl")
include("launch.jl")

###
# Compiler/Frontend
###

function __workitems_iterspace end

# Whether the current work-item is part of the ndrange, or a padding lane of a partial
# workgroup. Padding lanes still take part in `@synchronize`.
@inline function __validindex(ctx)
    if __dynamic_checkbounds(ctx)
        return validindex(ctx, index_launch(ctx))
    else
        return true
    end
end

include("macros.jl")
include("groupreduction.jl")
include("spawn.jl")
include("foreach_index.jl")

###
# Backends/Interface
###

include("private.jl")

__synchronize() = KI.barrier()

__print(args...) = KI._print(args...)

# Utils
__size(args::Tuple) = Tuple{args...}
__size(i::Int) = Tuple{i}

"""
    argconvert(kernel::Kernel, arg)

Convert `arg` to the device-side representation expected by `kernel`'s backend.

Backend implementations define methods for their array and scalar types. This is called
automatically when a kernel is launched.
"""
argconvert(k::Kernel{T}, arg) where {T} =
    error("Don't know how to convert arguments for Kernel{$T}")

include("backend_launch.jl")

# Enzyme support
supports_enzyme(::Backend) = false
function __fake_compiler_job end

###
# Extras
# - LoopInfo
###

include("extras/extras.jl")

include("reflection.jl")

# Expand a kernel in a precompilation workload before this package defines any: code that
# expanding `@kernel` compiles for the first time outside of a workload isn't cached.
PrecompileTools.@compile_workload begin
    macroexpand(
        @__MODULE__, quote
            @kernel function precompile_expansion(A, @Const(B))
                i, j = @index(Local, NTuple)
                I = @index(Global, Cartesian)
                n = @uniform @groupsize()[1]
                tile = @localmem Float32 (16, 16)
                acc = @private Float32 (1,)
                @inbounds begin
                    tile[i, j] = B[I]
                    @synchronize
                    acc[1] = tile[j, i]
                    A[I] = acc[1] * n
                end
            end
        end
    )
end

# CPU backend
include("pocl/pocl.jl")
using .POCL: POCL, POCLBackend
export POCLBackend

"""
    POCLBackend()

CPU backend that compiles kernels to OpenCL via [POCL](https://portablecl.org/) and executes
them on the host. This is the concrete type behind the [`CPU`](@ref) alias.

!!! warning "Sub-group operations"
    PoCL implements sub-group operations (shuffles, votes, and the collectives built on
    them) with barriers across the whole work-group, so it doesn't support independent
    sub-groups (`KernelInterface.supports_independent_subgroups` is `false`): all sub-groups
    of a work-group have to execute the same sub-group operations, in the same order, e.g.
    not in a loop whose trip count depends on the sub-group, or in a branch that only some
    sub-groups take. Otherwise, results are wrong.
"""
POCLBackend

"""
    CPU

Type alias for [`POCLBackend`](@ref), the CPU execution backend.

Construct with `CPU()` (equivalent to `POCLBackend()`). Kernels run on the host via POCL/OpenCL
using the same programming model as GPU backends, which is useful for debugging and for running
kernel code without a GPU.

# Example

```julia
A = ones(Float32, 1024)
mul2_kernel(CPU(), 64)(A, ndrange=length(A))
synchronize(CPU())
```

# Threads

Kernels run on Julia's default thread pool (`julia -t N`), up to the number of hardware
threads. A launch splits its workgroups into blocks as `Threads.@threads :static` splits a
loop: block `k` starts on the `k`-th thread of the pool, whichever thread launches, and the
launching task runs the block of its own thread.

Launches of up to 8192 work-items run on the launching task alone, unless the kernel's last
two launches over as many workgroups would each have taken 4 µs or more on one thread. So
do launches from finalizers, and launches while the threads are busy: from a
`Threads.@threads` loop, from a kernel, or while another task's launch uses them. On Julia
1.12 and later, such a launch from the interactive thread (`julia -t N,1`) runs there.

A launch doesn't yield while its kernel runs, and delivers interrupts (`^C`) once it is
done. Before Julia 1.14, `^C` goes to whatever runs on thread 1, so this only protects
launches from there (e.g. the main task). Other tasks, timers and I/O run after launches on several threads, and after
launches of a kernel whose last launch took 50 µs or more.

Since launches with as many workgroups start each block on the same thread, data that a
`Threads.@threads :static` loop or such a launch wrote first is usually in that thread's
cache and NUMA node. Workgroups still move: a block whose thread starts late runs on the
launching thread, and when the number of workgroups changed or the last launch took 50 µs
or more, threads that are done take workgroups from the others, nearby threads first (on
Linux, with pinned threads).

Pin the threads before the first launch, e.g. with ThreadPinning.jl: `pinthreads(:numa)`
or `pinthreads(:cores)`. It pins only the default pool, so start Julia with `julia -t N,0`,
or pass `threadpool = :all`, to also pin launches on the launching task.

Kernels with an explicit workgroup size that may need more than 1 MiB of stack, and
kernels that PoCL can't run on Julia's threads, run on PoCL's own threads instead; pin
those with `POCL_AFFINITY=1`.

To use fewer threads, set `JULIA_KA_CPU_THREADS` before the backend is first used:
launches then use the first threads of the default pool, with larger blocks. PoCL's
variables (e.g. `POCL_CPU_MAX_CU_COUNT`) work too, but also affect other users of PoCL,
like OpenCL.jl. None of them raises the count above the pool's size;
`KernelAbstractions.KernelInterface.multiprocessor_count(CPU())` returns the count used.

# Atomics

8- and 16-bit atomic operations (e.g., on `Int8`, `UInt16` or `Float16` arrays) are performed
on the aligned 32-bit word that contains the value, which must not overlap another allocation
or memory that is modified independently. For arrays backed by memory that Julia allocated
(e.g., by [`allocate`](@ref KernelAbstractions.allocate), `Array`, `zeros`, `resize!`,
`copy` or `similar`), that word stays within the same allocation, because of how Julia's
allocator is implemented. For arrays that wrap other memory, e.g., with `unsafe_wrap`, this is
up to the user: make that memory extend to the 4-byte boundaries around the array, e.g., by
allocating a multiple of 4 bytes at a 4-byte aligned address.

This includes adjacent elements of the same array: while an 8- or 16-bit element is updated
atomically, the other elements in its aligned 32-bit word must not be modified by plain
stores concurrently, only atomically.
"""
const CPU = POCLBackend

include("precompile.jl")

end #module
