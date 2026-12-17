# Split reverse mode of the kernel body, with the settings of `config` (runtime activity, strong zero).
split_mode(config, ModifiedBetween) =
    EnzymeRules.set_config(ReverseSplitModified(ReverseSplitWithPrimal, ModifiedBetween), config)

_unwrap_const_type(arg) = arg
_unwrap_const_type(arg::Const{<:Type}) = arg.val
_rewrap_const_type(arg) = arg
_rewrap_const_type(::Type{T}) where {T} = Const{Type{T}}(T)

function fwd(ctx, config, f, args...)
    # no argument is `@Const`: the kernel's own arguments are wrapped in annotations
    ctx isa ConstArgs && return nothing
    args = map(_rewrap_const_type, args)
    EnzymeCore.autodiff_deferred(EnzymeRules.set_config(Forward, config), Const(f), Const{Nothing}, Const(ctx), args...)
    return nothing
end

# The rules for a kernel launch are `@noinline`, so that Enzyme calls their natively compiled
# code. Otherwise Enzyme infers a rule that is small enough to inline a second time, and
# emits it into the module of every thunk that differentiates a launch.
@noinline function EnzymeRules.forward(
        config,
        func::Const{<:Kernel},
        ::Type{Const{Nothing}},
        args...;
        ndrange = nothing,
        workgroupsize = nothing,
    )
    kernel = func.val
    f = kernel.f
    fwd_kernel = similar(kernel, fwd)

    # `Const{Type{T}}` is not a bitstype, so it cannot be passed to kernels.
    # Pass the type itself, and re-wrap it as `Const` in the kernel (`fwd`).
    args = map(_unwrap_const_type, args)
    return fwd_kernel(config, f, args...; ndrange, workgroupsize)
end

# The context that launching `aug_fwd` or `rev` on the backend of `kernel` creates, as the
# kernel receives it (see `launch_tuple`). The tape type depends on its type.
function _enzyme_mkcontext(kernel::Kernel, ndrange, workgroupsize, iterspace)
    launch = select_launch(kernel, workgroupsize, iterspace)
    return argconvert(kernel, mkcontext(kernel, ndrange, iterspace, launch))
end

# A launch whose workgroups cover the ndrange gets a context without the bounds check, which
# only differs in its type. The kernel body is differentiated with the checked one, so that
# the tape type doesn't depend on the launch.
@inline checked_context(ctx::CompilerMetadata{NDRange, DynamicCheck}) where {NDRange} = ctx
@inline checked_context(ctx::CompilerMetadata{NDRange}) where {NDRange} =
    CompilerMetadata{NDRange, DynamicCheck}(ctx.ndrange, ctx.iterspace; ctx.launch, ctx.subgroups)

_augmented_return(::Kernel, subtape, arg_refs, tape_type) =
    AugmentedReturn{Nothing, Nothing, Any}(nothing, nothing, (subtape, arg_refs, tape_type))

function _create_tape_kernel(
        kernel::Kernel,
        Mode,
        f,
        ctxTy,
        ndrange,
        iterspace,
        args2...,
    )
    # For peeking at the TapeType we need to first construct a correct compilation job
    # this requires the use of the device side representation of arguments.
    # So we convert the arguments here, this is a bit wasteful since the `aug_kernel` call
    # will later do the same.
    dev_args2 = ((argconvert(kernel, a) for a in args2)...,)
    dev_TT = map(thunk_type, dev_args2)
    func = thunk_function(f, has_mixed(args2...))

    job =
        EnzymeCore.compiler_job_from_backend(backend(kernel), typeof(() -> return), Tuple{})
    TapeType = EnzymeCore.tape_type(
        job,
        Mode,
        thunk_function_types(func)...,
        Const{ctxTy},
        dev_TT...,
    )

    # Allocate per thread
    subtape = allocate(backend(kernel), TapeType, _ka_nthreads(ndrange, iterspace))

    aug_kernel = similar(kernel, aug_fwd)
    return TapeType, subtape, aug_kernel
end

function aug_fwd(
        ctx,
        f::FT,
        mode::Mode,
        subtape,
        ::Val{TapeType},
        args...,
    ) where {Mode, FT, TapeType}
    ctx isa ConstArgs && return nothing
    checked = checked_context(ctx)
    thunk_args = map(thunk_arg, args)
    func = thunk_function(f, has_mixed(args...))
    # A2 = Const{Nothing} -- since f->Nothing
    forward, _ = EnzymeCore.autodiff_deferred_thunk(
        mode,
        TapeType,
        thunk_function_types(func)...,
        Const{Core.Typeof(checked)},
        map(Core.Typeof, thunk_args)...,
    )

    # On the GPU: F is a per thread function
    # On the GPU: subtape::Vector
    if __validindex(ctx)
        I = __index_Global_Linear(ctx)
        subtape[I] = forward(func..., Const(checked), thunk_args...)[1]
    end
    return nothing
end

function rev(
        ctx,
        f::FT,
        mode::Mode,
        subtape,
        ::Val{TapeType},
        args...,
    ) where {Mode, FT, TapeType}
    ctx isa ConstArgs && return nothing
    checked = checked_context(ctx)
    thunk_args = map(thunk_arg, args)
    mixed = has_mixed(args...)
    func = thunk_function(f, mixed)
    # XXX: TapeType and A2 as args to autodiff_deferred_thunk
    _, reverse = EnzymeCore.autodiff_deferred_thunk(
        mode,
        TapeType,
        thunk_function_types(func)...,
        Const{Core.Typeof(checked)},
        map(Core.Typeof, thunk_args)...,
    )
    if __validindex(ctx)
        I = __index_Global_Linear(ctx)
        tp = subtape[I]
        # one adjoint per argument of the thunk
        adjoints = reverse(func..., Const(checked), thunk_args..., tp)[1]
        accumulate_adjoints!(args, thunk_args, argument_adjoints(adjoints, mixed))
    end
    return nothing
end

# Active arguments
# A kernel launch returns nothing, so the adjoint of an `Active` argument is the sum of the
# adjoints that the work-items compute. The host passes the argument as a `DeviceActive`: the
# primal by value, and a device array for the adjoint with one element per lane of the
# batch. Each work-item differentiates the kernel body with `Active(val)` and adds the
# adjoint that the reverse thunk returns to that array atomically.
struct DeviceActive{T, D}
    val::T
    dval::D
end
Adapt.adapt_structure(to, x::DeviceActive) = DeviceActive(x.val, Adapt.adapt(to, x.dval))

# The annotation that the thunk of the kernel body gets for a kernel argument
@inline thunk_arg(arg) = arg
@inline thunk_arg(arg::DeviceActive) = Active(arg.val)

# The adjoint array of the `Active` argument `i` of `kernel`
active_shadow(kernel, i, arg, width) = nothing
function active_shadow(kernel::Kernel, i, arg::Active{T}, ::Val{W}) where {T, W}
    if !isbitstype(T)
        error(
            """
            Active kernel arguments need an isbits type, got
            \n$(typeof(arg))
            \nFor argument $i of kernel
            \n$(kernel).
            """
        )
    end
    dval = allocate(backend(kernel), T, W)
    copyto!(dval, fill(EnzymeCore.make_zero(arg.val), W))
    return dval
end

active_shadows(kernel, args::NTuple{N, Any}, width) where {N} = ntuple(Val(N)) do i
    Base.@_inline_meta
    active_shadow(kernel, i, args[i], width)
end

device_active(arg, ::Nothing) = arg
device_active(arg, dval) = DeviceActive(arg.val, dval)

# The tape, and hence the shadows, are not inferred. Dispatch on the argument annotation,
# whose type is known, to assert the result type of each position.
active_result(arg, dval, width) = nothing
active_result(::Active{T}, dval, ::Val{1}) where {T} = only(Array(dval))::T
active_result(::Active{T}, dval, ::Val{W}) where {T, W} = NTuple{W, T}(Array(dval))::NTuple{W, T}
active_results(args::NTuple{N, Any}, shadows, width) where {N} =
    map((arg, i) -> active_result(arg, shadows[i], width), args, ntuple(identity, Val(N)))

# In the kernel: add the adjoints that the reverse thunk returned to the adjoint arrays
# and the adjoints of the scalars of the mixed arguments
@inline accumulate_adjoints!(::Tuple{}, ::Tuple{}, ::Tuple{}) = nothing
@inline function accumulate_adjoints!(args::Tuple, thunk_args::Tuple, adjoints::Tuple)
    accumulate_adjoint!(first(args), first(thunk_args), first(adjoints))
    return accumulate_adjoints!(Base.tail(args), Base.tail(thunk_args), Base.tail(adjoints))
end

@inline accumulate_adjoint!(arg, thunk_arg, adjoint) = nothing
@inline accumulate_adjoint!(arg::DeviceActive{T}, thunk_arg, adjoint::T) where {T} =
    atomic_add!(pointer(arg.dval), adjoint)
# batches: one adjoint per lane
@inline accumulate_adjoint!(arg::DeviceActive{T}, thunk_arg, adjoints::NTuple{W, T}) where {T, W} =
    ntuple(Val(W)) do k
    Base.@_inline_meta
    atomic_add!(pointer(arg.dval, k), adjoints[k])
end

# Add `x` to the value at `ptr`, one floating-point field at a time: an atomic operation
# on a whole struct is not available on devices, and the fields are independent sums.
# Fields of other types have no adjoint.
@inline field_pointer(ptr::Ptr, ::Type{T}, offset) where {T} = reinterpret(Ptr{T}, ptr) + offset
@inline field_pointer(ptr::Core.LLVMPtr{<:Any, AS}, ::Type{T}, offset) where {T, AS} =
    reinterpret(Core.LLVMPtr{T, AS}, ptr) + offset

# The expression covers all nested fields at once: inference gives up on a recursion over the
# nested fields on Julia 1.10, which leaves a dynamic call.
function atomic_add_expr(@nospecialize(T), x, offset)
    if T <: Union{Float16, Float32, Float64}
        return :(
            UnsafeAtomics.modify!(
                field_pointer(ptr, $T, $offset), +, $x, UnsafeAtomics.monotonic, UnsafeAtomics.device
            )
        )
    end
    (isstructtype(T) && isconcretetype(T)) || return nothing
    adds = map(1:fieldcount(T)) do i
        atomic_add_expr(fieldtype(T, i), :(getfield($x, $i)), offset + Int(fieldoffset(T, i)))
    end
    return Expr(:block, adds...)
end
@generated function atomic_add!(ptr, x::T) where {T}
    return quote
        Base.@_inline_meta
        $(atomic_add_expr(T, :x, 0))
        return nothing
    end
end

# Mixed arguments
# Enzyme passes an immutable argument that holds both differentiable scalars and references
# to mutable memory as `MixedDuplicated`: an array with a scale factor, a `Broadcasted` with a
# scalar argument. Its shadow is a host `Ref`, which a kernel can't write to.
#
# The host passes the primal and the shadow by value as a `DeviceMixed`, with a one-element
# device array for the adjoints of the scalars. Each work-item copies the primal and the
# shadow, with its scalars zeroed, to stack slots, and differentiates `kernel_body`, which
# loads the argument from a `Duplicated` pointer to them. After the reverse thunk it adds
# the scalars of its shadow slot to the device array atomically, and the host adds those to
# its shadow after the launch.
struct DeviceMixed{T, D}
    val::T
    dval::T
    adjoints::D
end
Adapt.adapt_structure(to, x::DeviceMixed) = DeviceMixed(
    Adapt.adapt(to, x.val), Adapt.adapt(to, x.dval), Adapt.adapt(to, x.adjoints)
)

@inline has_mixed() = Val(false)
@inline has_mixed(::Union{MixedDuplicated, DeviceMixed}, args...) = Val(true)
@inline has_mixed(arg, args...) = has_mixed(args...)

# A pointer to the stack slot of a `T`. The element type marks it for `kernel_body`, and has
# the layout of `T`: Enzyme derives from it where the slot holds references and scalars. The
# pointer is not wrapped in a struct: the SPIR-V back end mistypes a stack pointer inside an
# aggregate.
struct MixedSlot{T}
    value::T
end
const MixedPointer{T} = Core.LLVMPtr{MixedSlot{T}, 0}

# Has to be inlined into the kernel: the slot lives in the function that contains the call.
@inline function stack_slot(x::T) where {T}
    ptr = reinterpret(MixedPointer{T}, GPUCompiler.alloca(T, Val(1), Val(0)))
    store_fields!(ptr, x)
    return ptr
end

@inline thunk_arg(arg::DeviceMixed) =
    Duplicated(stack_slot(arg.val), stack_slot(zero_floats(arg.dval)))

# The type of `thunk_arg(arg)`, for the host, which can't create a stack slot
thunk_type(arg) = Core.Typeof(thunk_arg(arg))
thunk_type(::DeviceMixed{T}) where {T} = Duplicated{MixedPointer{T}}

# The function that the thunks differentiate, followed by its leading arguments: the kernel
# function, or `kernel_body` if there are mixed arguments.
@inline thunk_function(f, ::Val{false}) = (Const(f),)
@inline thunk_function(f, ::Val{true}) = (Const(kernel_body), Const(f))
# and as the leading types of a thunk signature. A2 = Const{Nothing} -- since f->Nothing
@inline thunk_function_types(func::Tuple) =
    (Core.Typeof(first(func)), Const{Nothing}, map(Core.Typeof, Base.tail(func))...)

# The adjoints of the kernel arguments, from the adjoints of all arguments of the thunk
@inline argument_adjoints(adjoints, ::Val{false}) = Base.tail(adjoints) # ctx
@inline argument_adjoints(adjoints, ::Val{true}) = Base.tail(Base.tail(adjoints)) # f, ctx

modified_between(config, ::Val{false}) =
    Val((overwritten(config)[1], false, overwritten(config)[2:end]...))
modified_between(config, ::Val{true}) =
    Val((false, overwritten(config)[1], false, overwritten(config)[2:end]...))

# The kernel function is inlined: a call would take the loaded argument by reference, and
# Enzyme moves the stack slot of such a copy to the heap to keep it for the reverse pass.
@inline body_arg(arg) = arg
@inline body_arg(ptr::MixedPointer{T}) where {T} = load_fields(ptr, T)
@inline kernel_body(f::F, ctx, args::Vararg{Any, N}) where {F, N} =
    @inline f(ctx, map(body_arg, args)...)

# Loads and stores of a stack slot, one primitive field at a time at its byte offset: the
# slot has no struct type, and an access with one doesn't pass SPIR-V validation once the
# slot can't be promoted. The expressions cover all nested fields at once, so that no call
# is left that Enzyme would have to differentiate with a shadow return slot.
function store_expr(@nospecialize(T), x, offset)
    sizeof(T) == 0 && return nothing
    if isprimitivetype(T)
        align = Val(Base.datatype_alignment(T))
        return :(unsafe_store!(field_pointer(ptr, $T, $offset), $x, 1, $align))
    end
    isstructtype(T) || error("Unsupported field type $T in a mixed kernel argument")
    stores = map(1:fieldcount(T)) do i
        store_expr(fieldtype(T, i), :(getfield($x, $i)), offset + Int(fieldoffset(T, i)))
    end
    return Expr(:block, stores...)
end
function load_expr(@nospecialize(T), offset)
    sizeof(T) == 0 && return T.instance
    if isprimitivetype(T)
        align = Val(Base.datatype_alignment(T))
        return :(unsafe_load(field_pointer(ptr, $T, $offset), 1, $align))
    end
    isstructtype(T) || error("Unsupported field type $T in a mixed kernel argument")
    fields = map(1:fieldcount(T)) do i
        load_expr(fieldtype(T, i), offset + Int(fieldoffset(T, i)))
    end
    return T <: Tuple ? Expr(:tuple, fields...) : Expr(:new, T, fields...)
end
@generated function store_fields!(ptr, x::T) where {T}
    return quote
        Base.@_inline_meta
        $(store_expr(T, :x, 0))
        return nothing
    end
end
@generated function load_fields(ptr, ::Type{T}) where {T}
    return quote
        Base.@_inline_meta
        $(load_expr(T, 0))
    end
end

# `x` with its floating-point fields set to zero, and the references kept
function zero_expr(@nospecialize(T), x)
    T <: AbstractFloat && return :(zero($T))
    (isstructtype(T) && isconcretetype(T) && fieldcount(T) > 0) || return x
    fields = map(i -> zero_expr(fieldtype(T, i), :(getfield($x, $i))), 1:fieldcount(T))
    return T <: Tuple ? Expr(:tuple, fields...) : Expr(:new, T, fields...)
end
@generated function zero_floats(x::T) where {T}
    return quote
        Base.@_inline_meta
        $(zero_expr(T, :x))
    end
end

# On the host: `h` with the floating-point fields of the device value `d` added. The device
# type differs from the host type where it holds references, e.g. a device array for an
# array. Fields are matched by name, through immutable structs with the same field names.
@generated function add_floats(h::H, d::D) where {H, D}
    H <: AbstractFloat && D === H && return :(h + d)
    if isstructtype(H) && !ismutabletype(H) && isstructtype(D) && fieldcount(H) > 0 &&
            fieldnames(H) == fieldnames(D)
        fields = map(i -> :(add_floats(getfield(h, $i), getfield(d, $i))), 1:fieldcount(H))
        return H <: Tuple ? Expr(:tuple, fields...) : Expr(:new, H, fields...)
    end
    return :(h)
end

# The array for the adjoints of the scalars of the mixed argument `i` of `kernel`
function active_shadow(kernel::Kernel, i, arg::MixedDuplicated, ::Val{1})
    T = Core.Typeof(argconvert(kernel, arg.val))
    if !isbitstype(T)
        error(
            """
            Mixed kernel arguments need a type that is isbits on the device, got
            \n$T
            \nFor argument $i of kernel
            \n$(kernel).
            """
        )
    end
    adjoints = allocate(backend(kernel), T, 1)
    # all bits zero: the scalars are zero, and the references are not used
    copyto!(adjoints, collect(reinterpret(T, zeros(UInt8, sizeof(T)))))
    return adjoints
end
# Enzyme does not pass a batch of mixed arguments to a rule yet
active_shadow(kernel::Kernel, i, arg::BatchMixedDuplicated, width) = error(
    """
    Batches of mixed kernel arguments are not supported, got
    \n$(typeof(arg))
    \nFor argument $i of kernel
    \n$(kernel).
    """
)

device_active(arg::MixedDuplicated, adjoints) = DeviceMixed(arg.val, arg.dval[], adjoints)

function active_result(arg::MixedDuplicated, adjoints, ::Val{1})
    arg.dval[] = add_floats(arg.dval[], only(Array(adjoints)))
    return nothing
end

@inline accumulate_adjoint!(arg::DeviceMixed{T}, thunk_arg, adjoint) where {T} =
    atomic_add!(pointer(arg.adjoints), load_fields(thunk_arg.dval, T))

@noinline function EnzymeRules.augmented_primal(
        config::RevConfig,
        func::Const{<:Kernel},
        ::Type{Const{Nothing}},
        args::Vararg{Any, N};
        ndrange = nothing,
        workgroupsize = nothing,
    ) where {N}
    kernel = func.val
    f = kernel.f

    ndrange, workgroupsize, iterspace, dynamic =
        launch_config(kernel, ndrange, workgroupsize)
    ctx = _enzyme_mkcontext(kernel, ndrange, workgroupsize, iterspace)
    ctxTy = Core.Typeof(ctx)
    # TODO autodiff_deferred on the func.val
    ModifiedBetween = modified_between(config, has_mixed(args...))

    width = Val(EnzymeRules.width(config))
    arg_refs = active_shadows(kernel, args, width)
    args2 = map(device_active, args, arg_refs)
    Mode = split_mode(config, ModifiedBetween)
    TapeType, subtape, aug_kernel = _create_tape_kernel(
        kernel,
        Mode,
        f,
        ctxTy,
        ndrange,
        iterspace,
        args2...,
    )
    aug_kernel(f, Mode, subtape, Val(TapeType), args2...; ndrange, workgroupsize)

    # TODO the fact that ctxTy is type unstable means this is all type unstable.
    # Since custom rules require a fixed return type, explicitly cast to Any, rather
    # than returning a AugmentedReturn{Nothing, Nothing, T} where T.
    return _augmented_return(kernel, subtape, arg_refs, TapeType)
end

@noinline function EnzymeRules.reverse(
        config::RevConfig,
        func::Const{<:Kernel},
        ::Type{<:EnzymeCore.Annotation},
        tape,
        args::Vararg{Any, N};
        ndrange = nothing,
        workgroupsize = nothing,
    ) where {N}
    subtape, arg_refs, tape_type = tape

    kernel = func.val
    width = Val(EnzymeRules.width(config))
    args2 = map(device_active, args, arg_refs)
    f = kernel.f

    ModifiedBetween = modified_between(config, has_mixed(args...))
    Mode = split_mode(config, ModifiedBetween)
    rev_kernel = similar(kernel, rev)
    rev_kernel(
        f,
        Mode,
        subtape,
        Val(tape_type),
        args2...;
        ndrange,
        workgroupsize,
    )
    # Reverse synchronization right after the kernel launch
    synchronize(backend(kernel))
    return active_results(args, arg_refs, width)
end
