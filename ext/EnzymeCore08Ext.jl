# Whether the reverse-mode derivative of a kernel on this backend takes the memory for its
# tape (such as the values that a loop caches) from a buffer that the rule allocates on the
# host before the launch. Otherwise the derivative calls `malloc` in device code, which the
# CPU backend cannot compile (#988).
#
# With a preallocated tape Enzyme rejects a kernel whose tape size is not a function of the
# values of the kernel arguments: a loop whose trip count depends on the index of the
# work-item or on the contents of an array, and a `while` loop.
#
# The buffer reaches the derivative as a pointer in address space 0 that is computed from
# an integer, so this is limited to backends where device memory is host memory.
preallocated_tape(::Backend) = false
preallocated_tape(::POCLBackend) = isdefined(EnzymeCore, :set_preallocated_tape)

# Enzyme aligns the parts of a tape to this number of bytes, relative to the start of the buffer.
const TAPE_ALIGNMENT = 16

# Split reverse mode of the kernel body, with the settings of `config` (runtime activity, strong zero).
function split_mode(kernel::Kernel, config, ModifiedBetween)
    mode = EnzymeRules.set_config(ReverseSplitModified(ReverseSplitWithPrimal, ModifiedBetween), config)
    return preallocated_tape(backend(kernel)) ? EnzymeCore.set_preallocated_tape(mode) : mode
end

# The number of bytes of tape that one work-item needs in the forward pass and in the
# reverse pass, rounded up so that the slices of all work-items are aligned. The sizes are
# functions of the values of the kernel arguments alone, so they are computed here, on the
# host, without a launch.
function tape_sizes(kernel::Kernel, Mode, f, ctx, args2...)
    checked = checked_context(ctx)
    dev_args2 = ((argconvert(kernel, a) for a in args2)...,)
    job =
        EnzymeCore.compiler_job_from_backend(backend(kernel), typeof(() -> return), Tuple{})
    thunk_args = map(thunk_arg, dev_args2)
    forward_size, reverse_size = EnzymeCore.tape_size_thunk(
        job,
        Mode,
        Const{Core.Typeof(f)},
        Const{Nothing},
        Const{Core.Typeof(checked)},
        map(Core.Typeof, thunk_args)...,
    )
    aligned(bytes) = cld(bytes, TAPE_ALIGNMENT) * TAPE_ALIGNMENT
    GC.@preserve args2 begin
        return aligned(forward_size(Const(f), Const(checked), thunk_args...)),
            aligned(reverse_size(Const(f), Const(checked), thunk_args...))
    end
end

# One buffer with `bytes` of tape for each of the `nitems` work-items.
create_tape_buffer(kernel::Kernel, bytes, nitems) =
    allocate(backend(kernel), UInt8, bytes * nitems)

# The part of the tape buffer of work-item `I`, as the trailing argument of a thunk.
@inline tape_slice(::Nothing, bytes, I) = ()
@inline function tape_slice(tapebuffer, bytes, I)
    addr = reinterpret(UInt, pointer(tapebuffer)) + (I - 1) * bytes
    return (EnzymeCore.TapeBuffer(reinterpret(Core.LLVMPtr{UInt8, 0}, addr)),)
end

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

# `tapebuffer` is in the tape because the reverse pass reads it. `reversebytes` and `nitems`
# size the scratch buffer of the reverse pass.
_augmented_return(::Kernel, subtape, arg_refs, tape_type, tapebuffer, reversebytes, nitems) =
    AugmentedReturn{Nothing, Nothing, Any}(nothing, nothing, (subtape, arg_refs, tape_type, tapebuffer, reversebytes, nitems))

function _create_tape_kernel(
        kernel::Kernel,
        Mode,
        FT,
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
    dev_TT = map(a -> Core.Typeof(thunk_arg(a)), dev_args2)

    job =
        EnzymeCore.compiler_job_from_backend(backend(kernel), typeof(() -> return), Tuple{})
    TapeType = EnzymeCore.tape_type(
        job,
        Mode,
        FT,
        Const{Nothing},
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
        tapebuffer,
        tapebytes,
        ::Val{TapeType},
        args...,
    ) where {Mode, FT, TapeType}
    ctx isa ConstArgs && return nothing
    checked = checked_context(ctx)
    thunk_args = map(thunk_arg, args)
    # A2 = Const{Nothing} -- since f->Nothing
    forward, _ = EnzymeCore.autodiff_deferred_thunk(
        mode,
        TapeType,
        Const{Core.Typeof(f)},
        Const{Nothing},
        Const{Core.Typeof(checked)},
        map(Core.Typeof, thunk_args)...,
    )

    # On the GPU: F is a per thread function
    # On the GPU: subtape::Vector
    if __validindex(ctx)
        I = __index_Global_Linear(ctx)
        subtape[I] = forward(Const(f), Const(checked), thunk_args..., tape_slice(tapebuffer, tapebytes, I)...)[1]
    end
    return nothing
end

function rev(
        ctx,
        f::FT,
        mode::Mode,
        subtape,
        tapebuffer,
        tapebytes,
        ::Val{TapeType},
        args...,
    ) where {Mode, FT, TapeType}
    ctx isa ConstArgs && return nothing
    checked = checked_context(ctx)
    thunk_args = map(thunk_arg, args)
    # XXX: TapeType and A2 as args to autodiff_deferred_thunk
    _, reverse = EnzymeCore.autodiff_deferred_thunk(
        mode,
        TapeType,
        Const{Core.Typeof(f)},
        Const{Nothing},
        Const{Core.Typeof(checked)},
        map(Core.Typeof, thunk_args)...,
    )
    if __validindex(ctx)
        I = __index_Global_Linear(ctx)
        tp = subtape[I]
        # one adjoint per argument of the thunk, the first of which is `ctx`
        adjoints = reverse(Const(f), Const(checked), thunk_args..., tp, tape_slice(tapebuffer, tapebytes, I)...)[1]
        accumulate_adjoints!(args, Base.tail(adjoints))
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
@inline accumulate_adjoints!(::Tuple{}, ::Tuple{}) = nothing
@inline function accumulate_adjoints!(args::Tuple, adjoints::Tuple)
    accumulate_adjoint!(first(args), first(adjoints))
    return accumulate_adjoints!(Base.tail(args), Base.tail(adjoints))
end

@inline accumulate_adjoint!(arg, adjoint) = nothing
@inline accumulate_adjoint!(arg::DeviceActive{T}, adjoint::T) where {T} =
    atomic_add!(pointer(arg.dval), adjoint)
# batches: one adjoint per lane
@inline accumulate_adjoint!(arg::DeviceActive{T}, adjoints::NTuple{W, T}) where {T, W} =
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

@inline function atomic_add!(ptr, x::T) where {T <: Union{Float16, Float32, Float64}}
    UnsafeAtomics.modify!(
        field_pointer(ptr, T, 0), +, x, UnsafeAtomics.monotonic, UnsafeAtomics.device
    )
    return nothing
end
@generated function atomic_add!(ptr, x::T) where {T}
    fields = map(1:fieldcount(T)) do i
        FT = fieldtype(T, i)
        :(atomic_add!(field_pointer(ptr, $FT, $(fieldoffset(T, i))), getfield(x, $i)))
    end
    return quote
        Base.@_inline_meta
        $(fields...)
        return nothing
    end
end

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
    ModifiedBetween = Val((overwritten(config)[1], false, overwritten(config)[2:end]...))

    FT = Const{Core.Typeof(f)}

    width = Val(EnzymeRules.width(config))
    arg_refs = active_shadows(kernel, args, width)
    args2 = map(device_active, args, arg_refs)
    Mode = split_mode(kernel, config, ModifiedBetween)
    TapeType, subtape, aug_kernel = _create_tape_kernel(
        kernel,
        Mode,
        FT,
        ctxTy,
        ndrange,
        iterspace,
        args2...,
    )
    nitems = _ka_nthreads(ndrange, iterspace)
    if preallocated_tape(backend(kernel))
        tapebytes, reversebytes = tape_sizes(kernel, Mode, f, ctx, args2...)
        tapebuffer = create_tape_buffer(kernel, tapebytes, nitems)
    else
        tapebytes, reversebytes, tapebuffer = 0, 0, nothing
    end
    aug_kernel(f, Mode, subtape, tapebuffer, tapebytes, Val(TapeType), args2...; ndrange, workgroupsize)

    # TODO the fact that ctxTy is type unstable means this is all type unstable.
    # Since custom rules require a fixed return type, explicitly cast to Any, rather
    # than returning a AugmentedReturn{Nothing, Nothing, T} where T.
    return _augmented_return(kernel, subtape, arg_refs, TapeType, tapebuffer, reversebytes, nitems)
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
    subtape, arg_refs, tape_type, tapebuffer, reversebytes, nitems = tape

    kernel = func.val
    width = Val(EnzymeRules.width(config))
    args2 = map(device_active, args, arg_refs)
    f = kernel.f

    ModifiedBetween = Val((overwritten(config)[1], false, overwritten(config)[2:end]...))
    Mode = split_mode(kernel, config, ModifiedBetween)
    rev_kernel = similar(kernel, rev)
    # Scratch memory of the reverse pass, for the values it recomputes and caches.
    scratch = tapebuffer === nothing ? nothing :
        create_tape_buffer(kernel, reversebytes, nitems)
    rev_kernel(
        f,
        Mode,
        subtape,
        scratch,
        reversebytes,
        Val(tape_type),
        args2...;
        ndrange,
        workgroupsize,
    )
    # Reverse synchronization right after the kernel launch. The launch uses the tape
    # buffers until then.
    GC.@preserve tapebuffer scratch synchronize(backend(kernel))
    return active_results(args, arg_refs, width)
end
