# Split reverse mode of the kernel body, with the settings of `config` (runtime activity, strong zero).
split_mode(config, ModifiedBetween) =
    EnzymeRules.set_config(ReverseSplitModified(ReverseSplitWithPrimal, ModifiedBetween), config)

# https://github.com/EnzymeAD/Enzyme.jl/issues/1516
# On the CPU `autodiff_deferred` can deadlock.
# Hence a specialized CPU version
function cpu_fwd(ctx, config, f, args...)
    EnzymeCore.autodiff(EnzymeRules.set_config(Forward, config), Const(f), Const{Nothing}, Const(ctx), args...)
    return nothing
end

_unwrap_const_type(arg) = arg
_unwrap_const_type(arg::Const{<:Type}) = arg.val
_rewrap_const_type(arg) = arg
_rewrap_const_type(::Type{T}) where {T} = Const{Type{T}}(T)

function gpu_fwd(ctx, config, f, args...)
    args = map(_rewrap_const_type, args)
    EnzymeCore.autodiff_deferred(EnzymeRules.set_config(Forward, config), Const(f), Const{Nothing}, Const(ctx), args...)
    return nothing
end

function EnzymeRules.forward(
        config,
        func::Const{<:Kernel{CPU}},
        ::Type{Const{Nothing}},
        args...;
        ndrange = nothing,
        workgroupsize = nothing,
    )
    kernel = func.val
    f = kernel.f
    fwd_kernel = similar(kernel, cpu_fwd)

    return fwd_kernel(config, f, args...; ndrange, workgroupsize)
end

function EnzymeRules.forward(
        config,
        func::Const{<:Kernel{<:GPU}},
        ::Type{Const{Nothing}},
        args...;
        ndrange = nothing,
        workgroupsize = nothing,
    )
    kernel = func.val
    f = kernel.f
    fwd_kernel = similar(kernel, gpu_fwd)

    # `Const{Type{T}}` is not a bitstype, so it cannot be passed to GPU kernels.
    # Pass the type itself, and re-wrap it as `Const` in the kernel (`gpu_fwd`).
    args = map(_unwrap_const_type, args)
    return fwd_kernel(config, f, args...; ndrange, workgroupsize)
end

_enzyme_mkcontext(kernel::Kernel{CPU}, ndrange, iterspace, dynamic) =
    mkcontext(kernel, first(blocks(iterspace)), ndrange, iterspace, dynamic)
_enzyme_mkcontext(kernel::Kernel{<:GPU}, ndrange, iterspace, dynamic) =
    mkcontext(kernel, ndrange, iterspace)

_augmented_return(::Kernel{CPU}, subtape, arg_refs, tape_type) =
    AugmentedReturn{Nothing, Nothing, Tuple{Array, typeof(arg_refs), typeof(tape_type)}}(
    nothing,
    nothing,
    (subtape, arg_refs, tape_type),
)
_augmented_return(::Kernel{<:GPU}, subtape, arg_refs, tape_type) =
    AugmentedReturn{Nothing, Nothing, Any}(nothing, nothing, (subtape, arg_refs, tape_type))

function _create_tape_kernel(
        kernel::Kernel{CPU},
        Mode,
        FT,
        ctxTy,
        ndrange,
        iterspace,
        args2...,
    )
    TapeType = EnzymeCore.tape_type(
        Mode,
        FT,
        Const{Nothing},
        Const{ctxTy},
        map(Core.Typeof, args2)...,
    )
    subtape = Array{TapeType}(undef, size(blocks(iterspace)))
    aug_kernel = similar(kernel, cpu_aug_fwd)
    return TapeType, subtape, aug_kernel
end

function _create_tape_kernel(
        kernel::Kernel{<:GPU},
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

    aug_kernel = similar(kernel, gpu_aug_fwd)
    return TapeType, subtape, aug_kernel
end

_create_rev_kernel(kernel::Kernel{CPU}) = similar(kernel, cpu_rev)
_create_rev_kernel(kernel::Kernel{<:GPU}) = similar(kernel, gpu_rev)

function cpu_aug_fwd(
        ctx,
        f::FT,
        mode::Mode,
        subtape,
        ::Val{TapeType},
        args...,
    ) where {Mode, FT, TapeType}
    # A2 = Const{Nothing} -- since f->Nothing
    forward, _ = EnzymeCore.autodiff_thunk(
        mode,
        Const{Core.Typeof(f)},
        Const{Nothing},
        Const{Core.Typeof(ctx)},
        map(Core.Typeof, args)...,
    )

    # On the CPU: F is a per block function
    # On the CPU: subtape::Vector{Vector}
    I = __index_Group_Cartesian(ctx, CartesianIndex(1, 1)) #=fake=#
    subtape[I] = forward(Const(f), Const(ctx), args...)[1]
    return nothing
end

function cpu_rev(
        ctx,
        f::FT,
        mode::Mode,
        subtape,
        ::Val{TapeType},
        args...,
    ) where {Mode, FT, TapeType}
    _, reverse = EnzymeCore.autodiff_thunk(
        mode,
        Const{Core.Typeof(f)},
        Const{Nothing},
        Const{Core.Typeof(ctx)},
        map(Core.Typeof, args)...,
    )
    I = __index_Group_Cartesian(ctx, CartesianIndex(1, 1)) #=fake=#
    tp = subtape[I]
    reverse(Const(f), Const(ctx), args..., tp)
    return nothing
end

# GPU support
function gpu_aug_fwd(
        ctx,
        f::FT,
        mode::Mode,
        subtape,
        ::Val{TapeType},
        args...,
    ) where {Mode, FT, TapeType}
    thunk_args = map(thunk_arg, args)
    # A2 = Const{Nothing} -- since f->Nothing
    forward, _ = EnzymeCore.autodiff_deferred_thunk(
        mode,
        TapeType,
        Const{Core.Typeof(f)},
        Const{Nothing},
        Const{Core.Typeof(ctx)},
        map(Core.Typeof, thunk_args)...,
    )

    # On the GPU: F is a per thread function
    # On the GPU: subtape::Vector
    if __validindex(ctx)
        I = __index_Global_Linear(ctx)
        subtape[I] = forward(Const(f), Const(ctx), thunk_args...)[1]
    end
    return nothing
end

function gpu_rev(
        ctx,
        f::FT,
        mode::Mode,
        subtape,
        ::Val{TapeType},
        args...,
    ) where {Mode, FT, TapeType}
    thunk_args = map(thunk_arg, args)
    # XXX: TapeType and A2 as args to autodiff_deferred_thunk
    _, reverse = EnzymeCore.autodiff_deferred_thunk(
        mode,
        TapeType,
        Const{Core.Typeof(f)},
        Const{Nothing},
        Const{Core.Typeof(ctx)},
        map(Core.Typeof, thunk_args)...,
    )
    if __validindex(ctx)
        I = __index_Global_Linear(ctx)
        tp = subtape[I]
        # one adjoint per argument of the thunk, the first of which is `ctx`
        adjoints = reverse(Const(f), Const(ctx), thunk_args..., tp)[1]
        accumulate_adjoints!(args, Base.tail(adjoints))
    end
    return nothing
end

# Active arguments
# A kernel launch returns nothing, so the adjoint of an `Active` argument is the sum of the
# adjoints of the kernel body. With a batch of width `W` there is one adjoint per lane.
#
# On the CPU the kernel body accumulates into a host `Ref`, passed as `MixedDuplicated`, or
# into one `Ref` per lane, passed as `BatchMixedDuplicated`.
#
# A GPU kernel cannot write to a host `Ref`. The host passes the argument as a
# `DeviceActive`: the primal by value, and a device array for the adjoint with one element
# per lane. Each thread differentiates the kernel body with `Active(val)` and adds the
# adjoint that the reverse thunk returns to that array atomically.
struct DeviceActive{T, D}
    val::T
    dval::D
end
Adapt.adapt_structure(to, x::DeviceActive) = DeviceActive(x.val, Adapt.adapt(to, x.dval))

# The annotation that the thunk of the kernel body gets for a kernel argument
@inline thunk_arg(arg) = arg
@inline thunk_arg(arg::DeviceActive) = Active(arg.val)

# Where the adjoint of the `Active` argument `i` of `kernel` accumulates
active_shadow(kernel, i, arg, width) = nothing
active_shadow(::Kernel{CPU}, i, arg::Active, ::Val{1}) = Ref(EnzymeCore.make_zero(arg.val))
active_shadow(::Kernel{CPU}, i, arg::Active, ::Val{W}) where {W} =
    ntuple(_ -> Ref(EnzymeCore.make_zero(arg.val)), Val(W))
function active_shadow(kernel::Kernel{<:GPU}, i, arg::Active{T}, ::Val{W}) where {T, W}
    if !isbitstype(T)
        error(
            """
            Active kernel arguments need an isbits type on GPU, got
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

# The kernel argument for an argument of the launch and its shadow
kernel_arg(arg, ::Nothing) = arg
kernel_arg(arg, shadow::Base.RefValue) = MixedDuplicated(arg.val, shadow)
kernel_arg(arg, shadows::Tuple) = BatchMixedDuplicated(arg.val, shadows)
kernel_arg(arg, dval::AbstractArray) = DeviceActive(arg.val, dval)

# On the GPU the tape, and hence the shadows, are not inferred. Dispatch on the argument
# annotation, whose type is known, to assert the result type of each position.
active_result(arg, shadow, width) = nothing
active_result(::Active{T}, shadow, ::Val{1}) where {T} = shadow_values(shadow)[1]::T
active_result(::Active{T}, shadow, ::Val{W}) where {T, W} =
    NTuple{W, T}(shadow_values(shadow))::NTuple{W, T}
active_results(args::NTuple{N, Any}, shadows, width) where {N} =
    map((arg, i) -> active_result(arg, shadows[i], width), args, ntuple(identity, Val(N)))

shadow_values(shadow::Base.RefValue) = (shadow[],)
shadow_values(shadows::Tuple) = map(getindex, shadows)
shadow_values(dval::AbstractArray) = Array(dval)

# In the kernel: add the adjoints that the reverse thunk returned to the adjoint arrays
@inline accumulate_adjoints!(::Tuple{}, ::Tuple{}) = nothing
@inline function accumulate_adjoints!(args::Tuple, adjoints::Tuple)
    accumulate_adjoint!(first(args), first(adjoints))
    return accumulate_adjoints!(Base.tail(args), Base.tail(adjoints))
end

@inline accumulate_adjoint!(arg, adjoint) = nothing
@inline accumulate_adjoint!(arg::DeviceActive{T}, adjoint::T) where {T} =
    atomic_add!(arg.dval, 0, adjoint)
# batches: one adjoint per lane
@inline accumulate_adjoint!(arg::DeviceActive{T}, adjoints::NTuple{W, T}) where {T, W} =
    ntuple(Val(W)) do k
    Base.@_inline_meta
    atomic_add!(arg.dval, (k - 1) * sizeof(T), adjoints[k])
end

# Add `x` to the value at the byte `offset` of `dval`, one floating-point field at a time:
# an atomic operation on a whole struct is not available on GPUs, and the fields are
# independent sums. Fields of other types have no adjoint.
@inline function atomic_add!(dval, offset, x::T) where {T <: Union{Float16, Float32, Float64}}
    fields = eltype(dval) === T ? dval : reinterpret(T, dval)
    @atomic fields[offset ÷ sizeof(T) + 1] += x
    return nothing
end
@generated function atomic_add!(dval, offset, x::T) where {T}
    fields = map(1:fieldcount(T)) do i
        :(atomic_add!(dval, offset + $(Int(fieldoffset(T, i))), getfield(x, $i)))
    end
    return quote
        Base.@_inline_meta
        $(fields...)
        return nothing
    end
end

function EnzymeRules.augmented_primal(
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
    ctx = _enzyme_mkcontext(kernel, ndrange, iterspace, dynamic)
    ctxTy = Core.Typeof(ctx) # CompilerMetadata{ndrange(kernel), Core.Typeof(dynamic)}
    # TODO autodiff_deferred on the func.val
    ModifiedBetween = Val((overwritten(config)[1], false, overwritten(config)[2:end]...))

    FT = Const{Core.Typeof(f)}

    width = Val(EnzymeRules.width(config))
    arg_refs = active_shadows(kernel, args, width)
    args2 = map(kernel_arg, args, arg_refs)
    Mode = split_mode(config, ModifiedBetween)
    TapeType, subtape, aug_kernel = _create_tape_kernel(
        kernel,
        Mode,
        FT,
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

function EnzymeRules.reverse(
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
    args2 = map(kernel_arg, args, arg_refs)
    f = kernel.f

    ModifiedBetween = Val((overwritten(config)[1], false, overwritten(config)[2:end]...))
    Mode = split_mode(config, ModifiedBetween)
    rev_kernel = _create_rev_kernel(kernel)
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
