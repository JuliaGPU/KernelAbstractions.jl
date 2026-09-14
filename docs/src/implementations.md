# [Notes for backend implementations](@id implementations_notes)

The [KernelInterface](@ref kernelinterface) sibling package defines the core interface a backend must implement. A backend must implement a backend type that subtypes `KernelInterface.Backend`. This documentation contains the host and devices side functions that backends can define, as well as whether they are mandatory or not.

## Semantics of `KernelAbstractions.synchronize`

[`KernelAbstractions.synchronize`](@ref) is required to be **cooperative**,
with that we mean it can not block inside an external library, but instead must
implement a cooperative wait that will `yield` the current task and return the
scheduling slice to the Julia runtime.

This is of particular import to allow for overlapping of communication and
computation with MPI, and for [`KernelAbstractions.@spawn`](@ref), whose
trailing `synchronize` would otherwise stall every task scheduled on the same
thread instead of letting independent tasks run concurrently.

## Task-local queues and `KernelAbstractions.@spawn`

Backends **should** give each Julia task its own queue, so that work from different tasks
can execute concurrently. Separate queues do not by themselves order work.

[`KernelAbstractions.@spawn`](@ref) orders it with this protocol:

1. The spawning task calls [`record_event`](@ref KernelAbstractions.record_event).
2. The new task selects its device with [`device!`](@ref KernelAbstractions.device!), then
   calls [`wait_event`](@ref KernelAbstractions.wait_event) before running the user's code.
3. If that code returns normally, the new task calls [`synchronize`](@ref), so that a
   successful `wait(task)` implies its queued work has completed.

The default `record_event` synchronizes and returns `nothing`, for which `wait_event` does
nothing. Backends can return an event instead, so that the spawning task doesn't wait; see
the docstrings of both functions for what that requires. Backends with more than one device
**must** implement [`device`](@ref KernelAbstractions.device),
[`ndevices`](@ref KernelAbstractions.ndevices) and
[`device!`](@ref KernelAbstractions.device!), and `wait_event` **must** accept an event
recorded on another device, since `@spawn backend device=id` records on the spawning task's
device.

[`device!`](@ref KernelAbstractions.device!) **must** only switch the calling task: it must
not change the device of other tasks, nor the one that tasks created afterwards start on.
Which device a fresh task starts on is up to the backend. Native APIs that also set a
default for new tasks, like `CUDA.device!`, therefore can't implement `device!` directly;
use the vendor library's task-local switch instead.

Backends that track which queue last used an array, and wait for that queue before using the
array on another one, **should** skip that wait when the current queue is already ordered
after the array's last use: through an event recorded on the previous queue after that use
and waited for by the current queue, or through a [`synchronize`](@ref) of the previous
queue that completed that use. In particular, they should not wait, on the host or on the
device, for work queued on the previous queue after that event or synchronization. Waits
needed to make memory accessible or to keep it alive still apply, and uses through a pointer
taken before that event or synchronization may be synchronized conservatively. This lets a
spawned task use arrays it shares with its parent while the parent keeps queuing work, which
is also why [`synchronize`](@ref) **must not** wait for work on other queues that the
current queue is not ordered after.


## Moving data with `adapt`

KernelAbstractions extends [Adapt.jl](https://github.com/JuliaGPU/Adapt.jl) so
that [`adapt(backend, x)`](@ref Adapt.adapt_storage(::Backend, ::Any)) moves the
arrays in `x` to `backend`, without the caller having to know the backend's
array type. Every backend **must** support this by extending
`Adapt.adapt_storage` for its backend type. The recommended definition delegates
to the backend's array type, so that `adapt(backend, x)` and
`adapt(BackendArray, x)` agree:

```julia
Adapt.adapt_storage(::CUDABackend, x) = adapt(CuArray, x)
```


## Launching `@kernel` kernels

KernelAbstractions launches [`@kernel`](@ref) kernels on any backend that implements
[KernelInterface](@ref kernelinterface): it partitions the `ndrange`, builds the kernel's
hidden context (a `KernelAbstractions.CompilerMetadata`), compiles the kernel with
[`KI.kernel_function`](@ref KernelInterface.kernel_function), tunes the workgroup size, and
launches it with [`KI.launch`](@ref KernelInterface.launch). A backend doesn't implement any
of that itself, but it needs KernelInterface's typed index queries and an N-d
[`KI.launch`](@ref KernelInterface.launch), and it must not override KernelAbstractions' index
functions (see below). [`@private`](@ref) storage is implemented by an overlay in
`GPUCompiler.SHARED_METHOD_TABLE`, so a GPUCompiler-based backend has to include that table:
it should return its method tables from `GPUCompiler.method_tables` rather than override
`GPUCompiler.method_table_view`. It **may** customize the launch through:

- [`KI.launch_configuration`](@ref KernelInterface.launch_configuration): the workgroup size
  used when the kernel has no static or given one. It receives the number of work-items in
  the `ndrange` as `nitems`, e.g. to prefer more workgroups over larger ones.
- [`KernelAbstractions.compiler_options`](@ref): compiler options for a kernel, e.g. a
  register hint derived from its static workgroup size.
- `Adapt.adapt_storage(::KernelAbstractions.ConstAdaptor, x)` for the backend's device
  arrays, which implements [`@Const`](@ref). KernelAbstractions marks `@Const` arguments
  when launching a kernel, and they are constified by the backend's argument conversion,
  on the host. That conversion, by [`KI.argconvert`](@ref KernelInterface.argconvert) as
  well as within [`KI.launch`](@ref KernelInterface.launch), **must** therefore use Adapt.jl
  to recurse into the arguments.

[`@index`](@ref) computes its indices from how a kernel was launched: on a grid with the
shape of the iteration space ([`NDLaunch`](@ref KernelAbstractions.NDLaunch), where the
dimensions past the third share the grid's z-dimension), which doesn't need any divisions
for the ids of the work-items, or on a 1-D grid
([`LinearLaunch`](@ref KernelAbstractions.LinearLaunch)). Either way it computes in a
narrow index type such as `Int32` when the iteration space fits, which is why the typed
[`KI.get_group_id`](@ref KernelInterface.get_group_id) and
[`KI.get_local_id`](@ref KernelInterface.get_local_id) queries have to compute in that type
too, as KernelInterface specifies. For the same reason, backends **must not** override
`__validindex` or the `__index_*` functions.

A backend can still implement `(obj::KernelAbstractions.Kernel{MyBackend})(args...; ndrange, workgroupsize)`
to launch kernels itself, e.g. while it is being ported to KernelInterface. That relies on
KernelAbstractions internals: it has to choose the launch with
[`select_launch`](@ref KernelAbstractions.select_launch), pass it to the kernel's context,
and tune the workgroup size with
[`launch_workgroupsize`](@ref KernelAbstractions.launch_workgroupsize), as the generic
launch in `src/backend_launch.jl` does.

Packages that customize the iteration space (with a custom `partition` and `expand`)
don't need to do anything for these launches: the index functions only compute the global
index directly for the iteration spaces KernelAbstractions creates itself, and call
`expand`, `in` and `linear_index` otherwise.

Packages with an `Adapt` rule for `CompilerMetadata` **must** preserve its `launch`, e.g. by
passing `launch = KernelAbstractions.__launch(ctx)` to the constructor. Otherwise the
kernel computes its indices as if it had been launched on a 1-D grid, which gives wrong
results for a kernel launched with an `NDLaunch`.

## Iteration spaces and the validity of work items

The context a backend passes to a kernel carries the blocked iteration space,
[`__iterspace(ctx)`](@ref KernelAbstractions.NDIteration.NDRange), and the
`ndrange` of the launch, `__ndrange(ctx)`. A backend must derive everything
about a work item from these two objects through three functions:

- [`expand(iterspace, groupidx, idx)`](@ref KernelAbstractions.NDIteration.expand)
  gives the `CartesianIndex` handled by work item `idx` of workgroup `groupidx`;
- `expand(iterspace, groupidx, idx) in __ndrange(ctx)` tells whether that work
  item has an index to handle, which is how `__validindex` must be implemented;
- [`linear_index(__ndrange(ctx), I)`](@ref KernelAbstractions.NDIteration.linear_index)
  gives the linear index of `I`.

A backend must not assume that `__ndrange(ctx)` is a `CartesianIndices` or that
`expand` is an affine map: the `mapping` field of the `NDRange` lets a package
define its own iteration space, for example a list of indices to visit, by
extending these functions for its mapping type. Overriding `__validindex` or
`__index_Global_Linear` for a generic `ctx` would bypass such an extension.
See [`NDRange`](@ref KernelAbstractions.NDIteration.NDRange) for the functions
a custom mapping has to define.

