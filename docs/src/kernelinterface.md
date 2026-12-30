# [KernelInterface](@id kernelinterface)

```@meta
CurrentModule = KernelInterface
```

`KernelInterface` (conventionally imported as `KI`) is the low-level API that
backends implement, and that `KernelAbstractions` builds its higher-level kernel
language on top of.

It ships as a standalone package under `lib/KernelInterface` with **no
dependencies outside the standard library**, so a backend can implement the
interface without taking on `KernelAbstractions` or its compiler stack:

```julia
using KernelInterface
const KI = KernelInterface
```

`KernelAbstractions` re-exports it, so `KernelAbstractions.KernelInterface` and
`KernelAbstractions.KI` refer to the same module. This includes the
[`Backend`](@ref) type hierarchy and the host-side management API: these are
defined here in `KernelInterface`, and `KernelAbstractions.Backend`,
`KernelAbstractions.allocate`, `KernelAbstractions.synchronize` and so on are
the same objects, so user code keeps using them through `KernelAbstractions`
unchanged.

!!! compat "KernelAbstractions 0.10"
    This only holds for KernelAbstractions 0.10 and later. KernelAbstractions
    0.9 predates `KernelInterface` and defines its own `Backend`, `allocate`,
    `synchronize`, etc. — those are **different** functions and types from the
    `KernelInterface` ones. Methods added to one are not seen by the other, so
    a backend targeting both must implement both. KernelAbstractions 0.10 is
    based on KernelInterface, so any KernelInterface functionality does not need
    to be reimplemented for KernelAbstractions.

!!! note
    Most of the device-side functions below are stubs with no methods. They
    exist so that backends can add device-side implementations with
    `GPUCompiler.@device_override`, and so kernels can call them generically.
    Calling one without a backend that implements it is a `MethodError`.

```@docs
KernelInterface
```

## Semantics

A few rules hold throughout the interface:

- **Execution is task-local.** A backend value (e.g. `CUDABackend()`) identifies a
  backend and its configuration, such as compiler options. Each Julia task has an active
  device per backend (selected with [`device!`](@ref), which affects no other task) and a
  queue on it. Host-side queries and compilation use the active device, allocations go to
  it, and copies and launches go to the calling task's queue. [`synchronize`](@ref) waits for that queue,
  and [`record_event`](@ref)/[`wait_event`](@ref) order work across queues. Switching
  devices doesn't synchronize.
- **Compiled kernels belong to a device.** Queries on a [`Kernel`](@ref)
  ([`max_work_group_size`](@ref), [`launch_configuration`](@ref)) answer for the device it
  was compiled for. Launching it after switching to another device either works or
  throws, but never runs on the wrong device.
- **Indices are 1-based**, and `x` is the fastest-varying dimension.
- **Capabilities default to "unsupported".** A backend that doesn't implement a
  `supports_*` query never claims support.

## Contract

What a backend implements, at a glance. The docstrings below have the details.

| | Required | Optional (fallback) |
|---|---|---|
| **Backend** | subtype [`Backend`](@ref); [`get_backend`](@ref) for its array type | |
| **Memory** | [`allocate`](@ref), [`copyto!`](@ref) | `allocate(...; unified=true)` (throws), [`pagelock!`](@ref) (`missing`), [`unsafe_free!`](@ref) (no-op) |
| **Execution** | [`synchronize`](@ref) (cooperative) | [`record_event`](@ref)/[`wait_event`](@ref) (synchronize), [`priority!`](@ref) (no-op) |
| **Graphs** | | [`supports_graphs`](@ref) (`false`); if it returns `true`: [`capture_graph`](@ref), [`launch_graph`](@ref), and [`update_graph`](@ref) (records from scratch) |
| **Devices** | with more than one device: [`ndevices`](@ref), [`device`](@ref), [`device!`](@ref), `device(backend, A)` | all four (a single device) |
| **Queries** | [`max_work_group_size`](@ref) (for the backend and for a kernel), [`max_work_group_dims`](@ref), [`max_num_groups`](@ref) | [`launch_configuration`](@ref) (the limit), [`multiprocessor_count`](@ref) (0), [`functional`](@ref) (`missing`), [`versioninfo`](@ref) |
| **Capabilities** | | [`supports_float64`](@ref), [`supports_atomics`](@ref), [`supports_unified`](@ref), [`supports_subgroups`](@ref), [`supports_linear_subgroups`](@ref), [`supports_independent_subgroups`](@ref), [`supports_partitionable_subgroups`](@ref) (all `false`), [`supports_shuffle`](@ref) (`false` unless derived from the natively supported types, see its docstring) |
| **Compilation** | [`argconvert`](@ref), [`kernel_function`](@ref), [`launch`](@ref) | |
| **Device** | [`get_local_id`](@ref), [`get_group_id`](@ref), [`get_local_size`](@ref), [`get_num_groups`](@ref), [`localmemory`](@ref), [`barrier`](@ref) | [`get_global_id`](@ref), [`get_global_size`](@ref) (derived from the primitive queries), [`_print`](@ref KernelInterface._print) (host `print`) |
| **Sub-groups** | the operations covered by [`supports_subgroups`](@ref) and [`supports_shuffle`](@ref), if the backend reports them | [`sub_group_sizes`](@ref) (`()`), the reductions and scans, the functions with a `width`, and shuffles of types without native support (see [Sub-groups](@ref ki_subgroups)) |

Everything else, such as [`zeros`](@ref KernelInterface.zeros), [`ones`](@ref KernelInterface.ones),
the launch-keyword handling of [`Kernel`](@ref) and [`@launch`](@ref KernelInterface.@launch),
is generic and not meant to be overridden.

### Versioning

- Required methods only change in breaking releases (0.x → 0.x+1).
- Optional methods can be added in any release, with a fallback that is conservative:
  never claiming support, never wrong. Tests for them pass on the fallback, or are gated
  on a capability query.
- A patch release may add tests of behavior that was already specified; tests for newly
  specified behavior are new obligations and wait for a breaking release.

Backends test themselves against the contract with the testsuite in
`lib/KernelInterface/test`:

```julia
import KernelInterface
using Test
include(joinpath(pkgdir(KernelInterface), "test", "testsuite.jl"))
Testsuite.testsuite(MyBackend(), MyArray)
```

### Upgrading from KernelInterface 0.4

`KI.sub_group_size(backend)` now throws. Its replacement depends on where the width is needed:

- **On the device**, use [`get_max_sub_group_size`](@ref).
- **On the host**, choose a width from [`sub_group_sizes`](@ref) and request it when compiling
  the kernel. If the tuple is empty, use an implementation that doesn't need the width on the
  host.

For example, a reduction that takes a `Val(W)` changes from

```julia
W = KI.sub_group_size(backend)
KI.@launch backend reduce_kernel(out, a, Val(W))
```

to

```julia
sizes = KI.sub_group_sizes(backend)
isempty(sizes) && return generic_reduce(out, a)
W = first(sizes)
KI.@launch backend sub_group_size=W reduce_kernel(out, a, Val(W))
```

**Backends** remove their `sub_group_size` method, accept the `sub_group_size` keyword in
[`kernel_function`](@ref), and implement [`sub_group_sizes`](@ref) if they can guarantee a
width.

## Backend hierarchy

Backends subtype [`Backend`](@ref), and everything else in the interface dispatches on
that type. It and the host-side management functions below are re-exported by
`KernelAbstractions`, so their canonical docstrings are on the
[API page](@ref api_backends_arrays).

```@docs; canonical=false
Backend
get_backend
```

## Device-side API

These are called from inside a kernel. A backend provides each one with

```julia
@device_override KI.get_local_id(::Type{T}) where {T} = ...
```

along with the corresponding on-device functionality.

### Indexing

All index queries are **1-based** and return a named tuple of `x`, `y` and `z`
components. They take an optional integer type `T` for the components, defaulting
to `Int`, so a kernel can request e.g. `Int32` indices with
`KI.get_global_id(Int32)`. The operands are converted to `T` before any arithmetic,
and the result is the exact value modulo `T`: a query never throws, and a value that
doesn't fit wraps around, as with `x % T`.

Backends implement the four primitive queries. [`get_global_id`](@ref) and
[`get_global_size`](@ref) have fallbacks derived from them, which backends with a native
builtin (e.g. SPIR-V and Metal) should override.

```@docs
get_local_id
get_group_id
get_local_size
get_num_groups
get_global_id
get_global_size
```

### [Sub-groups](@id ki_subgroups)

On devices with [`supports_subgroups`](@ref), a work-group is divided into sub-groups of at
most `W` work-items, the width that [`get_max_sub_group_size`](@ref) returns.
[`sub_group_sizes`](@ref) describes how it is chosen. In every work-group:

- each work-item has a unique `(get_sub_group_id(), get_sub_group_local_id())` pair, which
  doesn't change during the kernel;
- the sub-group ids are `1:get_num_sub_groups()`, and the lanes of a sub-group are
  `1:get_sub_group_size()`.

Which work-items form a sub-group is **not specified**: it differs between APIs, devices and
work-group shapes. For example, Intel's CPU OpenCL runtime forms sub-groups per row of a
multi-dimensional work-group, so that a 33×2 work-group consists of four sub-groups of 32, 1,
32 and 1 work-items. In particular, [`get_num_sub_groups`](@ref) can be larger than
`cld(prod(get_local_size()), W)`. Storage for a value per sub-group has to be sized for up to
one sub-group per work-item, and code combining those values has to use
`get_num_sub_groups()` rather than compute the count.

A sub-group is partial when it has fewer work-items than the width: the lanes
`get_sub_group_size()+1:W` have no work-item. Shuffles from those lanes give unspecified
values, and the votes, [`sub_group_reduce`](@ref) and the scans only take the work-items of
the sub-group into account.

Backends that guarantee more say so with these queries:

- [`supports_linear_subgroups`](@ref): sub-groups consist of consecutive work-items, for the
  work-group shapes its docstring lists. A stencil that shuffles values between neighbours
  needs this. A reduction that stores one result per sub-group doesn't: it can use
  `get_sub_group_id()` and `get_num_sub_groups()`.
- [`supports_independent_subgroups`](@ref): the communication functions (shuffles, votes,
  collectives and [`sub_group_barrier`](@ref)) can be executed in control flow that is uniform
  over each sub-group, but differs between the sub-groups of a work-group, e.g. a loop whose
  trip count depends on the sub-group, or after an early `return` of whole sub-groups.
  Otherwise, all sub-groups of a work-group have to execute the same communication
  functions in the same order.
- [`supports_partitionable_subgroups`](@ref): a sub-group can be partitioned into segments that
  diverge independently. The communication functions with a `width` work on segments of
  `width` consecutive lanes; all work-items of a segment have to execute them together, but
  different segments of a sub-group may take different branches or loop a different number of
  times. Implies `supports_independent_subgroups`.

| Backend | `supports_linear_subgroups` | `supports_independent_subgroups` | `supports_partitionable_subgroups` |
|---|---|---|---|
| CUDA, AMDGPU | `true` | `true` | `true` |
| Metal | `true` (not specified by Metal, but tested) | `true` | `true`: Apple GPUs execute a SIMD-group in lock-step, so the barrier for a segment is a SIMD-group-scope fence (not specified by Metal, but validated on M1 and M3) |
| oneAPI | `true` | `true` | `true`: Intel GPUs execute a sub-group as the SIMD lanes of one hardware thread, so the barrier for a segment is a sub-group-scope fence |
| OpenCL.jl | on PoCL and Intel's runtimes, which form them linearly | `true`, except on PoCL and Intel's CPU runtime | on Intel's GPU runtime only, as with oneAPI |
| KernelAbstractions' POCL backend | `true` | `false`: sub-group operations are work-group barriers | `false` |

Unless sub-groups are partitionable, the functions with a `width` need the whole sub-group, like
the others: all its work-items have to execute them together, not in a branch that only some
of its lanes take. Without independent sub-groups, all sub-groups of the work-group have to
execute the same communication functions in the same order. The id and size queries can be
used anywhere.

#### [Choosing the width](@id ki_subgroup_width)

Requesting a width can improve performance, even if the host doesn't need to know it. Which
width is fastest depends on the kernel and the device. Intel GPUs, for example, can run
sub-groups of 8, 16 or 32 work-items. A narrower sub-group can leave more registers per
work-item and avoid spills, while a wider one can be faster for kernels that do little work
per work-item.

See [`sub_group_sizes`](@ref) for the guarantee and an example, and
[Launching kernels](@ref) for how a `@kernel` requests a width.

!!! note "Kernel languages"
    The sub-group functions are meant for kernels written against KernelInterface, and for
    kernel languages built on it. A kernel is either a KernelInterface kernel or a
    KernelAbstractions `@kernel`, never a mix: `@kernel` adds padding work-items to partial
    work-groups, which skip the kernel's body, so KernelInterface's sub-group functions called
    in a `@kernel` aren't reached by all work-items. A `@kernel` uses KernelAbstractions'
    collectives instead, e.g. [`@groupreduce`](@ref KernelAbstractions.@groupreduce). Host
    code may use the queries of both.

```@docs
get_sub_group_size
get_max_sub_group_size
get_num_sub_groups
get_sub_group_id
get_sub_group_local_id
```

### Barriers

```@docs
barrier
barrier(::MemFenceFlags)
MemFenceFlags
LOCAL_MEM_FENCE
GLOBAL_MEM_FENCE
sub_group_barrier
sub_group_barrier(::Integer)
```

### Memory

```@docs
localmemory
```

### Communication

The shuffles, votes and collectives below don't synchronize accesses to local or global
memory. When a work-item reads memory that another one of its sub-group wrote, put a
[`sub_group_barrier`](@ref) between the write and the read, or
[`sub_group_barrier(width)`](@ref sub_group_barrier(::Integer)) within a segment.

```@docs
shfl
shfl_down
shfl_up
shfl_xor
shfl(::Any, ::Integer, ::Integer)
sub_group_any
sub_group_all
sub_group_ballot
sub_group_ballot(::Bool, ::Integer)
sub_group_reduce
sub_group_scan
sub_group_exclusive_scan
sub_group_reduce(::Any, ::Any, ::Integer)
```

### Printing

```@docs
KernelInterface._print
```

`_print` is the one device-side function with a working host fallback: it prints
its arguments with `Base.print`, unwrapping any `Val`-wrapped literals. That is
what makes [`KernelAbstractions.@print`](@ref) usable outside of a kernel.

## Host-side API

### Memory

```@docs; canonical=false
allocate
KernelInterface.zeros
KernelInterface.ones
copyto!
pagelock!
unsafe_free!
```

### Execution

```@docs; canonical=false
synchronize
record_event
wait_event
priority!
```

### Graphs

A backend that supports graphs records the work of a function once and replays it with
less host overhead, through [`capture`](@ref), [`update!`](@ref) and [`@captured`](@ref)
(see the [API page](@ref api_graphs)). It implements these hooks; without them, those
functions run the function eagerly instead.

```@docs; canonical=false
supports_graphs
```

```@docs
capture_graph
launch_graph
update_graph
```

### Device management

```@docs; canonical=false
device
ndevices
device!
```

### Capability queries

```@docs; canonical=false
functional
versioninfo
supports_unified
supports_atomics
supports_float64
```

```@docs
supports_subgroups
supports_linear_subgroups
supports_independent_subgroups
supports_partitionable_subgroups
supports_shuffle
```

### Limits

```@docs
max_work_group_size
launch_configuration
max_work_group_dims
max_num_groups
sub_group_sizes
multiprocessor_count
```

### Compilation and launching

```@docs
Kernel
kernel_function
argconvert
launch
KernelInterface.@launch
```

## Implementing a backend

A backend implements the required methods from the [contract](@ref Contract), and those
optional methods where it can do better than the fallback. In particular:

1. Define a backend type subtyping [`Backend`](@ref), and implement [`get_backend`](@ref)
   for its array type.
2. Extend `Adapt.adapt_storage(::NewBackend, x)` so that
   [`adapt(backend, x)`](@ref Adapt.adapt_storage(::Backend, ::Any)) moves
   data to the backend, preferably by delegating to its array type:
   `Adapt.adapt_storage(::NewBackend, x) = adapt(NewArray, x)`.
3. Implement [`kernel_function`](@ref), which receives the unconverted callable, and
   returns a [`Kernel`](@ref) that holds the backend value it was given and keeps that
   callable alive. Also implement [`launch`](@ref), which receives an already validated
   `NTuple{3, Int}` of work-groups and of work-items, and the arguments as a tuple. Pass
   that tuple on to the native launcher rather than splatting it: Julia doesn't turn a
   splat of more than 32 elements into a direct call, so kernels with many arguments would
   be slow to launch. For the PoCL backend, whose kernels hold the compiled kernel and the
   callable, `launch` is
   ```julia
   function KI.launch(k::KI.Kernel{POCLBackend}, groups::Dims{3}, items::Dims{3}, args::Tuple)
       f = k.kern.f
       GC.@preserve f POCL.launch_and_wait(
           k.kern.kernel, args; local_size = items, global_size = groups .* items
       )
       return nothing
   end
   ```
4. Compute the typed index queries with `% T`, not `T(x)`: a checked conversion leaves
   an error branch in every kernel.
5. To support sub-groups, implement [`supports_subgroups`](@ref) and the device functions the
   [contract](@ref Contract) requires, and [`sub_group_sizes`](@ref) if the backend can
   guarantee a width.

   If the hardware has shuffles, implement them for the primitive types it shuffles natively,
   including `UInt32`, and report those with [`supports_shuffle`](@ref). KernelInterface
   shuffles other primitive types as `UInt32` or `UInt64` words, and packs structs into `UInt32`
   words. It also provides the reductions, scans and functions with a `width`; override those
   where a native implementation helps, keeping their documented results.

   Report linear, independent and partitionable sub-groups only when the backend guarantees
   them. Partitionable sub-groups need every function with a `width`,
   including [`sub_group_barrier(width)`](@ref sub_group_barrier(::Integer)), to work when
   only that segment executes it. Without a barrier for part of a sub-group, as in OpenCL
   and Metal, that can rest on a hardware execution model, such as sub-groups that run in
   lock-step, combined with a fence. Base these guarantees on the API or the hardware, not
   on the testsuite passing: it checks the layout and divergent control flow, but can't
   prove them.

The PoCL backend in `src/pocl/backend.jl` is a complete worked example.

See also the [notes for backend implementations](@ref implementations_notes).
