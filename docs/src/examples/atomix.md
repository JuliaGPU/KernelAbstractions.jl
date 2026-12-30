# Atomic operations with Atomix.jl

In case the different kernels access the same memory locations, [race conditions](https://en.wikipedia.org/wiki/Race_condition) can occur.
KernelAbstractions uses  [Atomix.jl](https://github.com/JuliaConcurrent/Atomix.jl) to provide access to atomic memory operations.

## Race conditions

The following example demonstrates a common race condition:

```julia
using CUDA, KernelAbstractions, Atomix
using ImageShow, ImageIO


function index_fun(arr; backend=get_backend(arr))
	out = similar(arr)
	fill!(out, 0)
	kernel! = my_kernel!(backend)
	kernel!(out, arr, ndrange=(size(arr, 1), size(arr, 2)))
	return out
end

@kernel function my_kernel!(out, arr)
	i, j = @index(Global, NTuple)
	for k in 1:size(out, 1)
		out[k, i] += arr[i, j]
	end
end

img = zeros(Float32, (50, 50));
img[10:20, 10:20] .= 1;
img[35:45, 35:45] .= 2;


out = Array(index_fun(CuArray(img)));
simshow(out)
```
In principle, this kernel should just smears the values of the pixels along the first dimension. 

However, the different `out[k, i]` are accessed from multiple work-items and thus memory races can occur.
We need to ensure that the accumulate `+=` occurs atomically.

The resulting image has artifacts.

![Resulting Image has artifacts](../assets/atomix_broken.png)


## Fix with Atomix.jl
To fix this we need to mark the critical accesses with an `Atomix.@atomic`
```julia
function index_fun_fixed(arr; backend=get_backend(arr))
	out = similar(arr)
	fill!(out, 0)
	kernel! = my_kernel_fixed!(backend)
	kernel!(out, arr, ndrange=(size(arr, 1), size(arr, 2)))
	return out
end

@kernel function my_kernel_fixed!(out, arr)
	i, j = @index(Global, NTuple)
	for k in 1:size(out, 1)
		Atomix.@atomic out[k, i] += arr[i, j]
	end
end

out_fixed = Array(index_fun_fixed(CuArray(img)));
simshow(out_fixed)
```
This image is free of artifacts.

![Resulting image is correct.](../assets/atomix_correct.png)

## Supported operations

`@atomic` is lowered to the atomic intrinsics of the backend in use, so which
operations and element types work depends on the backend. If
`KernelAbstractions.supports_atomics(backend)` returns `true`, addition and
compare-and-swap (`@atomicreplace`) work on 32-bit integers and floats in global memory.
Most backends support all of the following operations on these types.

| Operation                                      | `Int32`, `UInt32` | `Float32` |
|:-----------------------------------------------|:-----------------:|:---------:|
| `@atomic A[i]`, `@atomic A[i] = x`             | ✓                 | ✓         |
| `@atomicswap A[i] = x`                         | ✓                 | ✓         |
| `@atomic A[i] += x`, `@atomic A[i] -= x`       | ✓                 | ✓         |
| `@atomic A[i] &= x`, `@atomic A[i] \|= x`, `@atomic A[i] ⊻= x` | ✓  |           |
| `@atomic max(A[i], x)`, `@atomic min(A[i], x)` | ✓                 | ✓         |
| `@atomicreplace A[i] expected => desired`      | ✓                 | ✓         |

Support for atomics on `Int64`, `UInt64` and `Float64` depends on the backend.
Even if both `supports_atomics` and `supports_float64` return `true`, the backend
may lack 64-bit atomics.

Not every backend has a native instruction for every entry in this table. For example,
CUDA has no floating-point atomic `max`/`min`. Atomix typically fills those gaps with a
compare-and-swap loop, which is slower under contention. Other update functions,
`@atomic f(A[i], x)` for an arbitrary binary `f`, take the same compare-and-swap path.

A memory ordering such as `@atomic :monotonic A[i] += x` is accepted everywhere.
On the CPU backend it is honored throughout; on GPU backends the read-modify-write
operations run with the backend's default ordering, and only atomic loads and
stores follow the requested one.
