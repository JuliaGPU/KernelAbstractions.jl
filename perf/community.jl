# Kernels of community packages (test/community.jl), launched as the packages launch them

include(joinpath(@__DIR__, "..", "test", "community.jl"))

# The first argument of every launch is its output
function community_bench(launch::L, kernel::K, sizes, args) where {L, K}
    initial = copy(first(args))
    f() = launch(BACKEND, kernel, sizes, args...)
    f()
    result = first(args)
    all(isfinite, reinterpret(Float64, vec(result))) && result != initial || error("wrong result")
    return measure(f, APPLICATION)
end

for case in COMMUNITY_CASES
    bench("applications/pocl/parallel/$(case.id)") do
        n = case.benchmark_scale
        community_bench(case.launch, case.kernel, case.sizes(n), case.args(Float64, n))
    end
end
