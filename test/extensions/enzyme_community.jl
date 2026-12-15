# The Enzyme extension on kernels of community packages (test/community.jl): each launch is
# differentiated in forward and in reverse mode and checked against central finite
# differences, as the cells of the feature matrix (enzyme_matrix.jl) are, which has to be
# included first. `Float64` only: the finite differences of `Float32` are too coarse for
# the branches of these kernels.
#
# A back end passes the cells that are known to fail as `broken` and the ones that cannot
# be run as `skipped`. `enzyme_community_status` prints the outcome of every cell.

include(joinpath(@__DIR__, "..", "community.jl"))
# The volume integrals of Trixi.jl, which are benchmarks as well
include(joinpath(@__DIR__, "..", "..", "perf", "dgsem.jl"))

function community_dgsem_args(::Type{T}, operator) where {T}
    data = dgsem_data(CPU(), T, Val(2), 4, 4)
    return (zeros(T, size(data.u)), Array(data.u), Array(getproperty(data, operator)), Array(data.Ja), Val(4), Val(2))
end

const COMMUNITY_DGSEM = (
    MatrixCell(
        "trixi/volume-integral-weak-form", matrix_launch_grouped, dgsem_weak_element!, (4, 64),
        T -> community_dgsem_args(T, :D)
    ),
    MatrixCell(
        "trixi/volume-integral-flux-differencing", matrix_launch_grouped, dgsem_fluxdiff_node!,
        ((4, 4, 4), (4, 4, 2)), T -> community_dgsem_args(T, :Ds)
    ),
)

community_cell(case::CommunityCase) = MatrixCell(
    case.id, case.launch, case.kernel, case.sizes(case.test_scale), T -> case.args(T, case.test_scale);
    case.active
)

# The cells as `(; group, name, mode, T, check)`, grouped by package
function community_cases(backend, ArrayT, ::Type{T}) where {T}
    cases = NamedTuple[]
    for cell in (map(community_cell, COMMUNITY_CASES)..., COMMUNITY_DGSEM...)
        group = first(split(cell.name, '/'))
        push!(cases, (; group, cell.name, mode = "forward", T, check = () -> matrix_forward(cell, backend, ArrayT, T)))
        push!(cases, (; group, cell.name, mode = "reverse", T, check = () -> matrix_reverse(cell, backend, ArrayT, T)))
    end
    return cases
end

"""
    enzyme_community_testsuite(backend, ArrayT; broken, skipped)

Differentiate the kernels of community packages. `broken` and `skipped` are as for
`enzyme_matrix_testsuite`, with the names of test/community.jl.
"""
function enzyme_community_testsuite(
        backend, ArrayT; broken = Dict{Tuple, String}(), skipped = Dict{Tuple, String}(),
    )
    return matrix_test(community_cases(backend, ArrayT, Float64), broken, skipped)
end

"""
    enzyme_community_status(backend, ArrayT; skipped, io)

Differentiate the kernels of community packages and print the outcome of each.
"""
function enzyme_community_status(backend, ArrayT; skipped = Dict{Tuple, String}(), io = stdout)
    return matrix_status(community_cases(backend, ArrayT, Float64), skipped, io)
end

# The cells that fail on the CPU back end (PoCL), and the ones that cannot be run on it.
# Measured with Enzyme 0.13.223 on Julia 1.10, 1.12 and 1.13, with `Active` kernel arguments
# supported (#979).
const POCL_ENZYME_COMMUNITY_BROKEN = Dict{Tuple, String}()
const POCL_ENZYME_COMMUNITY_SKIPPED = Dict{Tuple, String}()

# The augmented forward pass allocates the memory that it saves values for the reverse pass
# in, for the loops whose trip count is not a constant (#988)
let loops = (
        "molly/neighbor-loop", "molly/neighbor-loop-bounded", "borispushers/trace", "diffeqgpu/ode-solve",
    )
    # and, from Julia 1.12 on, for the atomic updates
    atomics = VERSION >= v"1.12" ? ("molly/pairwise-force", "molly/pairwise-energy") : ()
    for name in (loops..., atomics...)
        if isdefined(Enzyme.EnzymeCore, :set_preallocated_tape)
            # The rule allocates that memory before the launch, where it can tell its size
            POCL_ENZYME_COMMUNITY_SKIPPED[(name, "reverse")] = "not measured with a preallocated tape"
        else
            POCL_ENZYME_COMMUNITY_BROKEN[(name, "reverse")] = "call to malloc, calloc or realloc"
        end
    end
end

# The closure holds arrays and a floating-point number. (Its loops have trip counts that
# depend on the data, as the ones above.)
POCL_ENZYME_COMMUNITY_BROKEN[("trixiparticles/summation-density", "reverse")] =
    "MethodError when the MixedDuplicated closure is converted for the back end"

# `muladd` is the OpenCL built-in `fma`, which has no derivative (EnzymeAD/Enzyme.jl#4132).
# Before Julia 1.12, the code that Enzyme generates to report that fails the LLVM verifier,
# which aborts the process.
let table = VERSION < v"1.12" ? POCL_ENZYME_COMMUNITY_SKIPPED : POCL_ENZYME_COMMUNITY_BROKEN
    for cell in COMMUNITY_DGSEM
        table[(cell.name,)] = "no derivative for the math built-in fma (EnzymeAD/Enzyme.jl#4132)"
    end
end
