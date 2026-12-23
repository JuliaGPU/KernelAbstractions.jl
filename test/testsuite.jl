module Testsuite

using ..KernelAbstractions
import ..KernelAbstractions.KernelInterface as KI
using ..Test

# We can't add test-dependencies withouth breaking backend packages
const Pkg = Base.require(
    Base.PkgId(
        Base.UUID("44cfe95a-1eb2-52ea-b672-e2afdf69b78f"), "Pkg",
    ),
)

macro conditional_testset(name, skip_tests, expr)
    return esc(
        quote
            @testset $name begin
                if $name ∉ $skip_tests
                    $expr
                else
                    @test_skip false
                end
            end
        end,
    )
end

# Test cases that a backend may declare unsupported, as `(API, operation, element type)`
const optional_cases = ((:atomix, :add, Float64), (:atomix, :minmax, Float64))

# The reason to skip `case`, or `nothing` if it has to run. Mandatory cases always run.
skip_reason(case, unsupported_cases) =
    case in optional_cases ? Base.get(unsupported_cases, case, nothing) : nothing

# Run `f` in a test set, or record a skipped test if there is a reason to
function case_testset(f, name, case, unsupported_cases)
    reason = skip_reason(case, unsupported_cases)
    if reason === nothing
        @testset "$name" begin
            f()
        end
    else
        # test summaries only show the names of nested test sets when verbose
        @info "Skipping unsupported test case $case: $reason"
        @testset "$name: $reason" begin
            @test_skip false
        end
    end
    return
end


include("test.jl")
include("atomics.jl")
include("hostinterface.jl")
include("localmem.jl")
include("private.jl")
include("barriers.jl")
include("unroll.jl")
include("nditeration.jl")
include("offsets.jl")
include("launch.jl")
include("foreach_index.jl")
include("copyto.jl")
include("devices.jl")
include("print_test.jl")
include("examples.jl")
include("convert.jl")
include("specialfunctions.jl")
include("random.jl")
include("spawn.jl")
include("groupreduce.jl")

"""
    testsuite(backend, backend_str, backend_mod, AT, DAT;
              skip_tests=Set{String}(), unsupported_cases=Dict{Tuple, String}())

Run the KernelAbstractions tests for a backend with array type `AT` and device array type
`DAT`. Test sets named in `skip_tests` are skipped.

Use `unsupported_cases` to skip individual cases from `Testsuite.optional_cases`, each with
a reason that is shown in the test output. Any other case throws an `ArgumentError`.

```julia
unsupported_cases = Dict((:atomix, :minmax, Float64) => "no 64-bit compare-and-swap")
Testsuite.testsuite(
    MyBackend, "MyBackend", MyModule, MyArray, MyDeviceArray; unsupported_cases
)
```
"""
function testsuite(
        backend, backend_str, backend_mod, AT, DAT;
        skip_tests = Set{String}(), unsupported_cases::AbstractDict = Dict{Tuple, String}()
    )
    for (case, reason) in unsupported_cases
        # `isequal` also rejects cases that contain `missing`
        any(isequal(case), optional_cases) ||
            throw(ArgumentError("$case is not an optional test case"))
        reason isa AbstractString && !isempty(strip(reason)) ||
            throw(ArgumentError("$case needs a reason to be unsupported"))
    end

    @conditional_testset "Unittests" skip_tests begin
        unittest_testsuite(backend, backend_str, backend_mod, DAT; skip_tests)
    end

    @conditional_testset "Atomics" skip_tests begin
        atomics_testsuite(backend, AT; unsupported_cases)
    end

    @conditional_testset "SpecialFunctions" skip_tests begin
        specialfunctions_testsuite(backend)
    end

    @conditional_testset "HostInterface" skip_tests begin
        hostinterface_testsuite(backend, AT)
    end

    @conditional_testset "Localmem" skip_tests begin
        localmem_testsuite(backend, AT)
    end

    @conditional_testset "Private" skip_tests begin
        private_testsuite(backend, AT)
    end

    @conditional_testset "Barriers" skip_tests begin
        barrier_testsuite(backend, AT)
    end

    @conditional_testset "Unroll" skip_tests begin
        unroll_testsuite(backend, AT)
    end

    @testset "NDIteration" begin
        nditeration_testsuite()
    end

    @conditional_testset "Offsets" skip_tests begin
        offsets_testsuite(backend, AT)
    end

    @conditional_testset "Launch" skip_tests begin
        launch_testsuite(backend, AT; skip_tests)
    end

    @conditional_testset "foreach_index" skip_tests begin
        foreach_index_testsuite(backend, AT)
    end

    @conditional_testset "copyto!" skip_tests begin
        copyto_testsuite(backend, AT)
    end

    @conditional_testset "Devices" skip_tests begin
        devices_testsuite(backend)
    end

    @conditional_testset "Printing" skip_tests begin
        printing_testsuite(backend)
    end

    @conditional_testset "Convert" skip_tests begin
        convert_testsuite(backend, AT)
    end

    @conditional_testset "Examples" skip_tests begin
        examples_testsuite(backend, backend_str)
    end

    @conditional_testset "Random" skip_tests begin
        random_testsuite(backend)
    end

    @conditional_testset "Spawn" skip_tests begin
        spawn_testsuite(backend, AT)
    end

    @conditional_testset "Group reductions" skip_tests begin
        groupreduce_testsuite(backend, AT)
    end

    return
end

end
