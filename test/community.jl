# Kernels of community packages, reduced to what a stand-alone file can hold: the kernel, the
# functions it calls, the types of its arguments and the way the package launches it. The
# physics is simplified where it does not change the structure of the kernel, and each
# section says how.
#
# `COMMUNITY_CASES` lists a launch of every kernel with data of a size that the user picks.
# The tests of the Enzyme extension (test/extensions/enzyme_community.jl) differentiate
# them, and the benchmarks (perf/community.jl) time them.
#
# The kernels avoid `sqrt` and the other math built-ins, which the feature matrix of the
# Enzyme extension covers on their own.

using KernelAbstractions
using KernelAbstractions: @atomic
using StaticArrays: SVector

# A launch `launch(backend, kernel, sizes(n), args(T, n)...)` of a kernel for a scale `n`
# and a floating-point type `T`. `args` builds the arguments on the host.
struct CommunityCase
    id::String  # `package/kernel`
    launch::Any
    kernel::Any
    sizes::Any
    args::Any
    test_scale::Int
    benchmark_scale::Int
    active::Tuple  # the positions of the scalar arguments to differentiate with respect to
end
CommunityCase(id, launch, kernel, sizes, args, test_scale, benchmark_scale) =
    CommunityCase(id, launch, kernel, sizes, args, test_scale, benchmark_scale, ())

# Deterministic values in `(lo, hi)` without a pattern along any dimension
community_data(::Type{T}, dims::Integer...; lo = 0.1, hi = 0.9, phase = 0.0) where {T} =
    T[lo + (hi - lo) * mod(0.6180339887498949 * i + phase, 1) for i in LinearIndices(dims)]

function community_launch(backend, kernel!, ndrange, args...)
    kernel!(backend)(args...; ndrange)
    KernelAbstractions.synchronize(backend)
    return
end

# `sizes` is `(ndrange, workgroupsize)`
function community_launch_grouped(backend, kernel!, sizes, args...)
    kernel!(backend, sizes[2])(args...; ndrange = sizes[1])
    KernelAbstractions.synchronize(backend)
    return
end

# The ndrange is fixed when the kernel is constructed
function community_launch_static(backend, kernel!, sizes, args...)
    kernel!(backend, sizes[2], sizes[1])(args...)
    KernelAbstractions.synchronize(backend)
    return
end


## Oceananigans.jl
#
# Every kernel is launched with a static workgroupsize and ndrange, and with a workgroup
# that spans the first dimension. Oceananigans.jl shifts the indices by the width of the
# halo with offset arrays and an offset ndrange; here the kernels add the width.

# src/Fields/broadcasting_abstract_fields.jl: `dest .= f.(fields...)` passes the lazy
# `Broadcasted` object to the kernel
@kernel function oceananigans_broadcast_kernel!(dest, bc)
    i, j, k = @index(Global, NTuple)
    @inbounds dest[i, j, k] = bc[i, j, k]
end

function oceananigans_launch_broadcast(backend, kernel!, sizes, dest, a, b)
    bc = Broadcast.instantiate(Broadcast.broadcasted((a, b) -> a * b + 2 * a, a, b))
    kernel!(backend, sizes[2], sizes[1])(dest, convert(Broadcast.Broadcasted{Nothing}, bc))
    KernelAbstractions.synchronize(backend)
    return
end

# src/BoundaryConditions/fill_halo_regions_periodic.jl: `c` is the parent array of a field
# with `N` interior points and `H` halo points in the first dimension
@kernel function oceananigans_fill_periodic_west_and_east_halo!(c, ::Val{N}, ::Val{H}) where {N, H}
    j, k = @index(Global, NTuple)
    @inbounds for i in 1:H
        c[i, j, k] = c[N + i, j, k] # west
        c[N + H + i, j, k] = c[H + i, j, k] # east
    end
end

struct OceananigansGrid{T}
    Δx::T
    Δy::T
    Δz::T
    H::Int
end

struct OceananigansScalarDiffusivity{T}
    κ::T
end

# Divergence of the advective flux of `c`, centered and of second order
@inline function oceananigans_div_Uc(i, j, k, grid, U, c)
    @inbounds begin
        x = U.u[i + 1, j, k] * (c[i, j, k] + c[i + 1, j, k]) - U.u[i, j, k] * (c[i - 1, j, k] + c[i, j, k])
        y = U.v[i, j + 1, k] * (c[i, j, k] + c[i, j + 1, k]) - U.v[i, j, k] * (c[i, j - 1, k] + c[i, j, k])
        z = U.w[i, j, k + 1] * (c[i, j, k] + c[i, j, k + 1]) - U.w[i, j, k] * (c[i, j, k - 1] + c[i, j, k])
    end
    return x / (2 * grid.Δx) + y / (2 * grid.Δy) + z / (2 * grid.Δz)
end

@inline function oceananigans_∇²(i, j, k, grid, c)
    @inbounds begin
        x = c[i + 1, j, k] - 2 * c[i, j, k] + c[i - 1, j, k]
        y = c[i, j + 1, k] - 2 * c[i, j, k] + c[i, j - 1, k]
        z = c[i, j, k + 1] - 2 * c[i, j, k] + c[i, j, k - 1]
    end
    return x / grid.Δx^2 + y / grid.Δy^2 + z / grid.Δz^2
end

@inline oceananigans_tracer_tendency(i, j, k, grid, closure, velocities, c) =
    closure.κ * oceananigans_∇²(i, j, k, grid, c) - oceananigans_div_Uc(i, j, k, grid, velocities, c)

# src/Models/NonhydrostaticModels/compute_nonhydrostatic_tendencies.jl: the tendency of a
# tracer from structs of parameters (a grid with a halo of `H` points, a diffusivity) and
# named tuples of fields
@kernel function oceananigans_compute_Gc!(Gc, grid, closure, velocities, tracers)
    i, j, k = @index(Global, NTuple)
    i, j, k = i + grid.H, j + grid.H, k + grid.H
    @inbounds Gc[i, j, k] = oceananigans_tracer_tendency(i, j, k, grid, closure, velocities, tracers.c)
end

function oceananigans_tendency_args(::Type{T}, n) where {T}
    N = n + 2
    grid = OceananigansGrid{T}(0.5, 0.4, 0.25, 1)
    velocities = (;
        u = community_data(T, N, N, N; lo = -0.5, hi = 0.5),
        v = community_data(T, N, N, N; lo = -0.5, hi = 0.5, phase = 0.3),
        w = community_data(T, N, N, N; lo = -0.5, hi = 0.5, phase = 0.7),
    )
    tracers = (; c = community_data(T, N, N, N; phase = 0.1))
    return (zeros(T, N, N, N), grid, OceananigansScalarDiffusivity{T}(0.1), velocities, tracers)
end


## Molly.jl
#
# src/kernels.jl. Coordinates are a vector of static vectors, atoms a vector of structs,
# and the forces of a pair are added to both of its atoms with atomic updates. The atoms
# store `√ϵ`, where Molly.jl takes the root of the product in the kernel.

struct MollyAtom{T}
    σ::T
    sqrt_ϵ::T
end

struct MollyCubicBoundary{T}
    side_length::T
end

struct MollyLennardJones{T}
    cutoff²::T
end

# The displacement between the closest periodic images
@inline function molly_vector(c1, c2, boundary)
    dr = c2 - c1
    return dr - boundary.side_length * round.(dr / boundary.side_length)
end

@inline function molly_lennard_jones(inter, dr, atom_i, atom_j)
    r² = sum(abs2, dr)
    σ = (atom_i.σ + atom_j.σ) / 2
    ϵ = atom_i.sqrt_ϵ * atom_j.sqrt_ϵ
    six = (σ^2 / r²)^3
    inside = r² <= inter.cutoff²
    force = ifelse(inside, 24 * ϵ / r² * (2 * six^2 - six), zero(r²))
    energy = ifelse(inside, 4 * ϵ * (six^2 - six), zero(r²))
    return force, energy
end

@kernel inbounds = true function molly_pairwise_force_kernel_nl!(
        fs_mat, @Const(coords), @Const(atoms), boundary, inters, @Const(neighbors), ::Val{D}
    ) where {D}
    inter_i = @index(Global, Linear)

    if inter_i <= length(neighbors)
        i, j, special = neighbors[inter_i]
        dr = molly_vector(coords[i], coords[j], boundary)
        force, _ = molly_lennard_jones(inters, dr, atoms[i], atoms[j])
        f = (special ? force / 2 : force) * dr
        for dim in 1:D
            fval = f[dim]
            @atomic fs_mat[dim, i] += -fval
            @atomic fs_mat[dim, j] += fval
        end
    end
end

# The energies are accumulated in the slots of `energy`, which the host sums. Their number
# is a power of two.
@kernel inbounds = true function molly_pairwise_pe_kernel!(
        energy, @Const(coords), @Const(atoms), boundary, inters, @Const(neighbors)
    )
    inter_i = @index(Global, Linear)

    if inter_i <= length(neighbors)
        i, j, special = neighbors[inter_i]
        dr = molly_vector(coords[i], coords[j], boundary)
        _, pe = molly_lennard_jones(inters, dr, atoms[i], atoms[j])
        @atomic energy[(inter_i - 1) & (length(energy) - 1) + 1] += special ? pe / 2 : pe
    end
end

# `n^3` atoms close to the points of a cubic lattice in a periodic box, and the pairs within
# 1.25 times the cut-off. The pairs within 3% of the cut-off are left out, where the force
# has a jump that a finite difference would step over.
function molly_system(::Type{T}, n) where {T}
    n >= 5 || error("the box has to be wider than twice the reach of the neighbour list")
    cutoff = T(1.6)
    lattice = CartesianIndices((n, n, n))
    linear = LinearIndices(lattice)
    jitter = community_data(T, 3, n^3; lo = -0.1, hi = 0.1)
    coords = [SVector{3, T}(Tuple(lattice[a]) .- T(0.5)) + SVector{3, T}(jitter[1, a], jitter[2, a], jitter[3, a]) for a in 1:(n^3)]
    σ = community_data(T, n^3; lo = 0.8, hi = 0.9, phase = 0.2)
    sqrt_ϵ = community_data(T, n^3; lo = 0.9, hi = 1.1, phase = 0.6)
    atoms = [MollyAtom{T}(σ[a], sqrt_ϵ[a]) for a in 1:(n^3)]
    boundary = MollyCubicBoundary{T}(n)
    neighbors = Tuple{Int32, Int32, Bool}[]
    for a in lattice, offset in CartesianIndices((-2:2, -2:2, -2:2))
        i, j = linear[a], linear[CartesianIndex(mod1.(Tuple(a + offset), n))]
        i < j || continue
        r = sqrt(sum(abs2, molly_vector(coords[i], coords[j], boundary)))
        (r < 0.97 * cutoff || 1.03 * cutoff < r < 1.25 * cutoff) || continue
        push!(neighbors, (i, j, (i + j) % 7 == 0))
    end
    return (; coords, atoms, boundary, inters = MollyLennardJones{T}(cutoff^2), neighbors)
end

function molly_force_args(::Type{T}, n) where {T}
    sys = molly_system(T, n)
    return (zeros(T, 3, n^3), sys.coords, sys.atoms, sys.boundary, sys.inters, sys.neighbors, Val(3))
end

function molly_pe_args(::Type{T}, n) where {T}
    sys = molly_system(T, n)
    return (zeros(T, 16), sys.coords, sys.atoms, sys.boundary, sys.inters, sys.neighbors)
end

molly_neighbor_count(n) = length(molly_system(Float32, n).neighbors)

# The loop over the neighbours of an atom of JuliaGPU/KernelAbstractions.jl#988, whose trip
# count is loaded per work-item
@kernel function molly_neighbor_loop!(y, @Const(x), @Const(n))
    i = @index(Global, Linear)
    s = zero(eltype(y))
    for j in 1:n[i]
        s += x[j]^2
    end
    y[i] = s
end

# The same with an upper limit `N` of the trip counts
@kernel function molly_neighbor_loop_bounded!(y, @Const(x), @Const(n), N)
    i = @index(Global, Linear)
    s = zero(eltype(y))
    for j in 1:N
        j > n[i] && continue
        s += x[j]^2
    end
    y[i] = s
end

# Trip counts of up to `bound`
molly_neighbor_loop_args(::Type{T}, n, bound) where {T} =
    (zeros(T, n), community_data(T, bound), [mod(7 * i, bound) + 1 for i in 1:n])


## Trixi.jl
#
# src/solvers/dgsem_p4est/dg_2d_gpu.jl: the flux at a node of an interface between two
# elements of an unstructured mesh. The nodes of the two sides are found from the
# orientation of the interface in each element ("delayed indexing"), which is a pair of
# symbols in Trixi.jl and a pair of the codes below here. The surface flux is the central
# flux of the compressible Euler equations. (perf/dgsem.jl has the volume integrals.)

const TRIXI_BEGIN, TRIXI_END, TRIXI_FORWARD, TRIXI_BACKWARD = Int8(1), Int8(2), Int8(3), Int8(4)

@inline function trixi_index_to_start_step_2d(index, n)
    index == TRIXI_BEGIN && return (1, 0)
    index == TRIXI_END && return (n, 0)
    index == TRIXI_FORWARD && return (1, 1)
    return (n, -1)
end

@inline trixi_indices2direction(indices) =
    indices[1] == TRIXI_BEGIN ? 1 : indices[1] == TRIXI_END ? 2 : indices[2] == TRIXI_BEGIN ? 3 : 4

@inline trixi_delayed_index_2d(start, step, i) = start + (i - 1) * step

Base.@propagate_inbounds trixi_node_vars(u, i, j, element) =
    SVector(u[1, i, j, element], u[2, i, j, element], u[3, i, j, element], u[4, i, j, element])

# The outward normal of the face `direction` of an element, scaled by the face
Base.@propagate_inbounds function trixi_normal_direction(direction, contravariant_vectors, i, j, element)
    orientation = (direction + 1) >> 1
    normal = SVector(contravariant_vectors[1, orientation, i, j, element], contravariant_vectors[2, orientation, i, j, element])
    return isodd(direction) ? -normal : normal
end

@inline function trixi_flux(u, normal)
    ρ, ρv1, ρv2, ρe = u
    v1, v2 = ρv1 / ρ, ρv2 / ρ
    p = (ρe - (ρv1 * v1 + ρv2 * v2) / 2) * oftype(ρ, 0.4)
    vn = v1 * normal[1] + v2 * normal[2]
    return SVector(ρ * vn, ρv1 * vn + p * normal[1], ρv2 * vn + p * normal[2], (ρe + p) * vn)
end

@inline trixi_flux_central(u_ll, u_rr, normal) = (trixi_flux(u_ll, normal) + trixi_flux(u_rr, normal)) / 2

@kernel inbounds = true function trixi_interface_flux_kernel!(
        surface_flux_values, @Const(u), @Const(neighbor_ids), @Const(node_indices),
        @Const(contravariant_vectors), ::Val{N}
    ) where {N}
    i, interface = @index(Global, NTuple)

    primary_element = neighbor_ids[1, interface]
    primary_indices = node_indices[1, interface]
    primary_direction = trixi_indices2direction(primary_indices)
    i_primary_start, i_primary_step = trixi_index_to_start_step_2d(primary_indices[1], N)
    j_primary_start, j_primary_step = trixi_index_to_start_step_2d(primary_indices[2], N)
    i_primary = trixi_delayed_index_2d(i_primary_start, i_primary_step, i)
    j_primary = trixi_delayed_index_2d(j_primary_start, j_primary_step, i)

    secondary_element = neighbor_ids[2, interface]
    secondary_indices = node_indices[2, interface]
    secondary_direction = trixi_indices2direction(secondary_indices)
    i_secondary_start, i_secondary_step = trixi_index_to_start_step_2d(secondary_indices[1], N)
    j_secondary_start, j_secondary_step = trixi_index_to_start_step_2d(secondary_indices[2], N)
    i_secondary_node = trixi_delayed_index_2d(i_secondary_start, i_secondary_step, i)
    j_secondary_node = trixi_delayed_index_2d(j_secondary_start, j_secondary_step, i)
    # the index of the node on the face of the secondary element
    i_secondary = i_secondary_step == 0 ? j_secondary_node : i_secondary_node

    u_ll = trixi_node_vars(u, i_primary, j_primary, primary_element)
    u_rr = trixi_node_vars(u, i_secondary_node, j_secondary_node, secondary_element)
    normal = trixi_normal_direction(primary_direction, contravariant_vectors, i_primary, j_primary, primary_element)

    flux = trixi_flux_central(u_ll, u_rr, normal)
    for v in 1:4
        surface_flux_values[v, i, primary_direction, primary_element] = flux[v]
        surface_flux_values[v, i_secondary, secondary_direction, secondary_element] = -flux[v]
    end
end

const TRIXI_NODES = 4

# A periodic mesh of `n × n` elements with an interface at the right and at the top of
# every element. Each second interface at the top is seen backwards from its secondary
# element, as between elements of differently oriented trees.
function trixi_interface_args(::Type{T}, n) where {T}
    N, nelements = TRIXI_NODES, n^2
    element(ix, iy) = mod1(ix, n) + (mod1(iy, n) - 1) * n
    neighbor_ids = Matrix{Int}(undef, 2, 2 * nelements)
    node_indices = Matrix{NTuple{2, Int8}}(undef, 2, 2 * nelements)
    for iy in 1:n, ix in 1:n
        e = element(ix, iy)
        neighbor_ids[:, 2 * e - 1] .= (e, element(ix + 1, iy))
        node_indices[:, 2 * e - 1] .= ((TRIXI_END, TRIXI_FORWARD), (TRIXI_BEGIN, TRIXI_FORWARD))
        neighbor_ids[:, 2 * e] .= (e, element(ix, iy + 1))
        along = isodd(ix) ? TRIXI_FORWARD : TRIXI_BACKWARD
        node_indices[:, 2 * e] .= ((TRIXI_FORWARD, TRIXI_END), (along, TRIXI_BEGIN))
    end
    u = Array{T}(undef, 4, N, N, nelements)
    u[1, :, :, :] .= community_data(T, N, N, nelements; lo = 1, hi = 2)
    u[2, :, :, :] .= community_data(T, N, N, nelements; lo = -0.5, hi = 0.5, phase = 0.2)
    u[3, :, :, :] .= community_data(T, N, N, nelements; lo = -0.5, hi = 0.5, phase = 0.4)
    u[4, :, :, :] .= community_data(T, N, N, nelements; lo = 10, hi = 11, phase = 0.6)
    contravariant_vectors = community_data(T, 2, 2, N, N, nelements; lo = -0.1, hi = 0.1)
    for d in 1:2
        contravariant_vectors[d, d, :, :, :] .+= 1
    end
    return (zeros(T, 4, N, 4, nelements), u, neighbor_ids, node_indices, contravariant_vectors, Val(N))
end


## TrixiParticles.jl and PointNeighbors.jl
#
# PointNeighbors.jl/src/util.jl: `@threaded backend for i in iterator ... end` launches one
# generic kernel with the body of the loop as a closure, which captures the arrays. The
# body here is the summation density of TrixiParticles.jl over the particles in the
# neighbouring cells of a grid, so that the trip counts of its loops depend on the data.
# The cell of a particle is found by truncation, where PointNeighbors.jl rounds down with
# `floor`: the coordinates are positive here.

@kernel function pointneighbors_generic_kernel(f)
    i = @index(Global)
    @inline f(i)
end

@inline pointneighbors_extract_svector(A, ::Val{2}, i) = @inbounds SVector(A[1, i], A[2, i])

@inline pointneighbors_cell_coords(x, search) =
    map((c, n) -> clamp(unsafe_trunc(Int, c / search.cell_size) + 1, 1, n), Tuple(x), search.n_cells)

@inline function trixiparticles_summation_density(i, coords, mass, cell_start, cell_points, search)
    x = pointneighbors_extract_svector(coords, Val(2), i)
    cell = pointneighbors_cell_coords(x, search)
    h² = search.cell_size^2
    ρ = zero(eltype(mass))
    for cy in max(cell[2] - 1, 1):min(cell[2] + 1, search.n_cells[2])
        for cx in max(cell[1] - 1, 1):min(cell[1] + 1, search.n_cells[1])
            c = (cy - 1) * search.n_cells[1] + cx
            @inbounds for k in cell_start[c]:(cell_start[c + 1] - 1)
                j = cell_points[k]
                r² = sum(abs2, x - pointneighbors_extract_svector(coords, Val(2), j))
                # a kernel with the smoothing length of the size of a cell
                ρ += ifelse(r² < h², mass[j] * (1 - r² / h²)^3, zero(ρ))
            end
        end
    end
    return ρ
end

function trixiparticles_launch_density(backend, kernel!, ndrange, density, coords, mass, cell_start, cell_points, search)
    kernel!(backend)(; ndrange) do i
        @inbounds density[i] = trixiparticles_summation_density(i, coords, mass, cell_start, cell_points, search)
    end
    KernelAbstractions.synchronize(backend)
    return
end

# `n^2` particles close to the points of a lattice, and the cell lists of a grid
function trixiparticles_density_args(::Type{T}, n) where {T}
    coords = Array{T}(undef, 2, n^2)
    jitter = community_data(T, 2, n^2; lo = -0.3, hi = 0.3)
    for iy in 1:n, ix in 1:n
        coords[:, ix + (iy - 1) * n] .= (ix - T(0.5), iy - T(0.5)) .+ jitter[:, ix + (iy - 1) * n]
    end
    search = (; cell_size = T(2), n_cells = (cld(n, 2), cld(n, 2)))
    cells = [
        (c = pointneighbors_cell_coords(coords[:, i], search); (c[2] - 1) * search.n_cells[1] + c[1])
            for i in 1:(n^2)
    ]
    cell_points = sortperm(cells)
    cell_start = [searchsortedfirst(cells[cell_points], c) for c in 1:(prod(search.n_cells) + 1)]
    mass = community_data(T, n^2; lo = 0.5, hi = 1.5, phase = 0.4)
    return (zeros(T, n^2), coords, mass, cell_start, cell_points, search)
end


## IncompressibleNavierStokes.jl
#
# src/operators.jl: every operator is one of a few kernels that take the function to apply
# at a grid point and its arguments, which hold functions and tuples in turn. The kernels
# do not disable bounds checks. The interpolation weights of the convective stress are
# those of a uniform grid.

@inline ins_left(I::CartesianIndex{D}, i, n = 1) where {D} =
    CartesianIndex(ntuple(j -> j == i ? I[j] - n : I[j], D))

@inline ins_right(I::CartesianIndex{D}, i, n = 1) where {D} =
    CartesianIndex(ntuple(j -> j == i ? I[j] + n : I[j], D))

@kernel function ins_contract_vector!(O::CartesianIndex{2}, f::F, p, args) where {F}
    I = @index(Global, Cartesian)
    I = I + O
    p[I] = f(args..., 1, I) + f(args..., 2, I)
end

@kernel function ins_contract_tensor_add!(O::CartesianIndex{2}, f::F, u, args) where {F}
    I = @index(Global, Cartesian)
    I = I + O
    u[I, 1] += f(args..., 1, 1, I) + f(args..., 1, 2, I)
    u[I, 2] += f(args..., 2, 1, I) + f(args..., 2, 2, I)
end

@inline ins_divfunc(setup, u, i, I) = (u[I, i] - u[ins_left(I, i), i]) / setup.Δ[i][I[i]]

@inline function ins_convstress(setup, u, i, j, I)
    if i == j
        uij = (u[ins_left(I, j), i] + u[I, i]) / 2
        uji = uij
    else
        uij = (u[I, i] + u[ins_right(I, j), i]) / 2
        uji = (u[I, j] + u[ins_right(I, i), j]) / 2
    end
    return uij * uji
end

@inline function ins_tensordivergence(setup, σ, args, i, j, I)
    (; Δu, Δ) = setup
    Δuij = i == j ? Δu[j] : Δ[j]
    σa = σ(args..., i, j, ins_left(I, j, i != j))
    σb = σ(args..., i, j, ins_right(I, j, i == j))
    return -(σb - σa) / Δuij[I[j]]
end

const INS_WORKGROUPSIZE = 64

# `divergence!(div, u, setup)`
function ins_launch_divergence(backend, kernel!, ndrange, div, u, setup)
    kernel!(backend, INS_WORKGROUPSIZE)(CartesianIndex(1, 1), ins_divfunc, div, (setup, u); ndrange)
    KernelAbstractions.synchronize(backend)
    return
end

# `convection!(f, u, setup)`
function ins_launch_convection(backend, kernel!, ndrange, f, u, setup)
    kernel!(backend, INS_WORKGROUPSIZE)(
        CartesianIndex(1, 1), ins_tensordivergence, f, (setup, ins_convstress, (setup, u)); ndrange
    )
    KernelAbstractions.synchronize(backend)
    return
end

# A velocity field on a grid of `n × n` volumes, with those at the boundary for the
# boundary conditions
function ins_setup(::Type{T}, n) where {T}
    Δ = (community_data(T, n; lo = 0.9, hi = 1.1), community_data(T, n; lo = 0.9, hi = 1.1, phase = 0.5))
    Δu = (community_data(T, n; lo = 0.9, hi = 1.1, phase = 0.2), community_data(T, n; lo = 0.9, hi = 1.1, phase = 0.7))
    return community_data(T, n, n, 2; lo = -0.5, hi = 0.5), (; Δ, Δu)
end

ins_divergence_args(::Type{T}, n) where {T} = (zeros(T, n, n), ins_setup(T, n)...)
ins_convection_args(::Type{T}, n) where {T} = (community_data(T, n, n, 2; phase = 0.3), ins_setup(T, n)...)


## SpeedyWeather.jl
#
# SpeedyWeather/src/dynamics/vertical_advection.jl: the tendency of a variable at a grid
# point and layer from an upwind reconstruction at the faces above and below. The fields
# have a trailing dimension for the time step.

struct SpeedyUpwindVerticalAdvection end

@inline speedy_retrieve_stencil(k, nlayers, ::SpeedyUpwindVerticalAdvection) =
    (max(k - 1, 1), k, min(k + 1, nlayers))

Base.@propagate_inbounds speedy_reconstructed_at_face(ξ, ij, s, k, w, ::SpeedyUpwindVerticalAdvection) =
    ifelse(w > 0, ξ[ij, k[1], s], ξ[ij, k[2], s])

@kernel inbounds = true function speedy_vertical_advection_kernel!(
        ξ_tend, s_tend, w, ξ, s_prog, Δσ, nlayers, adv
    )
    ij, k = @index(Global, NTuple)

    Δσₖ⁻¹ = inv(Δσ[k])

    # for k=1 "above" term (at k-1/2) is 0, for k==nlayers "below" term (at k+1/2) is zero
    k⁻ = max(1, k - 1)
    k⁺ = k

    k_stencil = speedy_retrieve_stencil(k, nlayers, adv)

    w⁻ = w[ij, k⁻]
    w⁺ = w[ij, k⁺]

    ξᶠ⁺ = speedy_reconstructed_at_face(ξ, ij, s_prog, Base.tail(k_stencil), w⁺, adv)
    ξᶠ⁻ = speedy_reconstructed_at_face(ξ, ij, s_prog, Base.front(k_stencil), w⁻, adv)

    # -= as the tendencies already contain the parameterizations
    ξ_tend[ij, k, s_tend] -= Δσₖ⁻¹ * (w⁺ * ξᶠ⁺ - w⁻ * ξᶠ⁻ - ξ[ij, k, s_prog] * (w⁺ - w⁻))
end

const SPEEDY_LAYERS = 8

speedy_vertical_advection_args(::Type{T}, n) where {T} = (
    community_data(T, n^2, SPEEDY_LAYERS, 2), 1,
    community_data(T, n^2, SPEEDY_LAYERS; lo = -0.5, hi = 0.5, phase = 0.3),
    community_data(T, n^2, SPEEDY_LAYERS, 2; phase = 0.6), 2,
    community_data(T, SPEEDY_LAYERS; lo = 0.1, hi = 0.2), SPEEDY_LAYERS, SpeedyUpwindVerticalAdvection(),
)


## BorisPushers.jl (TestParticle.jl)
#
# lib/BorisPushers/src/boris_trace.jl: every work-item traces a particle for `nt` steps, a
# trip count that is an argument of the kernel. The fields are uniform, and the velocity is
# not staggered in time.

struct BorisFields{T}
    q2m::T
    E::SVector{3, T}
    B::SVector{3, T}
end

@inline boris_cross(a, b) =
    SVector(a[2] * b[3] - a[3] * b[2], a[3] * b[1] - a[1] * b[3], a[1] * b[2] - a[2] * b[1])

@inline function boris_advance(v, r, dt, p)
    qdt2 = p.q2m * dt / 2
    v⁻ = v + qdt2 * p.E
    t = qdt2 * p.B
    s = 2 * t / (1 + sum(abs2, t))
    v⁺ = v⁻ + boris_cross(v⁻ + boris_cross(v⁻, t), s)
    v_new = v⁺ + qdt2 * p.E
    return r + dt * v_new, v_new
end

@kernel function boris_trace_kernel!(xv_out, xv_in, p, @Const(dt), @Const(nt))
    i = @index(Global)
    @inbounds begin
        r = SVector(xv_in[i, 1], xv_in[i, 2], xv_in[i, 3])
        v = SVector(xv_in[i, 4], xv_in[i, 5], xv_in[i, 6])
    end
    for it in 1:nt
        r, v = boris_advance(v, r, dt, p)
    end
    @inbounds begin
        xv_out[i, 1] = r[1]
        xv_out[i, 2] = r[2]
        xv_out[i, 3] = r[3]
        xv_out[i, 4] = v[1]
        xv_out[i, 5] = v[2]
        xv_out[i, 6] = v[3]
    end
end

const BORIS_WORKGROUPSIZE = 256

boris_trace_args(::Type{T}, n) where {T} = (
    zeros(T, n, 6), community_data(T, n, 6; lo = -0.5, hi = 0.5),
    BorisFields{T}(1, SVector{3, T}(0.1, 0.2, 0.3), SVector{3, T}(0.3, -0.2, 1)), T(0.05), 32,
)


## DiffEqGPU.jl
#
# src/ensemblegpukernel/kernels.jl: every work-item integrates the ODE of a trajectory
# until its time reaches the end of the time span, and saves every step. The method is the
# classical Runge-Kutta method with a fixed step, where DiffEqGPU.jl has an integrator
# object with a choice of methods. As there, the problems of the trajectories are the
# elements of an array, and the time step is a zero-dimensional array.

@inline diffeqgpu_lotka_volterra(u, p, t) =
    SVector(p[1] * u[1] - p[2] * u[1] * u[2], -p[3] * u[2] + p[4] * u[1] * u[2])

struct DiffEqGPUProblem{T}
    u0::SVector{2, T}
    p::SVector{4, T}
    tspan::NTuple{2, T}
end

@inline diffeqgpu_load_kernel_arg(x::Number) = x
@inline diffeqgpu_load_kernel_arg(x::AbstractArray{<:Any, 0}) = @inbounds x[]

@kernel function diffeqgpu_ode_solve_kernel(us, ts, probs, f, _dt)
    i = @index(Global, Linear)
    dt = diffeqgpu_load_kernel_arg(_dt)
    prob = @inbounds probs[i]
    u, p, tspan = prob.u0, prob.p, prob.tspan
    t = tspan[1]
    step = 1
    @inbounds us[step, i] = u
    @inbounds ts[step, i] = t
    while t < tspan[2] && step < size(us, 1)
        k1 = f(u, p, t)
        k2 = f(u + dt / 2 * k1, p, t + dt / 2)
        k3 = f(u + dt / 2 * k2, p, t + dt / 2)
        k4 = f(u + dt * k3, p, t + dt)
        u = u + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        t += dt
        step += 1
        @inbounds us[step, i] = u
        @inbounds ts[step, i] = t
    end
end

const DIFFEQGPU_STEPS = 32

function diffeqgpu_ode_args(::Type{T}, n) where {T}
    u0 = community_data(T, 2, n; lo = 0.9, hi = 1.1)
    p = community_data(T, 4, n; lo = -0.1, hi = 0.1, phase = 0.5)
    dt = T(0.01)
    # the last step ends half a step after the time span
    tspan = (zero(T), (DIFFEQGPU_STEPS - T(0.5)) * dt)
    probs = [
        DiffEqGPUProblem{T}(
            SVector{2, T}(u0[1, i], u0[2, i]),
            SVector{4, T}(1.5, 1, 3, 1) + SVector{4, T}(p[1, i], p[2, i], p[3, i], p[4, i]), tspan
        ) for i in 1:n
    ]
    us = zeros(SVector{2, T}, DIFFEQGPU_STEPS + 1, n)
    ts = zeros(T, DIFFEQGPU_STEPS + 1, n)
    return (us, ts, probs, diffeqgpu_lotka_volterra, fill(dt))
end


## Cases

const COMMUNITY_CASES = (
    CommunityCase(
        "oceananigans/broadcast", oceananigans_launch_broadcast, oceananigans_broadcast_kernel!,
        n -> ((n, n, n), (n, 1, 1)),
        (T, n) -> (zeros(T, n, n, n), community_data(T, n, n, n), community_data(T, n, n, n; phase = 0.4)),
        4, 128
    ),
    CommunityCase(
        "oceananigans/periodic-halo", community_launch_static, oceananigans_fill_periodic_west_and_east_halo!,
        n -> ((n, n), (n, 1)), (T, n) -> (community_data(T, n + 6, n, n), Val(n), Val(3)), 4, 256
    ),
    CommunityCase(
        "oceananigans/tracer-tendency", community_launch_static, oceananigans_compute_Gc!,
        n -> ((n, n, n), (n, 1, 1)), oceananigans_tendency_args, 4, 128, (3,)
    ),
    CommunityCase(
        "molly/pairwise-force", community_launch_grouped, molly_pairwise_force_kernel_nl!,
        n -> (molly_neighbor_count(n), 32), molly_force_args, 5, 24
    ),
    CommunityCase(
        "molly/pairwise-energy", community_launch_grouped, molly_pairwise_pe_kernel!,
        n -> (molly_neighbor_count(n), 32), molly_pe_args, 5, 24
    ),
    CommunityCase(
        "molly/neighbor-loop", community_launch, molly_neighbor_loop!,
        identity, (T, n) -> molly_neighbor_loop_args(T, n, 64), 16, 65536
    ),
    CommunityCase(
        "molly/neighbor-loop-bounded", community_launch, molly_neighbor_loop_bounded!,
        identity, (T, n) -> (molly_neighbor_loop_args(T, n, 64)..., 64), 16, 65536
    ),
    CommunityCase(
        "trixi/interface-flux", community_launch, trixi_interface_flux_kernel!,
        n -> (TRIXI_NODES, 2 * n^2), trixi_interface_args, 3, 256
    ),
    CommunityCase(
        "trixiparticles/summation-density", trixiparticles_launch_density, pointneighbors_generic_kernel,
        n -> n^2, trixiparticles_density_args, 6, 256
    ),
    CommunityCase(
        "incompressiblenavierstokes/divergence", ins_launch_divergence, ins_contract_vector!,
        n -> (n - 2, n - 2), ins_divergence_args, 8, 1024
    ),
    CommunityCase(
        "incompressiblenavierstokes/convection", ins_launch_convection, ins_contract_tensor_add!,
        n -> (n - 2, n - 2), ins_convection_args, 8, 1024
    ),
    CommunityCase(
        "speedyweather/vertical-advection", community_launch, speedy_vertical_advection_kernel!,
        n -> (n^2, SPEEDY_LAYERS), speedy_vertical_advection_args, 3, 256
    ),
    CommunityCase(
        "borispushers/trace", community_launch_grouped, boris_trace_kernel!,
        n -> (n, BORIS_WORKGROUPSIZE), boris_trace_args, 8, 16384, (3, 4)
    ),
    CommunityCase(
        "diffeqgpu/ode-solve", community_launch, diffeqgpu_ode_solve_kernel,
        identity, diffeqgpu_ode_args, 8, 16384
    ),
)
