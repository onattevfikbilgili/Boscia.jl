# Ultilities function 
@inline function Base.setproperty!(c::AbstractFrankWolfeNode, s::Symbol, v)
    if s in (:id, :lb, :ub)
        # To be bale to convert, we want the function defined in Base
        # not in Core like in Bonobo.Ultilities.jl
        Base.setproperty!(c.std, s, v)
    else
        Core.setproperty!(c, s, v)
    end
end

"""
Compute relative gap consistently everywhere
"""
function relative_gap(primal, dual)
    gap = if signbit(primal) != signbit(dual)
        Inf
    elseif primal == dual
        0.0
    else
        (primal - dual) / min(abs(primal), abs(dual))
    end
    return gap
end

"""
Check feasibility and boundedness
"""
function check_feasibility(tlmo::TimeTrackingLMO)
    return check_feasibility(tlmo.lmo)
end


"""
Check if at a given index we have an integer constraint respectivily.
"""
function has_integer_constraint(tree::BnBTree, idx::Int)
    return has_integer_constraint(tree.root.problem.tlmo.lmo, idx)
end


"""
Check wether a split is valid. 
"""
function is_valid_split(tree::BnBTree, vidx::Int)
    return is_valid_split(tree, tree.root.problem.tlmo.lmo, vidx)
end


"""
Call this if the active set is empty after splitting.
Remark: This should not happen when using a MIP solver for the nodes!
"""
function restart_active_set(
    node::FrankWolfeNode,
    lmo::FrankWolfe.LinearMinimizationOracle,
    nvars::Int,
)
    direction = Vector{Float64}(undef, nvars)
    Random.rand!(direction)
    v = compute_extreme_point(lmo, direction)
    push!(node.active_set, (1.0, v))
    return node.active_set
end


"""
Split an active set between left and right children.
"""
function split_vertices_set!(
    active_set::FrankWolfe.ActiveSet{T,R},
    tree,
    var::Int,
    local_bounds::IntegerBounds;
    atol=1e-5,
    rtol=1e-5,
) where {T,R}
    x = FrankWolfe.get_active_set_iterate(active_set)
    right_as = FrankWolfe.ActiveSet{T,R,T}([], [], similar(active_set.x))

    # indices to remove later from the left active set
    left_del_indices = BitSet()
    for (idx, tup) in enumerate(active_set)
        (λ, a) = tup
        if !is_bound_feasible(local_bounds, a)
            @info "removed"
            push!(left_del_indices, idx)
            continue
        end
        # if variable set to 1 in the atom,
        # place in right branch, delete from left
        if a[var] >= ceil(x[var]) || isapprox(a[var], ceil(x[var]), atol=atol, rtol=rtol)
            push!(right_as, tup)
            push!(left_del_indices, idx)
        elseif a[var] <= floor(x[var]) || isapprox(a[var], floor(x[var]), atol=atol, rtol=rtol)
            # keep in left, don't add to right
        else #floor(x[var]) < a[var] < ceil(x[var])
            # if you are in middle, delete from the left and do not add to the right!
            @warn "Attention! Vertex in the middle."
            push!(left_del_indices, idx)
        end
    end
    deleteat!(active_set, left_del_indices)
    @assert !isempty(active_set)
    @assert !isempty(right_as)
    # renormalize active set and recompute new iterates
    if !isempty(active_set)
        FrankWolfe.active_set_renormalize!(active_set)
        FrankWolfe.compute_active_set_iterate!(active_set)
    end
    if !isempty(right_as)
        FrankWolfe.active_set_renormalize!(right_as)
        FrankWolfe.compute_active_set_iterate!(right_as)
    end
    return (active_set, right_as)
end

function split_pre_computed_set!(
    x,
    pre_computed_set::Vector,
    tree,
    vidx::Int,
    local_bounds::IntegerBounds;
    atol=1e-5,
    rtol=1e-5,
    kwargs...,
)
    pre_computed_set_left = []
    pre_computed_set_right = []
    for atom in pre_computed_set
        if !is_bound_feasible(local_bounds, atom)
            continue
        end
        if atom[vidx] >= ceil(x[vidx]) || isapprox(atom[vidx], ceil(x[vidx]), atol=atol, rtol=rtol)
            push!(pre_computed_set_right, atom)
        elseif atom[vidx] <= floor(x[vidx]) ||
               isapprox(atom[vidx], floor(x[vidx]), atol=atol, rtol=rtol)
            push!(pre_computed_set_left, atom)
        end
    end
    return pre_computed_set_left, pre_computed_set_right
end

"""
Default first iterate for decomposition-invariant vairants: extreme point for linear objective `ones(n)`.
"""
function trivial_build_decomposition_invariant_start_iterate(lmo::LinearMinimizationOracle)
    n, _ = get_list_of_variables(lmo)
    d = ones(n)
    x0 = FrankWolfe.compute_extreme_point(lmo, d)
    return x0
end

function compute_decomposition_invariant_start_iterate(
    lmo::TimeTrackingLMO,
    active_set::FrankWolfe.ActiveSet{T,R},
    pre_computed_set,
    build_start_iterate;
    domain_oracle=_trivial_domain,
) where {T,R}
    if lmo.ncalls == 0
        return FrankWolfe.get_active_set_iterate(active_set)
    end
    if pre_computed_set === nothing
        x0 = build_start_iterate(lmo.lmo)
    else
        if !isempty(pre_computed_set)
            # We pick a point by averaging the pre_computed_atoms as warm-start.  
            num_pre_computed_set = length(pre_computed_set)
            x0 = sum(pre_computed_set) / num_pre_computed_set
            if !domain_oracle(x0)
                x0 = build_start_iterate(lmo.lmo)
            end
        else
            # We pick a random point.
            x0 = build_start_iterate(lmo.lmo)
        end
    end
    return x0
end

function initialize_decomposition_invariant_starting_point(
    lmo,
    active_set,
    pre_computed_set,
    build_start_point::Function;
    starting_point=nothing,
    domain_oracle=_trivial_domain,
)
    if starting_point !== nothing
        x0 = starting_point
    else
        x0 = compute_decomposition_invariant_start_iterate(
            lmo,
            active_set,
            pre_computed_set,
            build_start_point;
            domain_oracle=domain_oracle,
        )
    end

    if x0 === nothing || !domain_oracle(x0)
        return nothing
    end
    @assert is_linear_feasible(lmo, x0)
    return x0
end

function cleanup_precomputed_set_after_solve!(pre_computed_set, lmo, x, use_strong_warm_start::Bool)
    if pre_computed_set !== nothing && use_strong_warm_start
        indices_to_delete = []
        for idx in eachindex(pre_computed_set)
            atom = pre_computed_set[idx]
            if !FrankWolfe.is_inface_feasible(lmo, atom, x)
                push!(indices_to_delete, idx)
            end
        end
        deleteat!(pre_computed_set, indices_to_delete)
    end
    return nothing
end

function make_precomputed_set_callback(callback, pre_computed_set)
    return function wrapped_callback(state, kwargs...)
        return callback(state, pre_computed_set)
    end
end

"""
Split a discarded vertices set between left and right children.
"""
function split_vertices_set!(
    discarded_set::FrankWolfe.DeletedVertexStorage{T},
    tree,
    var::Int,
    x,
    local_bounds::IntegerBounds;
    atol=1e-5,
    rtol=1e-5,
) where {T}
    right_as = FrankWolfe.DeletedVertexStorage{T}(T[], discarded_set.return_kth)
    # indices to remove later from the left active set
    left_del_indices = BitSet()
    for (idx, vertex) in enumerate(discarded_set.storage)
        if !is_bound_feasible(local_bounds, vertex)
            push!(left_del_indices, idx)
            continue
        end
        if vertex[var] >= ceil(x[var]) || isapprox(vertex[var], ceil(x[var]), atol=atol, rtol=rtol)
            push!(right_as.storage, vertex)
            push!(left_del_indices, idx)
        elseif vertex[var] <= floor(x[var]) ||
               isapprox(vertex[var], floor(x[var]), atol=atol, rtol=rtol)
            # keep in left, don't add to right
        else #floor(x[var]) < vertex[var] < ceil(x[var])
            # if you are in middle, delete from the left and do not add to the right!
            @warn "Attention! Vertex in the middle."
            push!(left_del_indices, idx)
        end
    end
    deleteat!(discarded_set.storage, left_del_indices)
    return (discarded_set, right_as)
end

"""
Build a new start point and active set in case the split active set
does not lead to a domain feasible iterate.
First, try filtering the active set by the domain oracle.
If all vertices are domain infeasible, solve the projection problem
1/2 * ||x - x*||_2^2 
where x* is a domain- and bound-feasible point provided by the user.
"""
function build_active_set_by_domain_oracle(
    active_set::FrankWolfe.ActiveSet{T,R},
    tree,
    local_bounds::IntegerBounds,
    node;
    atol=1e-5,
    rtol=1e-5,
) where {T,R}
    # Check if node problem is even feasible
    build_LMO(
        tree.root.problem.tlmo,
        tree.root.problem.integer_variable_bounds,
        local_bounds,
        tree.root.problem.integer_variables,
    )
    status = check_feasibility(tree.root.problem.tlmo)
    if status == INFEASIBLE
        build_LMO(
            tree.root.problem.tlmo,
            tree.root.problem.integer_variable_bounds,
            node.local_bounds,
            tree.root.problem.integer_variables,
        )
        active_set.empty!()
        return active_set
    end
    # Filtering
    del_indices = BitSet()
    for (idx, tup) in enumerate(active_set)
        (λ, a) = tup
        if !tree.root.options[:domain_oracle](a)
            push!(del_indices, idx)
        end
    end
    # At least one vertex is domain feasible.
    if length(del_indices) < length(active_set.weights)
        deleteat!(active_set, del_indices)
        @assert !isempty(active_set)
        FrankWolfe.active_set_renormalize!(active_set)
        FrankWolfe.compute_active_set_iterate!(active_set)
        # No vertex is domain feasible
    else
        x_star = tree.root.options[:find_domain_point](local_bounds)
        # No domain feasible point can be build.
        # Node can be pruned.
        if x_star === nothing
            deleteat!(active_set, del_indices)
        else
            inner_f(x) = 1 / 2 * LinearAlgebra.norm(x - x_star)^2

            function inner_grad!(storage, x)
                storage .= x - x_star
                return storage
            end

            function build_inner_callback(tree)
                # Count the iteration after entering the domain
                domain_counter = 0
                return function inner_callback(state, active_set, kwargs...)
                    # Once we find a domain feasible point, we count the iteration
                    # and stop if we have not found a feasible point after 5 iterations..
                    if tree.root.options[:domain_oracle](state.x)
                        if domain_counter > tree.root.options[:depth_domain]
                            return false
                        end
                        domain_counter += 1
                    end
                end
            end
            inner_callback = build_inner_callback(tree)

            x, _, _, _, atoms_set = solve_frank_wolfe(
                tree.root.options[:variant],
                inner_f,
                inner_grad!,
                tree.root.problem.tlmo,
                active_set,
                callback=inner_callback,
                lazy=true,
            )
            @assert tree.root.options[:domain_oracle](x)
        end
    end
    build_LMO(
        tree.root.problem.tlmo,
        tree.root.problem.integer_variable_bounds,
        node.local_bounds,
        tree.root.problem.integer_variables,
    )
    return active_set
end

"""
Check if a given point v satisfies the given bounds.
"""
function is_bound_feasible(bounds::IntegerBounds, v; atol=1e-5)
    for (idx, set) in bounds.lower_bounds
        if v[idx] < set - atol
            return false
        end
    end
    for (idx, set) in bounds.upper_bounds
        if v[idx] > set + atol
            return false
        end
    end
    return true
end

"""
Checks if the branch and bound can be stopped.
By default (in Bonobo) stops then the priority queue is empty. 
"""
function terminated(tree::BnBTree{<:FrankWolfeNode})
    if tree.root.problem.solving_stage in (TIME_LIMIT_REACHED, NODE_LIMIT_REACHED, USER_STOP)
        return true
    end
    absgap = tree.incumbent - tree.lb
    if absgap ≤ tree.options.abs_gap_limit
        return true
    end
    dual_gap = if signbit(tree.incumbent) != signbit(tree.lb)
        Inf
    elseif tree.incumbent == tree.lb
        0.0
    else
        absgap / min(abs(tree.incumbent), abs(tree.lb))
    end
    return isempty(tree.nodes) || dual_gap ≤ tree.options.dual_gap_limit
end


"""
Naive optimization by enumeration.
Default uses binary values.
Otherwise, third argument should be a vector of n sets of possible values for the variables.
"""
function min_via_enum(f, n, values=fill(0:1, n))
    solutions = Iterators.product(values...)
    best_val = Inf
    best_sol = nothing
    for sol in solutions
        sol_vec = collect(sol)
        val = f(sol_vec)
        if best_val > val
            best_val = val
            best_sol = sol_vec
        end
    end
    return best_val, best_sol
end

function sparse_min_via_enum(f, n, k, values=fill(0:1, n))
    solutions = Iterators.product(values...)
    best_val = Inf
    best_sol = nothing
    for sol in solutions
        sol_vec = collect(sol)
        if sum(Int.(iszero.(sol_vec))) >= (n - k)
            val = f(sol_vec)
            if best_val > val
                best_val = val
                best_sol = sol_vec
            end
        end
    end
    return best_val, best_sol
end

function min_via_enum_simplex(f, n, N, values=fill(0:1, n))
    solutions = Iterators.product(values...)
    best_val = Inf
    best_sol = nothing
    for sol in solutions
        sol_vec = collect(sol)
        if sum(sol_vec) > N
            continue
        end
        val = f(sol_vec)
        if best_val > val
            best_val = val
            best_sol = sol_vec
        end
    end
    return best_val, best_sol
end

function min_via_enum_prob_simplex(f, n, N, values=fill(0:1, n))
    solutions = Iterators.product(values...)
    best_val = Inf
    best_sol = nothing
    for sol in solutions
        sol_vec = collect(sol)
        if sum(sol_vec) != N
            continue
        end
        val = f(sol_vec)
        if best_val > val
            best_val = val
            best_sol = sol_vec
        end
    end
    return best_val, best_sol
end

#=
    Access standard AbstractNode internals without using .std syntax
=#
@inline function Base.getproperty(c::AbstractNode, s::Symbol)
    if s in (:id, :lb, :ub, :depth)
        Core.getproperty(Core.getproperty(c, :std), s)
    else
        getfield(c, s)
    end
end

@inline function Base.setproperty!(c::AbstractNode, s::Symbol, v)
    if s in (:id, :lb, :ub, :depth)
        Core.setproperty!(c.std, s, v)
    else
        Core.setproperty!(c, s, v)
    end
end

"""
    is_approx_feasible(tree::BnBTree, value)

Return whether a given `value` is approximately feasible based on the tolerances defined in the tree options. 
"""
function is_approx_feasible(tree::BnBTree, value::Number)
    return is_approx_feasible(value; atol=tree.options.atol, rtol=tree.options.rtol)
end

function is_approx_feasible(value::Number; atol=1e-6, rtol=1e-6)
    return isapprox(value, round(value); atol, rtol)
end

"""
    get_distance_to_feasible(tree::BnBTree, value)

Return the distance of feasibility for the given value.

- if `value::Number` this returns the distance to the nearest discrete value
"""
function get_distance_to_feasible(tree::BnBTree, value::Number)
    return abs(round(value) - value)
end

# ---- filter an active set by a set of (lower, upper) fixings ----
function filter_active_set_by_bounds(active_set, tree, lower, upper)
    atol = tree.options.atol

    kept = Tuple{Float64,eltype(active_set.atoms)}[]
    for (λ, v) in active_set
        ok = true
        for (i, lo) in lower
            if v[i] < lo - atol; ok = false; break; end
        end
        if ok
            for (i, hi) in upper
                if v[i] > hi + atol; ok = false; break; end
            end
        end
        ok && push!(kept, (λ, v))
    end

    isempty(kept) && return nothing
    total = sum(first, kept)

    # Use the non-parametric constructor which accepts (weight, atom) tuples.
    # The parametric `ActiveSet{AT,R,IT}` only has a 3-arg (atoms, weights, x)
    # constructor, so `AS([...])` is invalid.
    return FrankWolfe.ActiveSet([(w / total, v) for (w, v) in kept])
end

"""
    get_node_objective_gradient(tree::BnBTree, node::FrankWolfeNode)

Helper function for evaluate_node that calls the objective gradient builder specified by the user. This is then used to construct node specific objective function with its gradient
"""
function get_node_objective_gradient(tree::BnBTree, node::FrankWolfeNode)
    builder = tree.root.options[:objective_gradient_builder]
    #get variable bound information
    int_vars = tree.root.problem.integer_variables
    lb = zeros(Int, size(int_vars))
    ub = ones(Int, size(int_vars))
    for (i, v) in node.local_bounds.lower_bounds
        lb[i] = Int(round(v))
    end
    for (i, v) in node.local_bounds.upper_bounds
        ub[i] = Int(round(v))
    end

    return builder(int_vars, lb, ub)
end

function get_binary_node_depth(node::FrankWolfeNode)
	depth = 0
	#get variable bound information
    for (i, v) in node.local_bounds.lower_bounds
        if Int(round(v)) == 1 #variable is fixed to one
        	depth += 1
        end
    end
    for (i, v) in node.local_bounds.upper_bounds
        if Int(round(v)) == 0 #variable is fixed to zero
        	depth += 1
        end
    end
    return depth
end


"""
    apply_propagation_routine(tree::BnBTree, lower_bounds, upper_bounds)

Helper function that repeatedly applies the user specified propagation routine    
"""
function apply_propagation_routine!(tree::BnBTree, lower_bounds, upper_bounds)
    user_defined_routine! = tree.root.options[:propagation_routine]
    feasibility_info, newly_propagated_bounds = user_defined_routine!(lower_bounds,upper_bounds)#returns an array of variables for which new variables have been propagated
    return feasibility_info, newly_propagated_bounds
end

"""
    apply_orbital_fixing!(varbounds, n_vertices::Int)

Orbital fixing (Theorem 3, Ostrowski et al., Math. Prog. 2009).

Given a child's `varbounds` and the number of graph vertices, computes the
orbital partition of the group `G(A(F_1, ∅))` — i.e. only edges fixed to 1
are treated as fixed, all other edges (including those fixed to 0) are
considered unassigned. For each orbit that contains a member with
`upper_bound == 0` in the actual child, all remaining members of that orbit
are fixed to zero.

Mutates `varbounds` in place and returns the set `S` of newly-fixed indices.
"""
function apply_orbital_fixing!(varbounds::IntegerBounds, orbits_fn::Function)
    orbits = orbits_fn(varbounds)

    is_f0(e) = haskey(varbounds.upper_bounds, e) && varbounds.upper_bounds[e] <= 0.0
    is_f1(e) = haskey(varbounds.lower_bounds, e) && varbounds.lower_bounds[e] >= 1.0

    S = Int[]
    for orbit in orbits
        any(is_f0, orbit) || continue
        for e in orbit
            if !is_f0(e) && !is_f1(e)
                push!(S, e)
            end
        end
    end

    for e in S
        delete!(varbounds.lower_bounds, e)   # no-op if absent
        varbounds.upper_bounds[e] = 0.0
    end

    return S
end

"""
Return a fresh single-atom active set whose atom satisfies `varbounds`.
Returns `nothing` if the bounds are infeasible (caller should prune).
"""
function fresh_active_set(tree, varbounds, n_vars)
    build_LMO(
        tree.root.problem.tlmo,
        tree.root.problem.integer_variable_bounds,
        varbounds,
        tree.root.problem.integer_variables,
    )
    if check_feasibility(tree.root.problem.tlmo) == INFEASIBLE
        return nothing
    end
    v = compute_extreme_point(tree.root.problem.tlmo, ones(n_vars))
    return FrankWolfe.ActiveSet([(1.0, v)])
end


"""
		construct_reynolds_operator(orbits::Vector{Vector{Int}},tree.root.options[:variant].dimension::Int)

Given the orbits constructs the Reynolds Operator which is used by symmetric frank wolfe
"""
function construct_reynolds_operator(orbits::Vector{Vector{Int}})
	function reynolds(x::Vector{Float64})
		output = copy(x)
		avg = 0.0
		for orbit in orbits
			avg = 0.0
			orbit_size = length(orbit)
			for index in orbit
				avg += x[index]
			end
			avg = avg / orbit_size
			for index in orbit
				output[index] = avg
			end
		end
		return output
	end
	
	return reynolds
end

function default_reynolds_constructor()
	function reynolds(x::Vector{Float64})
		return x
	end
	return reynolds
end

# utility function to print the values of the parameters
_value_to_print(::BestFirstSearch) = "Move best bound"
_value_to_print(::PartialStrongBranching) = "Partial strong branching"
_value_to_print(::HybridStrongBranching) = "Hybrid strong branching"
_value_to_print(::MOST_INFEASIBLE) = "Most infeasible"
_value_to_print(::PseudocostBranching) = "Pseudocost"
_value_to_print(::Hierarchy) = "Hierarchy Branching"
_value_to_print(::LargestGradient) = "Largest Gradient"
_value_to_print(::LargestMostInfeasibleGradient) = "Largest most infeasible gradient"
_value_to_print(::LargestIndex) = "Largest Index"
_value_to_print(::RandomBranching) = "Uniform Random Choice"
_value_to_print(::BiasedDepthFirstSearch) = "BiasedDepthFirstSearch"
_value_to_print(::DepthFirstSearch) = "DepthFirstSearch"
