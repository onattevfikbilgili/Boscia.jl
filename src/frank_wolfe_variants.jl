
"""
Frank-Wolfe variant used to compute the problems at node level.
A `FrankWolfeVariant` must implement
```
solve_frank_wolfe(fw::FrankWolfeVariant, f, grad!, lmo, active_set, line_search, epsilon, max_iteration,
	added_dropped_vertices, use_extra_vertex_storage, callback, lazy, timeout, verbose, workspace))
```
It may also implement `build_frank_wolfe_workspace(x)` which creates a
workspace structure that is passed as last argument to `solve_frank_wolfe`.
"""
abstract type FrankWolfeVariant end
abstract type DecompositionInvariant <: FrankWolfeVariant end
abstract type SimpleFrankWolfe <: FrankWolfeVariant end


# default printing for FrankWolfeVariant is just showing the type
Base.print(io::IO, fw::FrankWolfeVariant) = print(io, split(string(typeof(fw)), ".")[end])

"""
	solve_frank_wolfe(fw::FrankWolfeVariant, f, grad!, lmo, active_set, line_search, epsilon, max_iteration,
	added_dropped_vertices, use_extra_vertex_storage, callback, lazy, timeout, verbose, workspace)

Returns the optimal solution x to the node problem, its primal and dual gap and the active set. 
"""
function solve_frank_wolfe end

build_frank_wolfe_workspace(::FrankWolfeVariant, x) = nothing


function Base.convert(::Type{V1}, v2::V2) where {V1<:FrankWolfeVariant,V2<:FrankWolfeVariant}
    return V1()
end

"""
	Away-Frank-Wolfe

In every iteration, it computes the worst performing vertex, called away vertex, in the active set with regard to the gradient.
If enough local progress can be made, weight is shifted from the away vertex to all other vertices. 

In case lazification is activated, the FW vertex is only computed if not enough local progress can be guaranteed.
"""
struct AwayFrankWolfe <: FrankWolfeVariant end

function solve_frank_wolfe(
    frank_wolfe_variant::AwayFrankWolfe,
    f,
    grad!,
    lmo,
    active_set;
    line_search::FrankWolfe.LineSearchMethod=FrankWolfe.Secant(),
    epsilon=1e-7,
    max_iteration=10000,
    add_dropped_vertices=false,
    use_extra_vertex_storage=false,
    extra_vertex_storage=nothing,
    callback=nothing,
    lazy=false,
    lazy_tolerance=2.0,
    timeout=Inf,
    verbose=false,
    workspace=nothing,
    kwargs...,
)
    x, _, primal, dual_gap, status, _, active_set = FrankWolfe.away_frank_wolfe(
        f,
        grad!,
        lmo,
        active_set,
        epsilon=epsilon,
        max_iteration=max_iteration,
        line_search=line_search,
        callback=callback,
        lazy=lazy,
        lazy_tolerance=lazy_tolerance,
        timeout=timeout,
        add_dropped_vertices=add_dropped_vertices,
        use_extra_vertex_storage=use_extra_vertex_storage,
        extra_vertex_storage=extra_vertex_storage,
        verbose=verbose,
    )

    return x, primal, dual_gap, status, active_set
end

Base.print(io::IO, ::AwayFrankWolfe) = print(io, "Away-Frank-Wolfe")


"""
    Blended Conditional Gradient
"""
struct BlendedConditionalGradient <: FrankWolfeVariant end

function solve_frank_wolfe(
    frank_wolfe_variant::BlendedConditionalGradient,
    f,
    grad!,
    lmo,
    active_set;
    line_search::FrankWolfe.LineSearchMethod=FrankWolfe.Secant(),
    epsilon=1e-7,
    max_iteration=10000,
    add_dropped_vertices=false,
    use_extra_vertex_storage=false,
    extra_vertex_storage=nothing,
    callback=nothing,
    lazy=false,
    lazy_tolerance=2.0,
    timeout=Inf,
    verbose=false,
    workspace=nothing,
    kwargs...,
)
    x, _, primal, dual_gap, status, _, active_set = blended_conditional_gradient(
        f,
        grad!,
        lmo,
        active_set,
        line_search=line_search,
        epsilon=epsilon,
        max_iteration=max_iteration,
        add_dropped_vertices=add_dropped_vertices,
        use_extra_vertex_storage=use_extra_vertex_storage,
        extra_vertex_storage=extra_vertex_storage,
        callback=callback,
        timeout=timeout,
        verbose=verbose,
        sparsity_control=lazy_tolerance,
    )

    return x, primal, dual_gap, status, active_set
end

Base.print(io::IO, ::BlendedConditionalGradient) = print(io, "Blended Conditional Gradient")

"""
    Pairwise FrankWolfe
"""

struct PairwiseFrankWolfe <: FrankWolfeVariant end

function solve_frank_wolfe(
    frank_wolfe_variant::PairwiseFrankWolfe,
    f,
    grad!,
    lmo,
    active_set;
    line_search::FrankWolfe.LineSearchMethod=FrankWolfe.Secant(),
    epsilon=1e-7,
    max_iteration=10000,
    add_dropped_vertices=false,
    use_extra_vertex_storage=false,
    extra_vertex_storage=nothing,
    callback=nothing,
    lazy=false,
    lazy_tolerance=2.0,
    timeout=Inf,
    verbose=false,
    workspace=nothing,
    kwargs...,
)
    x, _, primal, dual_gap, status, _, active_set =
        FrankWolfe.blended_pairwise_conditional_gradient(
            f,
            grad!,
            lmo,
            active_set,
            line_search=line_search,
            epsilon=epsilon,
            max_iteration=max_iteration,
            add_dropped_vertices=add_dropped_vertices,
            use_extra_vertex_storage=use_extra_vertex_storage,
            extra_vertex_storage=extra_vertex_storage,
            callback=callback,
            lazy=lazy,
            sparsity_control=lazy_tolerance,
            timeout=timeout,
            verbose=verbose,
        )
    return x, primal, dual_gap, status, active_set
end

Base.print(io::IO, ::PairwiseFrankWolfe) = print(io, "Pairwise Frank-Wolfe")

"""
	Blended Pairwise Conditional Gradient
"""
struct BlendedPairwiseConditionalGradient <: FrankWolfeVariant end

function solve_frank_wolfe(
    frank_wolfe_variant::BlendedPairwiseConditionalGradient,
    f,
    grad!,
    lmo,
    active_set;
    line_search::FrankWolfe.LineSearchMethod=FrankWolfe.Secant(),
    epsilon=1e-7,
    max_iteration=10000,
    add_dropped_vertices=false,
    use_extra_vertex_storage=false,
    extra_vertex_storage=nothing,
    callback=nothing,
    lazy=false,
    lazy_tolerance=2.0,
    timeout=Inf,
    verbose=false,
    workspace=nothing,
    kwargs...,
)
    x, _, primal, dual_gap, status, _, active_set =
        FrankWolfe.blended_pairwise_conditional_gradient(
            f,
            grad!,
            lmo,
            active_set,
            line_search=line_search,
            epsilon=epsilon,
            max_iteration=max_iteration,
            add_dropped_vertices=add_dropped_vertices,
            use_extra_vertex_storage=use_extra_vertex_storage,
            extra_vertex_storage=extra_vertex_storage,
            callback=callback,
            lazy=lazy,
            sparsity_control=lazy_tolerance,
            timeout=timeout,
            verbose=verbose,
        )
    return x, primal, dual_gap, status, active_set
end

Base.print(io::IO, ::BlendedPairwiseConditionalGradient) =
    print(io, "Blended Pairwise Conditional Gradient")

"""
   DICG-Frank-Wolfe

The Decomposition-invariant Frank-Wolfe. 

"""
struct DecompositionInvariantConditionalGradient <: DecompositionInvariant
    use_strong_lazy::Bool
    use_warm_start::Bool
    use_strong_warm_start::Bool
    build_dicg_start_point::Function
end

function DecompositionInvariantConditionalGradient(;
    use_strong_lazy=false,
    use_warm_start=false,
    use_strong_warm_start=false,
    build_dicg_start_point=trivial_build_decomposition_invariant_start_iterate,
)
    return DecompositionInvariantConditionalGradient(
        use_strong_lazy,
        use_warm_start,
        use_strong_warm_start,
        build_dicg_start_point,
    )
end

function solve_frank_wolfe(
    frank_wolfe_variant::DecompositionInvariantConditionalGradient,
    f,
    grad!,
    lmo,
    active_set;
    line_search::FrankWolfe.LineSearchMethod=FrankWolfe.Secant(),
    epsilon=1e-7,
    max_iteration=10000,
    callback=nothing,
    lazy=false,
    lazy_tolerance=2.0,
    timeout=Inf,
    verbose=false,
    workspace=nothing,
    pre_computed_set=nothing,
    domain_oracle=_trivial_domain,
    decomposition_invariant_starting_point=nothing,
    kwargs...,
)
    x0 = initialize_decomposition_invariant_starting_point(
        lmo,
        active_set,
        pre_computed_set,
        frank_wolfe_variant.build_dicg_start_point;
        starting_point=decomposition_invariant_starting_point,
        domain_oracle=domain_oracle,
    )
    if x0 === nothing
        return NaN, Inf, Inf, pre_computed_set
    end

    # In case of the postprocessing, no callback is provided.
    DICG_callback =
        callback !== nothing ? make_precomputed_set_callback(callback, pre_computed_set) : nothing

    x, _, primal, dual_gap, status, _ = FrankWolfe.decomposition_invariant_conditional_gradient(
        f,
        grad!,
        lmo,
        x0;
        line_search=line_search,
        epsilon=epsilon,
        max_iteration=max_iteration,
        verbose=verbose,
        timeout=timeout,
        lazy=lazy,
        use_strong_lazy=frank_wolfe_variant.use_strong_lazy,
        linesearch_workspace=workspace,
        sparsity_control=lazy_tolerance,
        callback=DICG_callback,
        extra_vertex_storage=pre_computed_set,
    )
    cleanup_precomputed_set_after_solve!(
        pre_computed_set,
        lmo,
        x,
        frank_wolfe_variant.use_strong_warm_start,
    )

    return x, primal, dual_gap, status, pre_computed_set
end

Base.print(io::IO, ::DecompositionInvariantConditionalGradient) =
    print(io, "Decompostion-Invariant-Frank-Wolfe")

"""
   BDICG-Frank-Wolfe

The Decomposition-invariant Frank-Wolfe. 

"""
struct BlendedDecompositionInvariantConditionalGradient <: DecompositionInvariant
    use_strong_lazy::Bool
    use_warm_start::Bool
    use_strong_warm_start::Bool
    build_bdicg_start_point::Function
end

function BlendedDecompositionInvariantConditionalGradient(;
    use_strong_lazy=false,
    use_warm_start=false,
    use_strong_warm_start=false,
    build_bdicg_start_point=trivial_build_decomposition_invariant_start_iterate,
)
    return BlendedDecompositionInvariantConditionalGradient(
        use_strong_lazy,
        use_warm_start,
        use_strong_warm_start,
        build_bdicg_start_point,
    )
end

function solve_frank_wolfe(
    frank_wolfe_variant::BlendedDecompositionInvariantConditionalGradient,
    f,
    grad!,
    lmo,
    active_set;
    line_search::FrankWolfe.LineSearchMethod=FrankWolfe.Secant(),
    epsilon=1e-7,
    max_iteration=10000,
    callback=nothing,
    lazy=false,
    lazy_tolerance=2.0,
    timeout=Inf,
    verbose=false,
    workspace=nothing,
    pre_computed_set=nothing,
    domain_oracle=_trivial_domain,
    decomposition_invariant_starting_point=nothing,
    kwargs...,
)
    x0 = initialize_decomposition_invariant_starting_point(
        lmo,
        active_set,
        pre_computed_set,
        frank_wolfe_variant.build_bdicg_start_point;
        starting_point=decomposition_invariant_starting_point,
        domain_oracle=domain_oracle,
    )
    if x0 === nothing
        return NaN, Inf, Inf, pre_computed_set
    end

    # In case of the postprocessing, no callback is provided.
    BDICG_callback =
        callback !== nothing ? make_precomputed_set_callback(callback, pre_computed_set) : nothing

    x, _, primal, dual_gap, status, _ =
        FrankWolfe.blended_decomposition_invariant_conditional_gradient(
            f,
            grad!,
            lmo,
            x0;
            line_search=line_search,
            epsilon=epsilon,
            max_iteration=max_iteration,
            verbose=verbose,
            timeout=timeout,
            lazy=lazy,
            use_strong_lazy=frank_wolfe_variant.use_strong_lazy,
            linesearch_workspace=workspace,
            sparsity_control=lazy_tolerance,
            callback=BDICG_callback,
            extra_vertex_storage=pre_computed_set,
        )
    cleanup_precomputed_set_after_solve!(
        pre_computed_set,
        lmo,
        x,
        frank_wolfe_variant.use_strong_warm_start,
    )

    return x, primal, dual_gap, status, pre_computed_set
end

Base.print(io::IO, ::BlendedDecompositionInvariantConditionalGradient) =
    print(io, "Blended-Decompostion-Invariant-Frank-Wolfe")

"""
	Vanilla-Frank-Wolfe

The standard variant of Frank-Wolfe. In each iteration, the vertex v minimizing ∇f * (x-v) is computed. 

Lazification cannot be used in this setting.
"""
struct StandardFrankWolfe <: FrankWolfeVariant end

function solve_frank_wolfe(
    frank_wolfe_variant::StandardFrankWolfe,
    f,
    grad!,
    lmo,
    active_set;
    line_search::FrankWolfe.LineSearchMethod=FrankWolfe.Secant(),
    epsilon=1e-7,
    max_iteration=10000,
    add_dropped_vertices=false,
    use_extra_vertex_storage=false,
    extra_vertex_storage=nothing,
    callback=nothing,
    lazy=false,
    lazy_tolerance=2.0,
    timeout=Inf,
    verbose=false,
    workspace=nothing,
    kwargs...,
)
    # If the flag away_steps is set to false, away_frank_wolfe performs Vanilla.
    # Observe that the lazy flag is only observed if away_steps is set to true, so it can neglected. 
    x, _, primal, dual_gap, status, _, active_set = FrankWolfe.away_frank_wolfe(
        f,
        grad!,
        lmo,
        active_set,
        away_steps=false,
        epsilon=epsilon,
        max_iteration=max_iteration,
        line_search=line_search,
        callback=callback,
        timeout=timeout,
        add_dropped_vertices=add_dropped_vertices,
        use_extra_vertex_storage=use_extra_vertex_storage,
        extra_vertex_storage=extra_vertex_storage,
        verbose=verbose,
    )
    return x, primal, dual_gap, status, active_set
end

Base.print(io::IO, ::StandardFrankWolfe) = print(io, "StandardFrank-Wolfe")

"""
	Stochastic Frank Wolfe

Stochastic Frank Wolfe uses a stochastic gradient oracle for Frank-Wolfe iterations where full gradient evaluation is expensive.

After each run of stochastic Frank-Wolfe a full gradient evaluation is used to get a dual bound that verifies convergence.

If the desired gap has not been reached then blended pairwise Frank-Wolfe is used starting from the position provided by stochastic frank wolfe. 

"""

struct StochasticFrankWolfe <: SimpleFrankWolfe
	dimension::Int
	objective::FrankWolfe.AbstractStochasticObjective
	batch_size::Int
	use_BPCG::Bool
	BPCG_line_search::FrankWolfe.LineSearchMethod
	BPCG_max_iter::Int
	BPCG_verbose::Bool
end

function StochasticFrankWolfe(
    dimension::Int,
    objective::FrankWolfe.AbstractStochasticObjective,
    batch_size::Int;
    use_BPCG::Bool = true,
    BPCG_line_search::FrankWolfe.LineSearchMethod = FrankWolfe.Secant(),
    BPCG_max_iter::Int = 50,
    BPCG_verbose::Bool = false,
)
    return StochasticFrankWolfe(
        dimension,
        objective,
        batch_size,
        use_BPCG,
        BPCG_line_search,
        BPCG_max_iter,
        BPCG_verbose,
    )
end

function solve_frank_wolfe(
    fw::StochasticFrankWolfe,
    f,
    grad!,
    lmo,
    active_set;
    line_search::FrankWolfe.LineSearchMethod = FrankWolfe.Nonconvex(),
    epsilon = 1e-7,
    max_iteration = 10000,
    add_dropped_vertices = false,
    use_extra_vertex_storage = false,
    extra_vertex_storage = nothing,
    callback = nothing,
    lazy = false,
    lazy_tolerance = 2.0,
    timeout = Inf,
    verbose = false,
    workspace = nothing,
    kwargs...,
)
    x0 = FrankWolfe.compute_extreme_point(lmo, rand(fw.dimension))

    x, _, primal_stoch, dual_gap_stoch, status, _ =
        FrankWolfe.stochastic_frank_wolfe(
            fw.objective,
            lmo,
            x0;
            max_iteration = max_iteration,
            batch_size = fw.batch_size,
            verbose = verbose,
            use_full_evaluation = true,
            line_search = line_search,
            epsilon = epsilon,
            print_iter = 1000,
            trajectory = false,
            rng = Random.GLOBAL_RNG,
            batch_iterator = nothing,
            callback = callback,
            timeout = timeout,
        )

    # deterministic Boscia objective, not tree.root.problem.f
    primal = f(x)
    scale = primal_stoch > 0 ? primal / primal_stoch : 1.0
    dual_gap = dual_gap_stoch * scale
    
    # use 50 steps of BPCG if
    if(dual_gap < epsilon && fw.use_BPCG)
    	x, _, primal, dual_gap, status, _, _ = FrankWolfe.blended_pairwise_conditional_gradient(f, grad!, lmo, x, max_iteration=fw.BPCG_max_iter, line_search=fw.BPCG_line_search, verbose=verbose, trajectory=false);
	end

    return x, primal, dual_gap, status, nothing
end
    
Base.print(io::IO, ::StochasticFrankWolfe) = print(io, "Stochastic-FrankWolfe")

"""
		Symmetric Frank Wolfe

Symmetric Frank Wolfe exploits a group action acting on the domain of the objective function that is an invariant of the objective and maps (continuous)feasible solutions onto other feasibles solutions.
The Reynolds operator defined by is action is used on the LMO, and frank wolfe iterates in image of the feasible reigon under the reynolds operator.
Reynolds operator wraps around the node BLMO, so primal solutions provided by the LMO can still be used to update the incumbent solution.
"""

mutable struct SymmetricFrankWolfe <: SimpleFrankWolfe
	orbits_fn::Function
	Reynolds_Operator::Function
	dimension::Int
end

struct ReynoldsLMO <: FrankWolfe.LinearMinimizationOracle
	Reynolds_Operator::Function
	original_lmo::FrankWolfe.LinearMinimizationOracle
end

function FrankWolfe.compute_extreme_point(
    lmo::ReynoldsLMO,
    direction;
    v = nothing,
    kwargs...
)
	return lmo.Reynolds_Operator(Frank_Wolfe.compute_extreme_point(lmo.original_lmo,direction))
end

function solve_frank_wolfe(
    fw::SymmetricFrankWolfe,
    f,
    grad!,
    lmo,
    active_set=nothing;
    line_search::FrankWolfe.LineSearchMethod = FrankWolfe.Nonconvex(),
    epsilon = 1e-7,
    max_iteration = 10000,
    add_dropped_vertices = false,
    use_extra_vertex_storage = false,
    extra_vertex_storage = nothing,
    callback = nothing,
    lazy = false,
    lazy_tolerance = 2.0,
    timeout = Inf,
    verbose = false,
    workspace = nothing,
    kwargs...,
)
	#define the symmetric LMO
	symmetric_lmo = ReynoldsLMO(fw.Reynolds_Operator,lmo)
	#get a randomized starting point
    x0 = FrankWolfe.compute_extreme_point(symmetric_lmo, rand(fw.dimension))
    #use blended pairwise frank wolfe
    x, _, primal, dual_gap, status, _, active_set =
        FrankWolfe.blended_pairwise_conditional_gradient(
            f,
            grad!,
            symmetric_lmo,
            x0,
            line_search=line_search,
            epsilon=epsilon,
            max_iteration=max_iteration,
            add_dropped_vertices=add_dropped_vertices,
            use_extra_vertex_storage=use_extra_vertex_storage,
            extra_vertex_storage=extra_vertex_storage,
            callback=callback,
            lazy=lazy,
            sparsity_control=lazy_tolerance,
            timeout=timeout,
            verbose=verbose,
        )
    
    return x, primal, dual_gap, status, nothing
end
