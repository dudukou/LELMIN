"""Generic fixed-discrete-variable LNS for Pyomo MINLP models."""

from __future__ import annotations

import math
import secrets
import time
from collections import Counter
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Iterator, Mapping, Sequence

import numpy as np
from pyomo.core.expr.visitor import identify_variables
from pyomo.environ import (
    Constraint,
    Objective,
    SolverFactory,
    SolverStatus,
    Var,
    minimize,
    value,
)
from pyomo.opt import TerminationCondition

from .common import finite_scores


ScoreFunction = Callable[..., Sequence[float]]
DEFAULT_NLP_TIME_LIMIT_S = 3 * 60.0
DEFAULT_FEASIBILITY_TOLERANCE = 1e-6


@dataclass(frozen=True)
class DiscreteVariable:
    """Metadata needed to mutate and fix one Pyomo discrete variable."""

    name: str
    lower: int
    upper: int
    binary: bool


@dataclass(frozen=True)
class MINLPEvaluation:
    objective: float | None
    feasible: bool
    status: str
    max_constraint_violation: float | None = None
    max_bound_violation: float | None = None


@dataclass(frozen=True)
class MINLPLNSConfig:
    iterations: int = 1000
    destroy_fractions: tuple[float, ...] = (0.01, 0.05, 0.10, 0.20)
    repair_operators: tuple[str, ...] = ("random", "greedy")
    initial_trials: int = 20
    solver: str = "ipopt"
    state_time_limit_s: float = DEFAULT_NLP_TIME_LIMIT_S
    feasibility_tolerance: float = DEFAULT_FEASIBILITY_TOLERANCE
    aos_mu: float = 0.2
    aos_epsilon: float = 0.05
    time_limit_s: float | None = 7200.0
    sa_t0: float = 1000.0
    sa_alpha: float = 0.995


@dataclass(frozen=True)
class MINLPLNSResult:
    initial_objective: float | None
    best_objective: float | None
    best_state: tuple[int, ...]
    iterations: int
    evaluations: int
    feasible_evaluations: int
    improvements: int
    seed: int
    operator_weights: Mapping[str, float]
    elapsed_s: float = 0.0
    stop_reason: str = "iterations_completed"
    best_solution: Mapping[str, float] = field(default_factory=dict)
    evaluation_status_counts: Mapping[str, int] = field(default_factory=dict)
    cache_hits: int = 0
    cache_misses: int = 0

    def as_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["best_state"] = list(self.best_state)
        return payload


def collect_discrete_variables(model: Any) -> tuple[DiscreteVariable, ...]:
    """Collect unfixed discrete variables, respecting their actual bounds."""

    variables: list[DiscreteVariable] = []
    for variable in model.component_data_objects(Var, active=True, descend_into=True):
        if not (variable.is_binary() or variable.is_integer()):
            continue
        if variable.fixed:
            continue
        if variable.is_binary():
            lower = max(0, int(math.ceil(float(value(variable.lb)))))
            upper = min(1, int(math.floor(float(value(variable.ub)))))
        else:
            if variable.lb is None or variable.ub is None:
                raise ValueError(
                    f"integer variable {variable.name!r} must have finite bounds"
                )
            lower = int(math.ceil(float(value(variable.lb))))
            upper = int(math.floor(float(value(variable.ub))))
        if lower > upper:
            raise ValueError(f"invalid bounds for {variable.name!r}")
        variables.append(
            DiscreteVariable(
                name=str(variable.name),
                lower=lower,
                upper=upper,
                binary=bool(variable.is_binary()),
            )
        )
    return tuple(variables)


def project_discrete_state(
    state: Sequence[int | float],
    variables: Sequence[DiscreteVariable],
) -> tuple[int, ...]:
    if len(state) != len(variables):
        raise ValueError("discrete state length does not match the model")
    return tuple(
        max(spec.lower, min(spec.upper, int(round(float(raw)))))
        for raw, spec in zip(state, variables)
    )


def model_initial_state(
    model: Any,
    variables: Sequence[DiscreteVariable],
) -> tuple[int, ...]:
    values = []
    for spec in variables:
        variable = model.find_component(spec.name)
        raw = variable.value if variable is not None else None
        values.append(spec.lower if raw is None else raw)
    return project_discrete_state(values, variables)


@contextmanager
def assigned_discrete_state(
    model: Any,
    variables: Sequence[DiscreteVariable],
    state: Sequence[int | float],
    *,
    fix: bool | None,
) -> Iterator[None]:
    """Temporarily assign a discrete state and optionally change fixedness."""

    projected = project_discrete_state(state, variables)
    model_variables = [model.find_component(spec.name) for spec in variables]
    if any(variable is None for variable in model_variables):
        missing = [
            spec.name
            for spec, variable in zip(variables, model_variables)
            if variable is None
        ]
        raise ValueError(f"model is missing discrete variables: {missing[:5]}")
    previous = [(variable.fixed, variable.value) for variable in model_variables]
    for variable, discrete_value in zip(model_variables, projected):
        if variable.fixed and variable.value != discrete_value:
            raise ValueError(f"candidate changes fixed variable {variable.name!r}")
    try:
        for variable, discrete_value, (was_fixed, _) in zip(model_variables, projected, previous):
            variable.set_value(discrete_value)
            if fix is True:
                variable.fix(discrete_value)
            elif fix is False and not was_fixed:
                variable.unfix()
        yield
    finally:
        for variable, (was_fixed, old_value) in zip(model_variables, previous):
            variable.set_value(old_value)
            if was_fixed:
                variable.fix()
            else:
                variable.unfix()


def _maximum_violations(model: Any) -> tuple[float, float]:
    max_constraint = 0.0
    for constraint in model.component_data_objects(
        Constraint, active=True, descend_into=True
    ):
        body = float(value(constraint.body))
        if not math.isfinite(body):
            return math.inf, math.inf
        if constraint.has_lb():
            if not math.isfinite(float(value(constraint.lower))):
                return math.inf, math.inf
            max_constraint = max(
                max_constraint,
                float(value(constraint.lower)) - body,
            )
        if constraint.has_ub():
            if not math.isfinite(float(value(constraint.upper))):
                return math.inf, math.inf
            max_constraint = max(
                max_constraint,
                body - float(value(constraint.upper)),
            )

    max_bound = 0.0
    for variable in model.component_data_objects(
        Var, active=True, descend_into=True
    ):
        raw = variable.value
        if raw is None:
            return math.inf, math.inf
        current = float(value(raw))
        if not math.isfinite(current):
            return math.inf, math.inf
        if variable.lb is not None:
            if not math.isfinite(float(value(variable.lb))):
                return math.inf, math.inf
            max_bound = max(max_bound, float(value(variable.lb)) - current)
        if variable.ub is not None:
            if not math.isfinite(float(value(variable.ub))):
                return math.inf, math.inf
            max_bound = max(max_bound, current - float(value(variable.ub)))
    return max(0.0, max_constraint), max(0.0, max_bound)


def _termination_status(termination: Any) -> str:
    infeasible_conditions = {
        TerminationCondition.infeasible,
        TerminationCondition.infeasibleOrUnbounded,
    }
    no_solution = getattr(TerminationCondition, "noSolution", None)
    if no_solution is not None:
        infeasible_conditions.add(no_solution)
    if termination in infeasible_conditions:
        return "infeasible"
    if termination in {
        TerminationCondition.optimal,
        TerminationCondition.locallyOptimal,
    }:
        return "feasible"
    return "numerical_failure"


def solve_fixed_discrete_state(
    model: Any,
    variables: Sequence[DiscreteVariable],
    state: Sequence[int | float],
    *,
    solver_name: str = "ipopt",
    time_limit_s: float = DEFAULT_NLP_TIME_LIMIT_S,
    feasibility_tolerance: float = DEFAULT_FEASIBILITY_TOLERANCE,
    solver_options: Mapping[str, Any] | None = None,
    cache_statistics: dict | None = None,
) -> MINLPEvaluation:
    """Fix all discrete variables, solve the remaining NLP, and verify it."""
    import os
    settings = dict(solver_name=solver_name, time_limit_s=time_limit_s,
                    feasibility_tolerance=feasibility_tolerance, solver_options=solver_options)
    def solve():
        return _solve_fixed_discrete_state_uncached(model, variables, state, **settings)
    if os.environ.get("LELMIN_STATE_CACHE_DIR"):
        from .minlp_cache import cached_solve
        return cached_solve(model, variables, state, solve, settings, cache_statistics)
    if cache_statistics is not None:
        cache_statistics["actual_nlp_calls"] = cache_statistics.get("actual_nlp_calls", 0) + 1
    return solve()


def _solve_fixed_discrete_state_uncached(
    model: Any,
    variables: Sequence[DiscreteVariable],
    state: Sequence[int | float],
    *,
    solver_name: str = "ipopt",
    time_limit_s: float = DEFAULT_NLP_TIME_LIMIT_S,
    feasibility_tolerance: float = DEFAULT_FEASIBILITY_TOLERANCE,
    solver_options: Mapping[str, Any] | None = None,
) -> MINLPEvaluation:

    solver = SolverFactory(solver_name)
    if solver is None or not solver.available(exception_flag=False):
        return MINLPEvaluation(None, False, "solver_unavailable")

    options = dict(solver_options or {})
    if solver_name.lower() == "ipopt":
        options["max_cpu_time"] = max(0.01, min(
            float(options.get("max_cpu_time", time_limit_s)), float(time_limit_s)
        ))
        options.setdefault("tol", 1e-9)
        options.setdefault("bound_relax_factor", 0.0)
        options.setdefault("acceptable_tol", 1e-5)
        options.setdefault("acceptable_compl_inf_tol", 1e-5)
        options.setdefault("acceptable_iter", 8)
        options.setdefault("max_iter", 3000)
        options.setdefault(
            "acceptable_constr_viol_tol",
            min(1e-7, float(feasibility_tolerance)),
        )
        options.setdefault("print_level", 0)
    solver.options.update(options)

    try:
        with assigned_discrete_state(model, variables, state, fix=True):
            results = solver.solve(model, tee=False, load_solutions=False)
            termination = results.solver.termination_condition
            status = _termination_status(termination)
            acceptable = (
                results.solver.status in {SolverStatus.ok, SolverStatus.warning}
                and status == "feasible"
            )
            if not acceptable:
                return MINLPEvaluation(None, False, status)
            try:
                model.solutions.load_from(results)
            except Exception:
                return MINLPEvaluation(None, False, "numerical_failure")

            max_constraint, max_bound = _maximum_violations(model)
            if not all(math.isfinite(error) for error in (max_constraint, max_bound)):
                return MINLPEvaluation(None, False, "numerical_failure")
            feasible = (
                max_constraint <= float(feasibility_tolerance)
                and max_bound <= float(feasibility_tolerance)
            )
            objectives = list(
                model.component_data_objects(
                    Objective, active=True, descend_into=True
                )
            )
            if len(objectives) != 1:
                return MINLPEvaluation(None, False, "invalid_objective_count")
            objective = (
                float(value(objectives[0]))
                if feasible and objectives
                else None
            )
            if objective is not None and not math.isfinite(objective):
                return MINLPEvaluation(None, False, "numerical_failure")
            return MINLPEvaluation(
                objective=objective,
                feasible=bool(feasible and objective is not None),
                status="feasible" if feasible else "verification_failed",
                max_constraint_violation=max_constraint,
                max_bound_violation=max_bound,
            )
    except Exception:
        return MINLPEvaluation(None, False, "numerical_failure")


def default_compute_neighbor_score(
    model: Any,
    discrete_names: Sequence[str],
    base: float = 1.0,
    **_: Any,
) -> list[float]:
    """Score discrete variables by active-constraint incidence and residual."""

    name_to_index = {name: index for index, name in enumerate(discrete_names)}
    scores = [float(base)] * len(discrete_names)
    for constraint in model.component_data_objects(
        Constraint, active=True, descend_into=True
    ):
        try:
            body_value = float(value(constraint.body))
            residual = 0.0
            if constraint.has_lb():
                residual = max(
                    residual,
                    float(value(constraint.lower)) - body_value,
                )
            if constraint.has_ub():
                residual = max(
                    residual,
                    body_value - float(value(constraint.upper)),
                )
            weight = float(base) + math.log1p(max(0.0, residual))
            variables = identify_variables(constraint.body, include_fixed=True)
        except Exception:
            continue
        for variable in variables:
            index = name_to_index.get(str(variable.name))
            if index is not None:
                scores[index] += weight
    return scores


def _coerce_evaluation(raw: MINLPEvaluation | float | None) -> MINLPEvaluation:
    if isinstance(raw, MINLPEvaluation):
        if not raw.feasible:
            return MINLPEvaluation(None, False, raw.status)
        if raw.objective is None or not math.isfinite(float(raw.objective)):
            return MINLPEvaluation(None, False, "numerical_failure")
        if raw.status != "feasible" or any(
            error is not None and (not math.isfinite(error) or error < 0)
            for error in (raw.max_constraint_violation, raw.max_bound_violation)
        ):
            return MINLPEvaluation(None, False, "invalid_evaluation")
        return raw
    if raw is None:
        return MINLPEvaluation(None, False, "infeasible")
    objective = float(raw)
    if not math.isfinite(objective):
        return MINLPEvaluation(None, False, "numerical_failure")
    return MINLPEvaluation(objective, True, "feasible")


def _objective_is_minimized(model: Any) -> bool:
    objectives = list(
        model.component_data_objects(Objective, active=True, descend_into=True)
    )
    return not objectives or objectives[0].sense == minimize


def _alternative_values(
    current: int,
    variable: DiscreteVariable,
) -> tuple[int, ...]:
    if variable.binary:
        return (1 - int(current),)
    width = variable.upper - variable.lower
    if width <= 20:
        return tuple(
            candidate
            for candidate in range(variable.lower, variable.upper + 1)
            if candidate != current
        )
    candidates = {
        variable.lower,
        variable.upper,
        max(variable.lower, current - 1),
        min(variable.upper, current + 1),
    }
    candidates.discard(current)
    return tuple(sorted(candidates))


def _weighted_destroy_indices(
    scores: Sequence[float],
    count: int,
    rng: np.random.Generator,
) -> tuple[int, ...]:
    n = len(scores)
    count = max(1, min(int(count), n))
    values = np.asarray(scores, dtype=float)
    values = np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
    values -= values.min(initial=0.0)
    values += 1e-9
    probabilities = values / values.sum()
    return tuple(
        int(index)
        for index in rng.choice(n, size=count, replace=False, p=probabilities)
    )


def run_minlp_lns(
    model: Any,
    score_fn: ScoreFunction = default_compute_neighbor_score,
    *,
    config: MINLPLNSConfig | None = None,
    initial_state: Sequence[int | float] | None = None,
    seed: int | None = None,
    iteration_callback: Callable[[Mapping[str, Any]], None] | None = None,
    evaluator: Callable[[Sequence[int]], MINLPEvaluation | float | None] | None = None,
) -> MINLPLNSResult:
    """Run bounded LNS with coherent incumbent values and S12-style rewards.

    The wall budget is checked between evaluations. IPOPT's per-call CPU
    limit is capped by the remaining budget; it is not a process deadline.
    A custom evaluator must leave its continuous witness on the supplied model.
    A successful run leaves the model at its reported best point.
    """
    settings = config or MINLPLNSConfig()
    if settings.iterations < 0 or settings.initial_trials < 0:
        raise ValueError("iterations and initial_trials must be nonnegative")
    if not settings.destroy_fractions or any(
        not math.isfinite(f) or not 0 < f <= 1 for f in settings.destroy_fractions
    ):
        raise ValueError("destroy fractions must be in (0, 1]")
    if not settings.repair_operators or set(settings.repair_operators) - {"random", "greedy"}:
        raise ValueError("repair operators must be random or greedy")
    for number in (settings.state_time_limit_s, settings.feasibility_tolerance, settings.sa_t0):
        if not math.isfinite(number) or number <= 0:
            raise ValueError("solver limits, tolerance and temperature must be positive and finite")
    if not 0 < settings.sa_alpha <= 1 or not 0 <= settings.aos_mu <= 1 or not 0 <= settings.aos_epsilon <= 1:
        raise ValueError("invalid cooling or AOS parameters")
    if settings.time_limit_s is not None and (
        not math.isfinite(settings.time_limit_s) or settings.time_limit_s <= 0
    ):
        raise ValueError("time_limit_s must be positive and finite, or None")

    started = time.monotonic()
    deadline = None if settings.time_limit_s is None else started + settings.time_limit_s
    effective_seed = secrets.randbits(63) if seed is None else int(seed)
    rng = np.random.default_rng(effective_seed)
    variables = collect_discrete_variables(model)
    if not variables:
        raise ValueError("model has no unfixed discrete variables")
    mutable = [i for i, spec in enumerate(variables) if spec.lower < spec.upper]
    names = tuple(spec.name for spec in variables)
    minimized = _objective_is_minimized(model)
    continuous = [
        var for var in model.component_data_objects(Var, active=True, descend_into=True)
        if not (var.is_binary() or var.is_integer())
    ]

    def snapshot() -> tuple[float | None, ...]:
        return tuple(None if var.value is None else float(var.value) for var in continuous)

    def restore(values: Sequence[float | None]) -> None:
        for var, raw in zip(continuous, values):
            var.set_value(raw, skip_validation=True)

    class BudgetExpired(Exception):
        pass

    def remaining() -> float:
        if deadline is None:
            return settings.state_time_limit_s
        seconds = deadline - time.monotonic()
        if seconds <= 0:
            raise BudgetExpired
        return min(settings.state_time_limit_s, seconds)

    def better(left: float | None, right: float | None) -> bool:
        return left is not None and (
            right is None or (left < right if minimized else left > right)
        )

    cache: dict[tuple[int, ...], tuple[MINLPEvaluation, tuple[float | None, ...]]] = {}
    statuses: Counter = Counter()
    evaluations = feasible_evaluations = improvements = 0
    cache_hits = 0
    candidate_states: set[tuple[int, ...]] = set()
    best: tuple[int, ...] | None = None
    best_eval = MINLPEvaluation(None, False, "no_feasible_solution")

    def evaluate(state: Sequence[int | float]) -> MINLPEvaluation:
        nonlocal best, best_eval, evaluations, feasible_evaluations, improvements, cache_hits
        limit = remaining()
        key = project_discrete_state(state, variables)
        if key in cache:
            cache_hits += 1
            result, values = cache[key]
            restore(values)
            return result
        previous = snapshot()
        try:
            raw = (
                evaluator(key) if evaluator is not None
                else solve_fixed_discrete_state(
                    model, variables, key, solver_name=settings.solver,
                    time_limit_s=limit, feasibility_tolerance=settings.feasibility_tolerance,
                )
            )
            result = _coerce_evaluation(raw)
        except Exception:
            restore(previous)
            raise
        evaluations += 1
        statuses[result.status] += 1
        if result.feasible:
            witness = snapshot()
            if any(raw is not None and not math.isfinite(raw) for raw in witness):
                result = MINLPEvaluation(None, False, "numerical_failure")
                statuses["feasible"] -= 1
                statuses["numerical_failure"] += 1
            else:
                feasible_evaluations += 1
                cache[key] = (result, witness)
                if better(result.objective, best_eval.objective):
                    improvements += int(best is not None)
                    best, best_eval = key, result
        if not result.feasible:
            restore(previous)
        return result

    current = project_discrete_state(
        initial_state if initial_state is not None else model_initial_state(model, variables),
        variables,
    )
    current_eval = MINLPEvaluation(None, False, "no_feasible_solution")
    initial_objective = None
    pairs = list(dict.fromkeys(
        (float(fraction), repair)
        for fraction in settings.destroy_fractions for repair in settings.repair_operators
    ))
    weights = {pair: 1.0 for pair in pairs}
    completed = 0
    stop_reason = "iterations_completed"

    def select_pair() -> tuple[float, str]:
        if rng.random() < settings.aos_epsilon:
            return pairs[int(rng.integers(len(pairs)))]
        raw = np.array([weights[pair] for pair in pairs])
        if not raw.sum() > 0:
            return pairs[int(rng.integers(len(pairs)))]
        return pairs[int(rng.choice(len(pairs), p=raw / raw.sum()))]

    def repair(damaged: tuple[int, ...], destroyed: Sequence[int], name: str) -> tuple[int, ...]:
        candidate = list(damaged)
        if name == "random":
            for index in destroyed:
                alternatives = _alternative_values(candidate[index], variables[index])
                if alternatives and rng.random() < 0.5:
                    candidate[index] = alternatives[int(rng.integers(len(alternatives)))]
            return tuple(candidate)
        local_eval = evaluate(candidate)
        for index in destroyed:
            chosen = tuple(candidate)
            for raw in _alternative_values(candidate[index], variables[index]):
                trial = list(candidate)
                trial[index] = raw
                trial_eval = evaluate(trial)
                if trial_eval.feasible and (
                    not local_eval.feasible or better(trial_eval.objective, local_eval.objective)
                ):
                    chosen, local_eval = tuple(trial), trial_eval
            candidate = list(chosen)
        return tuple(candidate)

    try:
        current_eval = evaluate(current)
        if not current_eval.feasible:
            for _ in range(settings.initial_trials):
                trial = tuple(int(rng.integers(spec.lower, spec.upper + 1)) for spec in variables)
                trial_eval = evaluate(trial)
                if trial_eval.feasible:
                    current, current_eval = trial, trial_eval
                    break
        initial_objective = current_eval.objective
        if not mutable:
            stop_reason = "no_mutable_variables"
        for iteration in range(settings.iterations if mutable else 0):
            remaining()
            source = current
            best_before = best_eval.objective
            fraction, repair_name = select_pair()
            if current in cache:
                restore(cache[current][1])
            with assigned_discrete_state(model, variables, current, fix=None):
                scores = finite_scores(score_fn(model, names, base=1.0), len(variables), default=1.0)
            # At least one variable, including the explicit single-variable neighborhood.
            count = max(1, int(len(mutable) * fraction))
            local = _weighted_destroy_indices([scores[i] for i in mutable], count, rng)
            destroyed = [mutable[i] for i in local]
            damaged = list(current)
            for index in destroyed:
                alternatives = _alternative_values(damaged[index], variables[index])
                damaged[index] = alternatives[int(rng.integers(len(alternatives)))]
            previous_best = best_eval.objective
            candidate = repair(tuple(damaged), destroyed, repair_name)
            candidate_eval = evaluate(candidate)
            previous = current_eval.objective
            accepted = False
            reward = 0.0
            if candidate_eval.feasible:
                delta = (
                    0.0 if previous is None else
                    (candidate_eval.objective - previous) * (1 if minimized else -1)
                )
                temperature = max(1e-12, settings.sa_t0 * settings.sa_alpha ** iteration)
                accepted = previous is None or delta <= 0 or rng.random() < math.exp(-delta / temperature)
                if better(candidate_eval.objective, previous_best):
                    reward = 8.0
                elif better(candidate_eval.objective, previous):
                    reward = 3.0
                elif accepted:
                    reward = 1.0
                if accepted:
                    current, current_eval = candidate, candidate_eval
            pair = (fraction, repair_name)
            weights[pair] = (1 - settings.aos_mu) * weights[pair] + settings.aos_mu * reward
            completed = iteration + 1
            if iteration_callback is not None:
                iteration_callback({
                    "iteration": completed, "source_state": list(source),
                    "candidate_state": list(candidate), "current_state": list(current),
                    "candidate_objective": candidate_eval.objective,
                    "best_before": best_before, "best_objective": best_eval.objective,
                    "accepted": accepted, "repeated": candidate in candidate_states,
                    "destroy_fraction": fraction, "repair": repair_name,
                    "destroyed_indices": list(destroyed), "scores": list(scores),
                    "reward": reward, "evaluations": evaluations,
                    "feasible_evaluations": feasible_evaluations, "cache_hits": cache_hits,
                })
            candidate_states.add(candidate)
    except BudgetExpired:
        stop_reason = "time_limit"

    solution = {}
    if best is not None:
        restore(cache[best][1])
        with assigned_discrete_state(model, variables, best, fix=None):
            for var in model.component_data_objects(Var, active=True, descend_into=True):
                if var.value is not None and math.isfinite(float(var.value)):
                    solution[var.name] = float(var.value)
        for spec, raw in zip(variables, best):
            model.find_component(spec.name).set_value(raw)
    return MINLPLNSResult(
        initial_objective=initial_objective, best_objective=best_eval.objective,
        best_state=best if best is not None else current, iterations=completed,
        evaluations=evaluations, feasible_evaluations=feasible_evaluations,
        improvements=improvements, seed=effective_seed,
        operator_weights={f"{f:g}:{repair}": float(w) for (f, repair), w in weights.items()},
        elapsed_s=time.monotonic() - started, stop_reason=stop_reason,
        best_solution=solution, evaluation_status_counts=dict(statuses),
        cache_hits=cache_hits, cache_misses=evaluations,
    )


__all__ = (
    "DiscreteVariable",
    "MINLPEvaluation",
    "MINLPLNSConfig",
    "MINLPLNSResult",
    "assigned_discrete_state",
    "collect_discrete_variables",
    "default_compute_neighbor_score",
    "model_initial_state",
    "project_discrete_state",
    "run_minlp_lns",
    "solve_fixed_discrete_state",
)
