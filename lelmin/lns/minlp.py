"""Generic fixed-discrete-variable LNS for Pyomo MINLP models."""

from __future__ import annotations

import math
import secrets
from contextlib import contextmanager
from dataclasses import asdict, dataclass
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
    destroy_fractions: tuple[float, ...] = (0.05, 0.10, 0.20)
    repair_operators: tuple[str, ...] = ("random", "greedy")
    initial_trials: int = 20
    solver: str = "ipopt"
    state_time_limit_s: float = 300.0
    feasibility_tolerance: float = 1e-4
    aos_mu: float = 0.2
    aos_epsilon: float = 0.05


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

    def as_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["best_state"] = list(self.best_state)
        return payload


def collect_discrete_variables(model: Any) -> tuple[DiscreteVariable, ...]:
    """Collect binary and bounded integer variables in stable model order."""

    variables: list[DiscreteVariable] = []
    for variable in model.component_data_objects(Var, active=True, descend_into=True):
        if not (variable.is_binary() or variable.is_integer()):
            continue
        if variable.is_binary():
            lower, upper = 0, 1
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
    try:
        for variable, discrete_value in zip(model_variables, projected):
            variable.set_value(discrete_value)
            if fix is True:
                variable.fix(discrete_value)
            elif fix is False:
                variable.unfix()
        yield
    finally:
        for variable, (was_fixed, old_value) in zip(model_variables, previous):
            if old_value is not None:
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
        if constraint.has_lb():
            max_constraint = max(
                max_constraint,
                float(value(constraint.lower)) - body,
            )
        if constraint.has_ub():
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
        if variable.lb is not None:
            max_bound = max(max_bound, float(value(variable.lb)) - current)
        if variable.ub is not None:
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
        TerminationCondition.feasible,
    }:
        return "feasible"
    return "numerical_failure"


def solve_fixed_discrete_state(
    model: Any,
    variables: Sequence[DiscreteVariable],
    state: Sequence[int | float],
    *,
    solver_name: str = "ipopt",
    time_limit_s: float = 300.0,
    feasibility_tolerance: float = 1e-4,
    solver_options: Mapping[str, Any] | None = None,
) -> MINLPEvaluation:
    """Fix all discrete variables, solve the remaining NLP, and verify it."""

    solver = SolverFactory(solver_name)
    if solver is None or not solver.available(exception_flag=False):
        return MINLPEvaluation(None, False, "solver_unavailable")

    options = dict(solver_options or {})
    if solver_name.lower() == "ipopt":
        options.setdefault("max_cpu_time", max(1.0, float(time_limit_s)))
        options.setdefault("tol", float(feasibility_tolerance))
        options.setdefault(
            "acceptable_constr_viol_tol",
            float(feasibility_tolerance),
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
            feasible = (
                max_constraint <= float(feasibility_tolerance)
                and max_bound <= float(feasibility_tolerance)
            )
            objectives = list(
                model.component_data_objects(
                    Objective, active=True, descend_into=True
                )
            )
            objective = (
                float(value(objectives[0]))
                if feasible and objectives
                else None
            )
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
    evaluator: Callable[
        [Sequence[int]], MINLPEvaluation | float | None
    ]
    | None = None,
) -> MINLPLNSResult:
    """Run score-guided LNS with random/greedy repair and pair-level AOS."""

    settings = config or MINLPLNSConfig()
    effective_seed = secrets.randbits(63) if seed is None else int(seed)
    rng = np.random.default_rng(effective_seed)
    variables = collect_discrete_variables(model)
    if not variables:
        raise ValueError("model has no discrete variables")
    names = tuple(spec.name for spec in variables)
    minimize_problem = _objective_is_minimized(model)

    def default_evaluator(state: Sequence[int]) -> MINLPEvaluation:
        return solve_fixed_discrete_state(
            model,
            variables,
            state,
            solver_name=settings.solver,
            time_limit_s=settings.state_time_limit_s,
            feasibility_tolerance=settings.feasibility_tolerance,
        )

    evaluate_raw = evaluator or default_evaluator
    cache: dict[tuple[int, ...], MINLPEvaluation] = {}

    def evaluate(state: Sequence[int | float]) -> MINLPEvaluation:
        key = project_discrete_state(state, variables)
        if key not in cache:
            cache[key] = _coerce_evaluation(evaluate_raw(key))
        return cache[key]

    def better(left: float | None, right: float | None) -> bool:
        if left is None:
            return False
        if right is None:
            return True
        return left < right if minimize_problem else left > right

    current = project_discrete_state(
        initial_state if initial_state is not None else model_initial_state(model, variables),
        variables,
    )
    current_eval = evaluate(current)
    if not current_eval.feasible:
        for _ in range(max(0, int(settings.initial_trials))):
            trial = tuple(
                int(rng.integers(spec.lower, spec.upper + 1))
                for spec in variables
            )
            trial_eval = evaluate(trial)
            if trial_eval.feasible:
                current, current_eval = trial, trial_eval
                break

    initial_objective = current_eval.objective
    best = current
    best_eval = current_eval
    pairs = [
        (float(fraction), repair)
        for fraction in settings.destroy_fractions
        for repair in settings.repair_operators
    ]
    if not pairs:
        raise ValueError("at least one destroy/repair pair is required")
    weights = {pair: 1.0 for pair in pairs}
    improvements = 0

    def select_pair() -> tuple[float, str]:
        if rng.random() < float(settings.aos_epsilon):
            return pairs[int(rng.integers(0, len(pairs)))]
        raw = np.asarray([weights[pair] for pair in pairs], dtype=float)
        raw = np.clip(raw, 1e-9, None)
        return pairs[int(rng.choice(len(pairs), p=raw / raw.sum()))]

    def random_repair(
        damaged: tuple[int, ...],
        destroyed: Sequence[int],
    ) -> tuple[int, ...]:
        candidate = list(damaged)
        for index in destroyed:
            alternatives = _alternative_values(candidate[index], variables[index])
            if alternatives and rng.random() < 0.5:
                candidate[index] = alternatives[
                    int(rng.integers(0, len(alternatives)))
                ]
        return tuple(candidate)

    def greedy_repair(
        damaged: tuple[int, ...],
        destroyed: Sequence[int],
    ) -> tuple[int, ...]:
        candidate = list(damaged)
        candidate_eval = evaluate(candidate)
        for index in destroyed:
            local_state = tuple(candidate)
            local_eval = candidate_eval
            values = (candidate[index],) + _alternative_values(
                candidate[index],
                variables[index],
            )
            for discrete_value in values:
                trial = list(candidate)
                trial[index] = discrete_value
                trial_eval = evaluate(trial)
                if trial_eval.feasible and (
                    not local_eval.feasible
                    or better(trial_eval.objective, local_eval.objective)
                ):
                    local_state = tuple(trial)
                    local_eval = trial_eval
            candidate = list(local_state)
            candidate_eval = local_eval
        return tuple(candidate)

    completed_iterations = 0
    for iteration in range(max(0, int(settings.iterations))):
        completed_iterations = iteration + 1
        fraction, repair_name = select_pair()
        with assigned_discrete_state(model, variables, current, fix=None):
            raw_scores = score_fn(model, names, base=1.0)
        scores = finite_scores(raw_scores, len(variables), default=1.0)
        destroy_count = max(1, int(math.ceil(fraction * len(variables))))
        destroyed = _weighted_destroy_indices(scores, destroy_count, rng)

        damaged = list(current)
        for index in destroyed:
            alternatives = _alternative_values(damaged[index], variables[index])
            if alternatives:
                damaged[index] = alternatives[
                    int(rng.integers(0, len(alternatives)))
                ]
        damaged_state = tuple(damaged)

        if repair_name == "random":
            candidate = random_repair(damaged_state, destroyed)
        elif repair_name == "greedy":
            candidate = greedy_repair(damaged_state, destroyed)
        else:
            raise ValueError(f"unknown repair operator: {repair_name}")

        candidate_eval = evaluate(candidate)
        previous_objective = current_eval.objective
        accepted = candidate_eval.feasible and (
            not current_eval.feasible
            or better(candidate_eval.objective, current_eval.objective)
        )
        if accepted:
            current, current_eval = candidate, candidate_eval
        if candidate_eval.feasible and (
            not best_eval.feasible
            or better(candidate_eval.objective, best_eval.objective)
        ):
            best, best_eval = candidate, candidate_eval
            improvements += 1

        reward = 0.0
        if accepted:
            if previous_objective is None:
                reward = 1.0
            elif candidate_eval.objective is not None:
                scale = max(1.0, abs(previous_objective))
                reward = 1.0 + abs(previous_objective - candidate_eval.objective) / scale
        pair = (fraction, repair_name)
        weights[pair] = (
            (1.0 - float(settings.aos_mu)) * weights[pair]
            + float(settings.aos_mu) * max(0.05, reward)
        )

    feasible_evaluations = sum(result.feasible for result in cache.values())
    return MINLPLNSResult(
        initial_objective=initial_objective,
        best_objective=best_eval.objective,
        best_state=best,
        iterations=completed_iterations,
        evaluations=len(cache),
        feasible_evaluations=int(feasible_evaluations),
        improvements=improvements,
        seed=effective_seed,
        operator_weights={
            f"{fraction:g}:{repair}": float(weight)
            for (fraction, repair), weight in weights.items()
        },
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
