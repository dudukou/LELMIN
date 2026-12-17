"""From-scratch Analyzer--Coder evolution for bounded Pyomo MINLP models.

Reuses the HEN population selector, reflection policy, two-stage LLM protocol
and generic LNS. Only the profile, scorer contract and measured evaluator differ.
"""
from __future__ import annotations

import ast
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field, replace
import hashlib
import json
import math
import multiprocessing
import os
from pathlib import Path
import random
import secrets
import statistics
import sys
import time
from typing import Any, Callable, Mapping, Sequence

from pyomo.environ import Constraint, Objective, Var, minimize, value

from .benchmarks import load_benchmark_manifest, load_pyomo_model
from .evolution import Individual, evolve_individual_two_stage
from .evolution_runner import (PopulationRecord, extract_code_block, load_population,
                               manage_population, normalize_code, parent_selection)
from .fitness import relative_improvement
from .lns.minlp import (DEFAULT_NLP_TIME_LIMIT_S, MINLPEvaluation, MINLPLNSConfig,
                        collect_discrete_variables, model_initial_state,
                        run_minlp_lns, solve_fixed_discrete_state)
from .minlp_prompts import (MINLP_SIGNATURE, build_initial_minlp_prompt,
                           build_minlp_analyzer_prompt, build_minlp_coder_prompt)
from .tools.paths import asset_root
from .profiles import build_minlp_profile


@dataclass
class MINLPEvolutionConfig:
    problem: str = "waterno2"
    cases: tuple[str, ...] = ()
    model_paths: tuple[str, ...] = ()
    seeds: tuple[int, ...] = ()
    pop_size: int = 4
    generations: int = 5
    offspring_per_generation: int = 4
    output_dir: str = "results/minlp_evolution"
    random_seed: int | None = None
    llm_retries: int = 2
    parallel_evaluations: int = 1
    shared_cache_dir: str | None = None
    search: MINLPLNSConfig = field(default_factory=lambda: MINLPLNSConfig(time_limit_s=None))


def _write(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def _hash(payload) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _models(config: MINLPEvolutionConfig) -> dict[str, Path]:
    if config.model_paths:
        paths = [Path(p).expanduser().resolve() for p in config.model_paths]
        if len({p.stem for p in paths}) != len(paths):
            raise ValueError("custom model filenames must have unique stems")
        if config.cases:
            raise ValueError("use either model_paths or bundled training cases")
        if any(not p.is_file() for p in paths):
            raise ValueError("custom model path does not exist")
        return {p.stem: p for p in paths}
    manifest = load_benchmark_manifest(asset_root(), config.problem)
    cases = config.cases or manifest.instances("train")
    if len(set(cases)) != len(cases) or not set(cases) <= set(manifest.instances("train")):
        raise ValueError("evolution accepts unique training instances only; test/reference are held out")
    return {case: manifest.model_path(case) for case in cases}


def _profile(models: Mapping[str, Path]) -> dict:
    rows = {name: build_minlp_profile(load_pyomo_model(path)) for name, path in models.items()}
    keys = ("d", "Dmax", "s", "Smax", "ccc", "cca", "ccm")
    statistics_ = {key: (max(row[key] for row in rows.values()) if key in ("Dmax", "Smax")
                         else statistics.mean(row[key] for row in rows.values())) for key in keys}
    return {"scope": "symbolic Pyomo constraint incidence, manuscript Eq.(4)-(8)",
            "statistics": statistics_, "training_cases": rows,
            "semantics": {"d": "mean incident constraint count", "Dmax": "largest incident count",
                          "s": "mean size of continuous-variable union in incident constraints",
                          "Smax": "largest continuous influence set", "ccc": "connected component count",
                          "cca": "mean component size", "ccm": "largest component size"}}


def _snapshot(model):
    return [(v.name, v.value, v.fixed, v.lb, v.ub, str(v.domain))
            for v in model.component_data_objects(Var, active=True)]


def _score(fn, model, names, base=1.0):
    before = _snapshot(model)
    scores = [float(x) for x in fn(model, names, base=base)]
    if before != _snapshot(model):
        raise ValueError("scorer changed model values, bounds, domains or fixedness")
    if len(scores) != len(names) or any(not math.isfinite(x) or x < 0 for x in scores):
        raise ValueError("scorer must return one finite nonnegative number per discrete variable")
    return scores


def validate_minlp_scoring_code(response: str) -> str:
    code = normalize_code(extract_code_block(response))
    tree = ast.parse(code)
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
    if len(functions) != 1 or any(not isinstance(n, (ast.FunctionDef, ast.Expr)) for n in tree.body):
        raise ValueError("define exactly one public function with imports/helpers inside it")
    fn = functions[0]
    if (fn.name != "compute_neighbor_score" or [x.arg for x in fn.args.args] !=
            ["model", "discrete_names", "base"] or fn.args.posonlyargs or
            fn.args.kwonlyargs or fn.args.vararg or fn.args.kwarg or len(fn.args.defaults) != 1 or
            fn.decorator_list):
        raise ValueError(f"required signature: {MINLP_SIGNATURE}")
    if any(isinstance(n, ast.Expr) and not isinstance(n.value, ast.Constant) for n in tree.body):
        raise ValueError("module-level execution is not allowed")
    allowed = {"math": None, "random": None,
               "pyomo.environ": {"Constraint", "Objective", "Var", "value"},
               "pyomo.core.expr.visitor": {"identify_variables"}}
    forbidden = {"open", "eval", "exec", "compile", "__import__", "SolverFactory",
                 "set_value", "fix", "unfix", "setlb", "setub", "solve", "write",
                 "add_component", "del_component", "activate", "deactivate"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import) and any(x.name not in ("math", "random") for x in node.names):
            raise ValueError("unsupported scorer import")
        if isinstance(node, ast.ImportFrom):
            if node.level or node.module not in allowed or any(
                x.name == "*" or (allowed[node.module] is not None and x.name not in allowed[node.module])
                for x in node.names
            ):
                raise ValueError("unsupported scorer import")
        # Pyomo expression visitors legitimately inspect the expression's type.
        # These read-only names are metadata, not model mutation or execution.
        type_metadata = {"__name__", "__class__"}
        if ((isinstance(node, ast.Name) and node.id in forbidden) or
                (isinstance(node, ast.Attribute) and (node.attr in forbidden or
                 (node.attr.startswith("__") and node.attr not in type_metadata)))):
            raise ValueError("scorer may read model structure but cannot invoke solvers, files or mutations")
    from pyomo.environ import ConcreteModel, Binary, Integers
    model = ConcreteModel()
    model.a = Var(domain=Binary, initialize=1)
    model.b = Var(domain=Integers, bounds=(-2, 3), initialize=0)
    model.x = Var(bounds=(0, 10), initialize=2)
    model.c = Constraint(expr=model.x >= model.a + model.b)
    model.obj = Objective(expr=model.x)
    namespace: dict = {}
    state = random.getstate()
    try:
        exec(compile(tree, "<minlp-score>", "exec"), namespace)
        _score(namespace["compute_neighbor_score"], model, ("a", "b"))
    finally:
        random.setstate(state)
    return code


def _verify(model) -> dict:
    objectives = list(model.component_data_objects(Objective, active=True))
    if len(objectives) != 1 or objectives[0].sense != minimize:
        raise ValueError("generic evolution currently requires exactly one minimization objective")
    solution = {}
    bound = integer = residual = 0.0
    for var in model.component_data_objects(Var, active=True):
        x = float(value(var))
        if not math.isfinite(x):
            raise ValueError("nonfinite solution")
        solution[var.name] = x
        if var.lb is not None:
            bound = max(bound, float(value(var.lb)) - x)
        if var.ub is not None:
            bound = max(bound, x - float(value(var.ub)))
        if var.is_integer():
            integer = max(integer, abs(x - round(x)))
    for constraint in model.component_data_objects(Constraint, active=True):
        x = float(value(constraint.body))
        if not math.isfinite(x):
            raise ValueError("nonfinite constraint body")
        if constraint.has_lb():
            residual = max(residual, float(value(constraint.lower)) - x)
        if constraint.has_ub():
            residual = max(residual, x - float(value(constraint.upper)))
    objective = float(value(objectives[0]))
    return {"passed": math.isfinite(objective) and bound <= 1e-6 and residual <= 1e-6 and integer <= 1e-9,
            "objective": objective, "max_bound_violation": bound,
            "max_constraint_violation": residual, "max_integer_violation": integer,
            "solution": solution}


def _restore(model, solution):
    for name, x in solution.items():
        model.find_component(name).set_value(x, skip_validation=True)


def _initial_discrete_state(model, variables, proposal, rng):
    """Satisfy pure-discrete linear constraints before asking IPOPT for a start.

    This fixed feasibility constructor uses no original objective and no saved
    solution. A seeded auxiliary linear cost only diversifies feasible vectors.
    Mixed/nonlinear constraints are still checked by the fixed-state NLP.
    """
    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint
    from .scipy_highs import milp
    from scipy.sparse import coo_matrix
    from pyomo.core.expr.visitor import identify_variables
    from pyomo.repn.standard_repn import generate_standard_repn

    index = {v.name:i for i,v in enumerate(variables)}
    data, rows, columns, lower, upper = [], [], [], [], []
    for constraint in model.component_data_objects(Constraint, active=True):
        members = list(identify_variables(constraint.body, include_fixed=True))
        if any(not v.is_integer() and not v.fixed for v in members):
            continue
        repn = generate_standard_repn(constraint.body, compute_values=True)
        if not repn.is_linear() or any(v.name not in index for v in repn.linear_vars):
            continue
        offset = float(repn.constant or 0.)
        row = len(lower)
        lower.append(float(value(constraint.lower))-offset if constraint.has_lb() else -np.inf)
        upper.append(float(value(constraint.upper))-offset if constraint.has_ub() else np.inf)
        for var, coefficient in zip(repn.linear_vars, repn.linear_coefs):
            rows.append(row)
            columns.append(index[var.name])
            data.append(float(coefficient))
    if not lower:
        return tuple(proposal), "no_pure_discrete_linear_constraints"
    matrix = coo_matrix((data, (rows, columns)), shape=(len(lower), len(variables))).tocsc()
    import warnings
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Unrecognized options detected.*", category=RuntimeWarning)
        result = milp(np.array([rng.uniform(-1.,1.) for _ in variables]),
            integrality=np.ones(len(variables)),
            bounds=Bounds([v.lower for v in variables], [v.upper for v in variables]),
            constraints=LinearConstraint(matrix, lower, upper),
            options={"time_limit": 10., "presolve": True, "threads": 1})
    if result.x is None:
        return None, f"discrete_feasibility_status_{result.status}"
    return tuple(int(round(x)) for x in result.x), "seeded_discrete_linear_feasibility"


def _prepare_initials(config, models, out) -> list[dict]:
    bank = []
    for case, path in models.items():
        previous = set()
        for seed in config.seeds:
            rng = random.Random(seed)
            model = load_pyomo_model(path)
            variables = collect_discrete_variables(model)
            if not any(v.lower < v.upper for v in variables):
                raise ValueError(f"{case}: no mutable bounded integer variables")
            proposals = [tuple(rng.randint(v.lower, v.upper) for v in variables),
                         tuple(v.upper for v in variables), model_initial_state(model, variables)]
            tried = set()
            fallback = None
            attempts = []
            for attempt in range(max(3, config.search.initial_trials)):
                state = proposals[attempt] if attempt < len(proposals) else tuple(
                    (v.upper if rng.random() < .8 else v.lower) if v.binary
                    else rng.randint(v.lower, v.upper) for v in variables)
                state, constructor = _initial_discrete_state(model, variables, state, rng)
                if state is None:
                    attempts.append({"constructor": constructor, "objective": None})
                    _write(out / "initialization" / f"{case}_{seed}.json", attempts)
                    continue
                if state in tried:
                    continue
                tried.add(state)
                fresh = load_pyomo_model(path)
                result = run_minlp_lns(fresh, initial_state=state, seed=seed,
                    config=replace(config.search, iterations=0, initial_trials=0, time_limit_s=None))
                attempts.append({"state": list(state), "constructor": constructor, "statuses": result.evaluation_status_counts,
                                 "objective": result.best_objective})
                _write(out / "initialization" / f"{case}_{seed}.json", attempts)
                if result.best_objective is None:
                    continue
                checked = _verify(fresh)
                if not checked["passed"]:
                    continue
                point = {"case": case, "seed": seed, "state": list(result.best_state),
                         "objective": checked["objective"], "solution": checked.pop("solution"),
                         "verification": checked, "uses_bks": False,
                         "constructor": constructor,
                         "distinct_from_other_starts": tuple(result.best_state) not in previous}
                fallback = point
                if point["distinct_from_other_starts"]:
                    break
            if fallback is None:
                raise RuntimeError(f"{case}/{seed}: no verified feasible initial point; no instance is silently dropped")
            previous.add(tuple(fallback["state"]))
            bank.append(fallback)
            _write(out / "initial_points.json", bank)
    _write(out / "initial_points.json", bank)
    return bank


def _protocol(config, models, bank) -> dict:
    import importlib.metadata
    import os
    import shutil
    sources = {str(p.relative_to(Path(__file__).parent)): hashlib.sha256(p.read_bytes()).hexdigest()
               for p in Path(__file__).parent.rglob("*.py")}
    executable = shutil.which(config.search.solver)
    solver = None if executable is None else {"path": executable,
        "size": Path(executable).stat().st_size, "mtime_ns": Path(executable).stat().st_mtime_ns}
    return {"problem": config.problem, "shared_state_cache": bool(os.environ.get("LELMIN_STATE_CACHE_DIR")),
            "seeds": list(config.seeds), "search": asdict(config.search),
            "models": {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in models.items()},
            "initial_points_sha256": _hash(bank), "source_sha256": _hash(sources),
            "dependencies": {name: importlib.metadata.version(name) for name in ("numpy", "scipy", "pyomo")},
            "python": sys.version, "solver": solver}


def _evaluate(spec, config, models, bank, protocol, profile):
    """A worker evaluates one code on every frozen case/start, or fails as a whole."""
    import numpy as np
    previous_random = random.getstate()
    previous_numpy = np.random.get_state()
    try:
        code = validate_minlp_scoring_code(spec["code"])
        rows = []
        for point in bank:
            seed, case = point["seed"], point["case"]
            random.seed(seed)
            np.random.seed(seed % (2**32))
            model = load_pyomo_model(models[case])
            _restore(model, point["solution"])
            proof = _verify(model)
            if not proof["passed"] or not math.isclose(proof["objective"], point["objective"], abs_tol=1e-6, rel_tol=1e-9):
                raise ValueError("shared initial point no longer verifies")
            variables = collect_discrete_variables(model)
            namespace = {}
            exec(code, namespace)
            events = []
            decisions = []
            calls = feasible = 0
            actual_feasible = 0
            cache_statistics = {}
            run_started = time.monotonic()

            def evaluator(state):
                nonlocal calls, feasible, actual_feasible
                if tuple(state) == tuple(point["state"]):
                    _restore(model, point["solution"])
                    return MINLPEvaluation(point["objective"], True, "feasible", 0., 0.)
                calls += 1
                limit = config.search.state_time_limit_s
                if config.search.time_limit_s is not None:
                    remaining = config.search.time_limit_s - (time.monotonic()-run_started)
                    if remaining <= 0:
                        raise TimeoutError("whole-search budget exhausted")
                    limit = min(limit, remaining)
                old_hits = cache_statistics.get("shared_cache_hits", 0)
                result = solve_fixed_discrete_state(model, variables, state,
                    solver_name=config.search.solver, time_limit_s=limit,
                    feasibility_tolerance=config.search.feasibility_tolerance,
                    cache_statistics=cache_statistics)
                feasible += result.feasible
                if cache_statistics.get("shared_cache_hits", 0) == old_hits:
                    actual_feasible += result.feasible
                return result

            def scoring(model, names, base=1.0):
                return _score(namespace["compute_neighbor_score"], model, names, base)

            directory = Path(config.output_dir) / "iterations" / spec["record_id"]
            directory.mkdir(parents=True, exist_ok=True)
            with (directory / f"{case}_{seed}.jsonl").open("w", encoding="utf-8") as trace:
                def event(row):
                    trace.write(json.dumps(row, allow_nan=False) + "\n")
                    events.append({k: row[k] for k in ("iteration", "best_objective", "accepted", "repeated")})
                    if row["iteration"] in {1, max(1, config.search.iterations//3),
                                             max(1, 2*config.search.iterations//3), config.search.iterations}:
                        decisions.append({"iteration": row["iteration"],
                            "top_indices": sorted(range(len(row["scores"])), key=lambda i:-row["scores"][i])[:5],
                            "destroyed_indices": row["destroyed_indices"], "repair": row["repair"],
                            "accepted": row["accepted"], "best_objective": row["best_objective"]})
                result = run_minlp_lns(model, initial_state=point["state"], evaluator=evaluator,
                    score_fn=scoring, seed=seed, config=replace(config.search, initial_trials=0),
                    iteration_callback=event)
            if result.iterations != config.search.iterations or result.stop_reason != "iterations_completed":
                raise ValueError(f"incomplete candidate evaluation: {result.stop_reason}/{result.iterations}")
            checked = _verify(model)
            if not checked["passed"] or not math.isclose(checked["objective"], result.best_objective, abs_tol=1e-5, rel_tol=1e-9):
                raise ValueError("final point failed independent bound/constraint/integrality verification")
            best = [point["objective"]] + [row["best_objective"] for row in events]
            segment = max(1, min(100, config.search.iterations // 10))
            drops = [max(0., best[i] - best[min(i+segment, len(best)-1)])
                     for i in range(0, len(best)-1, segment)]
            gains = [max(0., a-b) for a, b in zip(best, best[1:]) if a > b]
            metrics = {"descent_speed": statistics.mean(drops) if drops else 0.,
                       "cache_hit_rate": (result.cache_hits+1)/max(1, result.cache_hits+1+calls),
                       "feasible_rate": feasible/max(1, calls),
                       "average_improvement": statistics.mean(gains) if gains else 0.,
                       "accept_rate": sum(row["accepted"] for row in events)/max(1, len(events)),
                       "repeated_exploration_rate": sum(row["repeated"] for row in events)/max(1, len(events))}
            rows.append({"case": case, "seed": seed, **result.as_dict(),
                         "fitness": relative_improvement(point["objective"], result.best_objective),
                         "state_evaluation_requests": calls,
                         "nlp_calls": cache_statistics.get("actual_nlp_calls", 0 if cache_statistics else calls),
                         "feasible_nlp_calls": actual_feasible,
                         "shared_state_cache": cache_statistics,
                         "cached_initial_retrievals": 1, "iterative_information": metrics,
                         "decision_samples": decisions,
                         "verification": {k:v for k,v in checked.items() if k != "solution"}})
        metrics = {key: statistics.mean(row["iterative_information"][key] for row in rows)
                   for key in rows[0]["iterative_information"]}
        return PopulationRecord(spec["record_id"], code, statistics.mean(row["fitness"] for row in rows),
            spec["generation"], parent_id=spec.get("parent_id"), mode=spec.get("mode"),
            profile=profile, iterative_information=metrics,
            evaluation={"runs": rows, "protocol_sha256": _hash(protocol),
                        "code_sha256": hashlib.sha256(code.encode()).hexdigest(),
                        "fitness_eligible": True})
    finally:
        random.setstate(previous_random)
        np.random.set_state(previous_numpy)


def _batch(specs, config, models, bank, protocol, profile, out):
    records, errors = [], {}
    for spec in specs:
        path = out / "candidates" / f'{spec["record_id"]}.py'
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(spec["code"] + "\n", encoding="utf-8")
    def save(spec, result=None, error=None):
        if error is not None:
            errors[spec["record_id"]] = str(error)
            _write(out / "evaluations" / f'{spec["record_id"]}.json',
                   {"status": "failed", "fitness_eligible": False, "error": str(error), **spec})
        else:
            records.append(result)
            _write(out / "evaluations" / f'{spec["record_id"]}.json', asdict(result))
    if config.parallel_evaluations == 1:
        for spec in specs:
            try:
                save(spec, _evaluate(spec, config, models, bank, protocol, profile))
            except Exception as exc:
                save(spec, error=exc)
    elif specs:
        with ProcessPoolExecutor(max_workers=config.parallel_evaluations,
                                 mp_context=multiprocessing.get_context("spawn")) as pool:
            futures = [(spec, pool.submit(_evaluate, spec, config, models, bank, protocol, profile)) for spec in specs]
            for spec, future in futures:
                try:
                    save(spec, future.result())
                except Exception as exc:
                    save(spec, error=exc)
    return records, errors


def _feedback(record):
    return {"id": record.id, "fitness": record.fitness,
            "relative_to_parent": record.evaluation.get("relative_to_parent"),
            "recent_offspring": record.evaluation.get("recent_offspring", [])[-4:],
            "runs": [{k:row[k] for k in ("case", "seed", "initial_objective", "best_objective",
                       "fitness", "iterations", "elapsed_s", "nlp_calls", "iterative_information", "decision_samples")}
                     for row in record.evaluation["runs"]]}


def _audited(complete, directory):
    index = 0
    def call(prompt):
        nonlocal index
        path = directory / f"call_{index}.json"
        index += 1
        row = {"prompt": prompt, "started_at": time.time()}
        _write(path, row)
        try:
            row["response"] = complete(prompt)
            return row["response"]
        except Exception as exc:
            row["error"] = str(exc)
            raise
        finally:
            row["finished_at"] = time.time()
            _write(path, row)
    return call


def run_minlp_evolution(*, config: MINLPEvolutionConfig,
                        llm_complete: Callable[[str], str],
                        resume_population: Sequence[PopulationRecord] | None = None,
                        resume_initial_points: list[dict] | None = None,
                        resume_generation: int | None = None) -> list[PopulationRecord]:
    """Run all generations automatically, using only the selected training models."""
    if config.shared_cache_dir is not None:
        os.environ["LELMIN_STATE_CACHE_DIR"] = str(Path(config.shared_cache_dir).expanduser().resolve())
    if min(config.pop_size, config.offspring_per_generation, config.parallel_evaluations, config.llm_retries) < 1 or config.generations < 0 or config.search.iterations < 1:
        raise ValueError("positive population, worker, retry and iteration counts are required")
    config = replace(config, seeds=config.seeds or tuple(secrets.randbits(63) for _ in range(5)),
                     random_seed=config.random_seed if config.random_seed is not None else secrets.randbits(63))
    if len(set(config.seeds)) != len(config.seeds):
        raise ValueError("start seeds must be unique")
    models = _models(config)
    if not models:
        raise ValueError("no training models")
    out = Path(config.output_dir)
    if (out / "config.json").exists() or (out / "started.json").exists():
        raise ValueError("use a new output directory; prior records are never overwritten")
    if resume_population and not resume_initial_points:
        raise ValueError("resume requires the original initial_points.json as resume_initial_points")
    if resume_population and (resume_generation is None or resume_generation < max(r.generation for r in resume_population)):
        raise ValueError("resume_generation must identify the completed population checkpoint, not the age of its surviving codes")
    profile = _profile(models)
    if not resume_population:
        _write(out / "started.json", asdict(config))
    bank = resume_initial_points if resume_population else _prepare_initials(config, models, out)
    expected = {(case, seed) for case in models for seed in config.seeds}
    if len(bank) != len(expected) or {(row["case"], row["seed"]) for row in bank} != expected:
        raise ValueError("initial points do not match configured training cases and seeds")
    protocol = _protocol(config, models, bank)
    population = list(resume_population or [])
    for rec in population:
        if rec.evaluation.get("protocol_sha256") != _hash(protocol) or rec.evaluation.get("code_sha256") != hashlib.sha256(rec.code.encode()).hexdigest():
            raise ValueError("resume code or evaluation protocol differs; reevaluate with a new run")
        rows = rec.evaluation.get("runs", [])
        if (len(rows) != len(expected) or {(r["case"], r["seed"]) for r in rows} != expected or
                any(r["iterations"] != config.search.iterations or not r["verification"]["passed"] for r in rows) or
                not math.isclose(rec.fitness, statistics.mean(r["fitness"] for r in rows), abs_tol=1e-12)):
            raise ValueError("resume evaluations are incomplete or fitness is inconsistent")
        initial = {(r["case"],r["seed"]):r for r in bank}
        for row in rows:
            point = initial[(row["case"],row["seed"])]
            model = load_pyomo_model(models[row["case"]])
            _restore(model, row["best_solution"])
            checked = _verify(model)
            if (row["stop_reason"] != "iterations_completed" or not checked["passed"] or
                    not math.isclose(checked["objective"], row["best_objective"], abs_tol=1e-6, rel_tol=1e-9) or
                    not math.isclose(row["initial_objective"], point["objective"], abs_tol=1e-6, rel_tol=1e-9) or
                    not math.isclose(row["fitness"], relative_improvement(point["objective"], row["best_objective"]), abs_tol=1e-12)):
                raise ValueError("resume witness, initial point or fitness no longer verifies")
    out.mkdir(parents=True, exist_ok=True)
    _write(out / "config.json", asdict(config))
    _write(out / "profile.json", profile)
    _write(out / "protocol.json", protocol)
    _write(out / "initial_points.json", bank)
    random.seed(config.random_seed)
    complete = _audited(llm_complete, out / "llm_calls")
    client_config = getattr(getattr(llm_complete, "__self__", None), "config", None)
    if client_config is not None:
        _write(out / "llm_runtime.json", {key:getattr(client_config, key, None)
            for key in ("endpoint", "model", "temperature", "top_p", "top_k", "repetition_penalty")})
    base = resume_generation if population else 0
    statuses = []

    def snapshot(generation, new, errors):
        _write(out / "pops" / f"population_generation_{generation}.json", [asdict(r) for r in population])
        (out / "best").mkdir(exist_ok=True)
        (out / "best" / f"best_generation_{generation}.py").write_text(population[0].code + "\n")
        (out / "best.py").write_text(population[0].code + "\n")
        statuses.append({"generation": generation, "evaluated": len(new), "errors": errors,
                         "best_id": population[0].id, "best_fitness": population[0].fitness})
        _write(out / "generation_status.json", statuses)

    if not population:
        codes, seen = [], set()
        prompt = build_initial_minlp_prompt(problem_profile=profile)
        for index in range(config.pop_size):
            for attempt in range(config.llm_retries):
                try:
                    code = validate_minlp_scoring_code(complete(prompt))
                    key = ast.dump(ast.parse(code), include_attributes=False)
                    if key in seen:
                        raise ValueError("duplicate initial program")
                    seen.add(key)
                    codes.append({"record_id": f"g0_seed{index}", "code": code, "generation": 0})
                    break
                except Exception as exc:
                    _write(out / "trace" / f"g0_{index}_{attempt}.json", {"error": str(exc)})
            else:
                raise RuntimeError(f"initial Coder failed for individual{index}; no predefined heuristic substituted")
        population, errors = _batch(codes, config, models, bank, protocol, profile, out)
        if len(population) != config.pop_size:
            raise RuntimeError(f"initial candidate evaluation failed: {errors}")
        population = manage_population(population, config.pop_size)
        snapshot(0, population, errors)
    else:
        population = manage_population(population, config.pop_size)
        snapshot(base, [], {})
    for generation in range(base+1, base+config.generations+1):
        specs, errors = [], {}
        parents = {}
        for index in range(config.offspring_per_generation):
            parent = parent_selection(population)[0]
            identifier = f"g{generation}_child{index}"
            parents[identifier] = parent
            previous_error = None
            for attempt in range(config.llm_retries):
                try:
                    context = {"parent": _feedback(parent), "peers": [_feedback(r) for r in population if r.id != parent.id]}
                    if previous_error is not None:
                        context["previous_validation_error"] = previous_error
                    child, trace = evolve_individual_two_stage(
                        individual=Individual(parent.code, parent.fitness, parent.profile, parent.iterative_information),
                        population=[Individual(r.code, r.fitness) for r in population],
                        llm_complete=complete, signature=MINLP_SIGNATURE,
                        comparison_context=context,
                        analyzer_builder=build_minlp_analyzer_prompt, coder_builder=build_minlp_coder_prompt)
                    _write(out / "trace" / f"{identifier}_{attempt}.json", asdict(trace))
                    code = validate_minlp_scoring_code(child.code)
                    specs.append({"record_id": identifier, "code": code, "generation": generation,
                                  "parent_id": parent.id, "mode": trace.mode})
                    break
                except Exception as exc:
                    previous_error = str(exc)
                    _write(out / "trace" / f"{identifier}_{attempt}_error.json", {"error": str(exc)})
            else:
                errors[identifier] = "LLM generation/validation retries exhausted"
        children, evaluation_errors = _batch(specs, config, models, bank, protocol, profile, out)
        errors.update(evaluation_errors)
        comparisons = []
        for child in children:
            parent = parents[child.id]
            old = {(r["case"], r["seed"]): r for r in parent.evaluation["runs"]}
            paired = [{"case": r["case"], "seed": r["seed"],
                       "fitness_delta": r["fitness"]-old[(r["case"], r["seed"])]["fitness"]}
                      for r in child.evaluation["runs"]]
            comparisons.append({"parent_id": parent.id, "child_id": child.id,
                                "parent_fitness": parent.fitness, "child_fitness": child.fitness,
                                "mean_delta": child.fitness-parent.fitness, "paired": paired})
            child.evaluation["relative_to_parent"] = comparisons[-1]
        for identifier, parent in parents.items():
            observation = next((row for row in comparisons if row["child_id"] == identifier),
                               {"child_id": identifier, "error": errors.get(identifier, "unavailable")})
            parent.evaluation.setdefault("recent_offspring", []).append(observation)
            # Numerical fitness comparisons stay in Analyzer's context, not Coder's pi.
        _write(out / "comparisons" / f"generation_{generation}.json", comparisons)
        population = manage_population([*population, *children], config.pop_size)
        snapshot(generation, children, errors)
    return population
