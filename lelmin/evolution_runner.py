from __future__ import annotations

import ast
import concurrent.futures
import json
import math
import multiprocessing
import os
import random
import re
import secrets
import textwrap
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from .lns.hen import (
    HEN_PUBLIC_EDGE_FEATURE_NAMES,
    build_hen_public_edge_features,
    evaluate_hen,
    get_hen_interface,
    pack_hen_public_physical_feature,
    unpack_hen_public_edge_quantities,
)
from .evolution import EvolutionTrace, Individual, evolve_individual_two_stage
from .fitness import mean_relative_improvement
from .prompts import HEN_SIGNATURE


DEFAULT_HEN_SEED_CODE = """
def compute_neighbor_score(
    data,
    state,
    matches,
    base=1.0,
    qs=None,
    exploration_history=None,
    restart_counter=None,
    physical_feature=None,
    **kwargs,
):
    del data, state, qs, exploration_history, restart_counter, kwargs
    quantities = physical_feature["edge_quantities"]
    return [
        float(base)
        + float(row.get("heat_load_fraction", 0.0))
        + float(row.get("residual_heat_fit", 0.0))
        for row in quantities
    ]
""".strip()


@dataclass
class RunnerConfig:
    cases: tuple[str, ...] = ("example1",)
    seeds: tuple[int, ...] = ()
    destroy_sizes: tuple[int, ...] = ()
    nt: int = 1000
    pop_size: int = 4
    generations: int = 5
    offspring_per_generation: int = 4
    output_dir: str = "results/evolution"
    time_limit_s: float | None = None
    checkpoint_interval_s: float = 300.0
    seed_eval_trials: int = 200
    state_time_limit_s: float | None = None
    initial_state_method: str = "constructive"
    random_seed: int | None = None
    llm_retries: int = 2
    evaluation_parallelism: int = 1
    cpu_limit_percent: float = 95.0
    cpu_reserve_cores: int = 2
    cpu_guard_poll_s: float = 5.0


@dataclass
class PopulationRecord:
    id: str
    code: str
    fitness: float
    generation: int
    parent_id: str | None = None
    mode: str | None = None
    profile: Mapping[str, Any] = field(default_factory=dict)
    iterative_information: Mapping[str, Any] = field(default_factory=dict)
    evaluation: Mapping[str, Any] = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)

    def as_individual(self) -> Individual:
        return Individual(
            code=self.code,
            fitness=float(self.fitness),
            profile=self.profile,
            iterative_information=self.iterative_information,
        )


def normalize_code(code: str) -> str:
    return "\n".join(line.rstrip() for line in str(code or "").strip().splitlines())


def extract_code_block(text: str, function_name: str = "compute_neighbor_score") -> str:
    """Extract one Python function from an LLM response."""
    raw = str(text or "").strip()
    if "===CODE_START===" in raw and "===CODE_END===" in raw:
        raw = raw.split("===CODE_START===", 1)[1].split("===CODE_END===", 1)[0]
    fence = re.search(r"```(?:python)?\s*(.*?)```", raw, flags=re.IGNORECASE | re.DOTALL)
    if fence:
        raw = fence.group(1)
    raw = textwrap.dedent(raw).strip()
    try:
        tree = ast.parse(raw)
        if any(isinstance(node, ast.FunctionDef) and node.name == function_name for node in tree.body):
            return raw
    except SyntaxError:
        pass
    start = raw.find(f"def {function_name}")
    if start > 0:
        raw = raw[start:]
    return textwrap.dedent(raw).strip()


def validate_scoring_code(code: str, function_name: str = "compute_neighbor_score") -> str:
    """Return normalized code or raise ValueError with a public, deterministic reason."""
    cleaned = extract_code_block(code, function_name=function_name)
    if not cleaned:
        raise ValueError("empty code")
    try:
        tree = ast.parse(cleaned)
    except SyntaxError as exc:
        raise ValueError(f"syntax error: {exc}") from exc
    funcs = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == function_name]
    if not funcs:
        raise ValueError(f"missing function {function_name}")
    lines = cleaned.splitlines()
    if len(lines) > 320:
        raise ValueError(f"scoring code has {len(lines)} lines, maximum is 320")
    top_level_functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
    if len(top_level_functions) != 1 or top_level_functions[0].name != function_name:
        raise ValueError("scoring code must contain exactly one top-level function")
    function = top_level_functions[0]
    expected_arguments = [
        "data",
        "state",
        "matches",
        "base",
        "qs",
        "exploration_history",
        "restart_counter",
        "physical_feature",
    ]
    actual_arguments = [argument.arg for argument in function.args.args]
    if (
        function.args.posonlyargs
        or actual_arguments != expected_arguments
        or function.args.vararg is not None
        or function.args.kwonlyargs
        or function.args.kwarg is None
        or function.args.kwarg.arg != "kwargs"
    ):
        raise ValueError(f"scoring code must use the required signature: {HEN_SIGNATURE}")
    for node in ast.walk(top_level_functions[0]):
        if isinstance(node, ast.Import):
            if any(alias.name not in {"math", "random"} for alias in node.names):
                raise ValueError("scoring code may only import the standard math and random modules")
        elif isinstance(node, ast.ImportFrom):
            if node.module not in {"math", "random"}:
                raise ValueError("scoring code may only import from the standard math and random modules")
    if "physical_feature" not in cleaned:
        raise ValueError("scoring code must use the public physical_feature input")
    forbidden_tokens = (
        "lelmin.",
        "_thermal_",
        "_structure_",
        "example6",
        "example7",
        "example8",
        "example9",
        "example10",
        "open(",
        "Path(",
    )
    if any(token in cleaned for token in forbidden_tokens):
        raise ValueError("scoring code uses a private helper, case lookup, or file access")
    namespace: dict[str, Any] = {}
    try:
        exec(compile(tree, "<lelmin-evolved-code>", "exec"), namespace, namespace)
    except Exception as exc:
        raise ValueError(f"code import failed: {exc}") from exc
    fn = namespace.get(function_name)
    if not callable(fn):
        raise ValueError(f"{function_name} is not callable")
    data, match_set = get_hen_interface("example1")
    smoke_matches = match_set.matches
    smoke_state = [0 for _ in smoke_matches]
    for i in range(min(3, len(smoke_state))):
        smoke_state[i] = 1
    physical_features = build_hen_public_edge_features(data, smoke_state, match_set)
    try:
        out = fn(
            data,
            smoke_state,
            smoke_matches,
            base=1.0,
            qs=match_set.qs,
            exploration_history={},
            restart_counter={"count": 0},
            match_set=match_set,
            physical_feature=pack_hen_public_physical_feature(physical_features),
            physical_feature_names=HEN_PUBLIC_EDGE_FEATURE_NAMES,
            physical_features=physical_features,
            physical_quantities=unpack_hen_public_edge_quantities(physical_features),
        )
        vals = list(out)
    except Exception as exc:
        raise ValueError(f"smoke call failed: {exc}") from exc
    if len(vals) != len(smoke_matches):
        raise ValueError(f"smoke call returned {len(vals)} scores, expected {len(smoke_matches)}")
    for value in vals:
        try:
            numeric = float(value)
        except Exception as exc:
            raise ValueError(f"non-numeric score: {value!r}") from exc
        if not math.isfinite(numeric):
            raise ValueError("non-finite score")
    return normalize_code(cleaned)


def parent_selection(population: Sequence[PopulationRecord], m: int = 1) -> list[PopulationRecord]:
    """Rank-biased parent selection, following the simple EoH selector."""
    if not population:
        return []
    ranked = sorted(population, key=lambda rec: float(rec.fitness), reverse=True)
    weights = [1.0 / (rank + 1 + len(ranked)) for rank in range(len(ranked))]
    return random.choices(ranked, weights=weights, k=max(1, int(m)))


def manage_population(population: Sequence[PopulationRecord], size: int) -> list[PopulationRecord]:
    """Filter invalid records, deduplicate code, and keep the best individuals."""
    seen: set[str] = set()
    unique: list[PopulationRecord] = []
    for rec in population:
        try:
            fitness = float(rec.fitness)
        except Exception:
            continue
        if not math.isfinite(fitness):
            continue
        key = normalize_code(rec.code)
        if key in seen:
            continue
        seen.add(key)
        unique.append(rec)
    return sorted(unique, key=lambda rec: float(rec.fitness), reverse=True)[: max(1, int(size))]


def _aggregate_numeric_dicts(items: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    buckets: dict[str, list[float]] = {}
    for item in items:
        for key, value in item.items():
            try:
                numeric = float(value)
            except Exception:
                continue
            if math.isfinite(numeric):
                buckets.setdefault(str(key), []).append(numeric)
    out: dict[str, float] = {}
    for key, values in buckets.items():
        if key in {"Dmax", "Smax", "ccm"}:
            out[key] = max(values)
        else:
            out[key] = sum(values) / len(values)
    return out


def summarize_hen_evaluation(
    result: Mapping[str, Any],
) -> tuple[float, dict[str, float], dict[str, float]]:
    cases = result.get("cases", [])
    if not isinstance(cases, list):
        cases = []
    profiles = [case.get("problem_profile", {}) for case in cases if isinstance(case, dict)]
    iterations = [case.get("iterative_information", {}) for case in cases if isinstance(case, dict)]
    iteration_summary = _aggregate_numeric_dicts(iterations)
    fitness = mean_relative_improvement(
        [case for case in cases if isinstance(case, Mapping)]
    )
    iteration_summary["mean_relative_improvement"] = fitness
    return fitness, _aggregate_numeric_dicts(profiles), iteration_summary


def evaluate_code_as_record(
    *,
    code: str,
    record_id: str,
    generation: int,
    config: RunnerConfig,
    parent_id: str | None = None,
    mode: str | None = None,
    checkpoint_dir: Path | None = None,
) -> PopulationRecord:
    cleaned = validate_scoring_code(code)
    checkpoint_path = None
    if checkpoint_dir is not None:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        checkpoint_path = checkpoint_dir / f"{record_id}.json"
    result = evaluate_hen(
        config.cases,
        code_str=cleaned,
        nt=int(config.nt),
        seeds=config.seeds,
        destroy_sizes=config.destroy_sizes or None,
        time_limit_s=config.time_limit_s,
        checkpoint_path=checkpoint_path,
        checkpoint_interval_s=config.checkpoint_interval_s,
        seed_eval_trials=config.seed_eval_trials,
        state_time_limit_s=config.state_time_limit_s,
        initial_state_method=config.initial_state_method,
    )
    fitness, profile, iterative_information = summarize_hen_evaluation(result)
    return PopulationRecord(
        id=record_id,
        code=cleaned,
        fitness=fitness,
        generation=int(generation),
        parent_id=parent_id,
        mode=mode,
        profile=profile,
        iterative_information=iterative_information,
        evaluation=result,
    )


def _read_cpu_times() -> tuple[int, int]:
    fields = Path("/proc/stat").read_text(encoding="utf-8").splitlines()[0].split()
    values = [int(value) for value in fields[1:]]
    idle = values[3] + (values[4] if len(values) > 4 else 0)
    return sum(values), idle


def _sample_cpu_percent(delay_s: float = 0.25) -> float:
    try:
        total_before, idle_before = _read_cpu_times()
        time.sleep(max(0.05, float(delay_s)))
        total_after, idle_after = _read_cpu_times()
    except (OSError, ValueError, IndexError):
        return 0.0
    total_delta = max(1, total_after - total_before)
    idle_delta = max(0, idle_after - idle_before)
    return 100.0 * (1.0 - idle_delta / total_delta)


def _append_jsonl(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(dict(payload), ensure_ascii=False, sort_keys=True) + "\n")


def _guarded_worker_count(
    *,
    config: RunnerConfig,
    task_count: int,
    log_path: Path,
) -> int:
    requested = max(1, min(int(config.evaluation_parallelism), int(task_count)))
    cpu_count = max(1, int(os.cpu_count() or 1))
    limit_percent = min(100.0, max(1.0, float(config.cpu_limit_percent)))
    limit_cores = max(1, int(math.floor(cpu_count * limit_percent / 100.0)))
    reserve = max(0, int(config.cpu_reserve_cores))
    poll_s = max(0.5, float(config.cpu_guard_poll_s))
    while True:
        try:
            load_1m = float(os.getloadavg()[0])
        except (AttributeError, OSError):
            load_1m = 0.0
        cpu_percent = _sample_cpu_percent()
        available = max(0, limit_cores - int(math.ceil(load_1m)) - reserve)
        workers = min(requested, available)
        allowed = cpu_percent < limit_percent and workers >= 1
        _append_jsonl(
            log_path,
            {
                "at": time.time(),
                "allowed": allowed,
                "cpu_count": cpu_count,
                "cpu_limit_percent": limit_percent,
                "cpu_percent": cpu_percent,
                "load_1m": load_1m,
                "limit_cores": limit_cores,
                "reserve_cores": reserve,
                "requested_workers": requested,
                "selected_workers": max(0, workers),
                "task_count": int(task_count),
            },
        )
        if allowed:
            return workers
        time.sleep(poll_s)


def _evaluate_case_seed_task(
    *,
    code: str,
    case: str,
    seed: int,
    config: RunnerConfig,
    checkpoint_path: str,
) -> dict[str, Any]:
    return evaluate_hen(
        (case,),
        code_str=code,
        nt=int(config.nt),
        seeds=(int(seed),),
        destroy_sizes=config.destroy_sizes or None,
        time_limit_s=config.time_limit_s,
        checkpoint_path=checkpoint_path,
        checkpoint_interval_s=config.checkpoint_interval_s,
        seed_eval_trials=config.seed_eval_trials,
        state_time_limit_s=config.state_time_limit_s,
        initial_state_method=config.initial_state_method,
    )


def _merge_evaluation_results(results: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    cases: list[dict[str, Any]] = []
    for result in results:
        rows = result.get("cases", [])
        if isinstance(rows, list):
            cases.extend(dict(row) for row in rows if isinstance(row, Mapping))
    fitness = mean_relative_improvement(cases)
    return {"overall": fitness, "fitness": fitness, "cases": cases}


def evaluate_code_specs_parallel(
    *,
    specs: Sequence[Mapping[str, Any]],
    config: RunnerConfig,
    checkpoint_dir: Path,
    cpu_guard_log: Path,
) -> tuple[list[PopulationRecord], dict[str, str]]:
    """Evaluate candidates over flattened candidate/case/seed tasks."""
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    cleaned_specs: list[dict[str, Any]] = []
    errors: dict[str, str] = {}
    for spec in specs:
        record_id = str(spec["record_id"])
        try:
            cleaned = validate_scoring_code(str(spec["code"]))
        except Exception as exc:
            errors[record_id] = f"code validation failed: {exc}"
            continue
        cleaned_specs.append({**dict(spec), "code": cleaned})

    tasks: list[dict[str, Any]] = []
    for spec in cleaned_specs:
        record_id = str(spec["record_id"])
        for case in config.cases:
            for seed in config.seeds:
                tasks.append(
                    {
                        "record_id": record_id,
                        "code": str(spec["code"]),
                        "case": str(case),
                        "seed": int(seed),
                        "checkpoint_path": str(
                            checkpoint_dir / f"{record_id}_{case}_seed{int(seed)}.json"
                        ),
                    }
                )
    if not tasks:
        return [], errors

    workers = _guarded_worker_count(
        config=config,
        task_count=len(tasks),
        log_path=cpu_guard_log,
    )
    grouped: dict[str, list[Mapping[str, Any]]] = {
        str(spec["record_id"]): [] for spec in cleaned_specs
    }

    def run_task(task: Mapping[str, Any]) -> dict[str, Any]:
        return _evaluate_case_seed_task(
            code=str(task["code"]),
            case=str(task["case"]),
            seed=int(task["seed"]),
            config=config,
            checkpoint_path=str(task["checkpoint_path"]),
        )

    if workers == 1:
        for task in tasks:
            record_id = str(task["record_id"])
            try:
                grouped[record_id].append(run_task(task))
            except Exception as exc:
                errors[record_id] = f"{task['case']}/seed{task['seed']}: {exc}"
    else:
        context = multiprocessing.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=workers,
            mp_context=context,
        ) as executor:
            futures = {
                executor.submit(
                    _evaluate_case_seed_task,
                    code=str(task["code"]),
                    case=str(task["case"]),
                    seed=int(task["seed"]),
                    config=config,
                    checkpoint_path=str(task["checkpoint_path"]),
                ): task
                for task in tasks
            }
            for future in concurrent.futures.as_completed(futures):
                task = futures[future]
                record_id = str(task["record_id"])
                try:
                    grouped[record_id].append(future.result())
                except Exception as exc:
                    errors[record_id] = f"{task['case']}/seed{task['seed']}: {exc}"

    expected = len(config.cases) * len(config.seeds)
    records: list[PopulationRecord] = []
    for spec in cleaned_specs:
        record_id = str(spec["record_id"])
        rows = grouped.get(record_id, [])
        if record_id in errors:
            continue
        if len(rows) != expected:
            errors[record_id] = f"received {len(rows)} evaluations, expected {expected}"
            continue
        result = _merge_evaluation_results(rows)
        fitness, profile, iterative_information = summarize_hen_evaluation(result)
        records.append(
            PopulationRecord(
                id=record_id,
                code=str(spec["code"]),
                fitness=fitness,
                generation=int(spec["generation"]),
                parent_id=(
                    str(spec["parent_id"])
                    if spec.get("parent_id") is not None
                    else None
                ),
                mode=str(spec["mode"]) if spec.get("mode") is not None else None,
                profile=profile,
                iterative_information=iterative_information,
                evaluation=result,
            )
        )
    return records, errors


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _write_population(path: Path, population: Sequence[PopulationRecord]) -> None:
    _write_json(path, [asdict(rec) for rec in population])


def _write_best_code(path: Path, population: Sequence[PopulationRecord]) -> None:
    if not population:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(population[0].code.rstrip() + "\n", encoding="utf-8")


def load_population(path: str | Path) -> list[PopulationRecord]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("resume population must be a JSON list")
    return [PopulationRecord(**item) for item in data if isinstance(item, dict)]


def run_hen_evolution(
    *,
    config: RunnerConfig,
    llm_complete: Callable[[str], str] | None,
    seed_codes: Sequence[str] | None = None,
    resume_population: Sequence[PopulationRecord] | None = None,
) -> list[PopulationRecord]:
    """Run a compact public LELMIN evolution loop for HEN scoring functions."""
    if not config.seeds:
        config.seeds = (secrets.randbits(63),)
    if config.random_seed is None:
        config.random_seed = secrets.randbits(63)
    random.seed(int(config.random_seed))
    try:
        import numpy as np

        np.random.seed(int(config.random_seed))
    except Exception:
        pass

    out = Path(config.output_dir)
    pops_dir = out / "pops"
    trace_dir = out / "trace"
    best_dir = out / "best"
    checkpoint_dir = out / "eval_checkpoints"
    cpu_guard_log = out / "cpu_guard.jsonl"
    generation_log = out / "generation_status.jsonl"
    out.mkdir(parents=True, exist_ok=True)
    _write_json(out / "config.json", asdict(config))

    population = list(resume_population or [])
    if population:
        population = manage_population(population, config.pop_size)
    else:
        generation_started_at = time.time()
        initial_codes = list(seed_codes or [])
        if not initial_codes:
            initial_codes = [DEFAULT_HEN_SEED_CODE]
        seed_specs = [
            {
                "record_id": f"g0_seed{idx}",
                "code": code,
                "generation": 0,
                "parent_id": None,
                "mode": None,
            }
            for idx, code in enumerate(initial_codes)
        ]
        evaluated, seed_errors = evaluate_code_specs_parallel(
            specs=seed_specs,
            config=config,
            checkpoint_dir=checkpoint_dir,
            cpu_guard_log=cpu_guard_log,
        )
        if seed_errors:
            _write_json(out / "seed_evaluation_errors.json", seed_errors)
        if not evaluated:
            raise RuntimeError(f"no valid seed evaluation: {seed_errors}")
        population = manage_population(evaluated, config.pop_size)
        _append_jsonl(
            generation_log,
            {
                "generation": 0,
                "started_at": generation_started_at,
                "finished_at": time.time(),
                "elapsed_s": time.time() - generation_started_at,
                "evaluated": len(evaluated),
                "errors": seed_errors,
                "best_fitness": population[0].fitness if population else None,
            },
        )

    _write_population(pops_dir / "population_generation_0.json", population)
    _write_best_code(best_dir / "best_generation_0.py", population)
    _write_best_code(out / "best.py", population)

    if int(config.generations) <= 0:
        return population
    if llm_complete is None:
        raise RuntimeError("llm_complete is required when generations > 0")

    for generation in range(1, int(config.generations) + 1):
        generation_started_at = time.time()
        pending_specs: list[dict[str, Any]] = []
        trace_payloads: dict[str, dict[str, Any]] = {}
        for child_idx in range(int(config.offspring_per_generation)):
            parents = parent_selection(population, 1)
            if not parents:
                break
            parent = parents[0]
            child_id = f"g{generation}_child{child_idx}"
            trace_payload: dict[str, Any] = {
                "child_id": child_id,
                "parent_id": parent.id,
                "generation": generation,
                "status": "started",
            }
            trace_payloads[child_id] = trace_payload
            try:
                child, trace = _evolve_with_retries(
                    parent=parent,
                    population=population,
                    llm_complete=llm_complete,
                    retries=max(1, int(config.llm_retries)),
                )
                child_code = validate_scoring_code(child.code)
                pending_specs.append(
                    {
                        "record_id": child_id,
                        "code": child_code,
                        "generation": generation,
                        "parent_id": parent.id,
                        "mode": trace.mode,
                    }
                )
                trace_payload.update(
                    {
                        "status": "generated",
                        "mode": trace.mode,
                        "trace": asdict(trace),
                    }
                )
            except Exception as exc:
                trace_payload.update({"status": "failed", "error": str(exc)})
                _write_json(trace_dir / f"{child_id}.json", trace_payload)

        offspring, evaluation_errors = evaluate_code_specs_parallel(
            specs=pending_specs,
            config=config,
            checkpoint_dir=checkpoint_dir,
            cpu_guard_log=cpu_guard_log,
        )
        record_by_id = {record.id: record for record in offspring}
        for child_id, trace_payload in trace_payloads.items():
            record = record_by_id.get(child_id)
            if record is not None:
                trace_payload.update({"status": "ok", "fitness": record.fitness})
            elif child_id in evaluation_errors:
                trace_payload.update(
                    {
                        "status": "failed",
                        "error": evaluation_errors[child_id],
                    }
                )
            _write_json(trace_dir / f"{child_id}.json", trace_payload)
        population = manage_population([*population, *offspring], config.pop_size)
        _write_population(pops_dir / f"population_generation_{generation}.json", population)
        _write_best_code(best_dir / f"best_generation_{generation}.py", population)
        _write_best_code(out / "best.py", population)
        _append_jsonl(
            generation_log,
            {
                "generation": generation,
                "started_at": generation_started_at,
                "finished_at": time.time(),
                "elapsed_s": time.time() - generation_started_at,
                "generated": len(pending_specs),
                "evaluated": len(offspring),
                "errors": evaluation_errors,
                "population_size": len(population),
                "best_id": population[0].id if population else None,
                "best_fitness": population[0].fitness if population else None,
            },
        )
    return population


def _evolve_with_retries(
    *,
    parent: PopulationRecord,
    population: Sequence[PopulationRecord],
    llm_complete: Callable[[str], str],
    retries: int,
) -> tuple[Individual, EvolutionTrace]:
    last_error: Exception | None = None
    individuals = [rec.as_individual() for rec in population]
    parent_ind = parent.as_individual()
    for _ in range(max(1, int(retries))):
        try:
            child, trace = evolve_individual_two_stage(
                individual=parent_ind,
                population=individuals,
                llm_complete=llm_complete,
                signature=HEN_SIGNATURE,
            )
            child.code = validate_scoring_code(child.code)
            return child, trace
        except Exception as exc:
            last_error = exc
    raise RuntimeError(f"failed to evolve valid offspring: {last_error}")
