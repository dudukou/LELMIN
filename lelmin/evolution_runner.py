from __future__ import annotations

import ast
import hashlib
import concurrent.futures
import io
import importlib.metadata
import json
import math
import multiprocessing
import os
import random
import re
import secrets
import shutil
import sys
import textwrap
import time
import tokenize
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from .lns.hen.bundle_scoring import checked_joint_scores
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
from .prompts import HEN_SIGNATURE, build_initial_request_coder_prompt
from .scoring_interface import (
    HEN_ARGUMENTS,
    HEN_MERGED_ARGUMENTS,
    HEN_REQUEST_ARGUMENTS,
    HEN_REQUEST_FUNCTION_HEADER,
    HEN_UNIFIED_ARGUMENTS,
    HEN_UNIFIED_FUNCTION_HEADER,
    check_hen_score_signature,
)
from .search_feedback import evaluation_feedback, register_offspring_feedback
from .profiles import aggregate_profiles, build_hen_profile
from .tools.paths import profile_path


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
    analyzer_feedback: str = "rich"
    shared_cache_dir: str | None = None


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
        information = dict(self.iterative_information)
        if os.environ.get("LELMIN_ANALYZER_FEEDBACK", "rich") == "aggregate":
            for key in ("relative_to_parent", "recent_offspring", "measured_evaluation"):
                information.pop(key, None)
        else:
            information["measured_evaluation"] = evaluation_feedback(self.evaluation)
        return Individual(
            code=self.code,
            fitness=float(self.fitness),
            profile=self.profile,
            iterative_information=information,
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


def _check_action_relabeling(
    fn: Callable, is_request: bool, data: tuple, state: list[int],
    matches: Sequence, kwargs: dict[str, Any],
) -> None:
    """Keep edges and repairs fixed while renumbering the destroy actions."""
    dropped = ([0, 2], [1])
    owners = (1, 0, 1)
    rng = random.getstate()

    def replay(order: tuple[int, int]) -> list[float]:
        random.setstate(rng)
        ids = [order.index(owner) for owner in owners]
        repairs = []
        for index, owner in enumerate(owners):
            target = state.copy()
            for edge in dropped[owner]:
                target[edge] = 0
            target[3 + index] = 1
            repairs.append({"destroy_id": ids[index], "state": target, "features": {}})
        inputs = dict(
            kwargs,
            action_features=[r["features"] for r in repairs],
            action_feature_names=[],
            action_states=[r["state"] for r in repairs],
            candidate_bundle={
                "matches": matches,
                "qs": kwargs["qs"],
                "destroy_actions": [
                    {"destroy_id": pos, "dropped": list(dropped[owner])}
                    for pos, owner in enumerate(order)
                ],
                "repair_actions": repairs,
            },
        )
        args, inputs = deepcopy(((data, state, matches), inputs))
        if is_request:
            output = fn(dict(inputs, data=args[0], state=args[1], matches=args[2]))
        else:
            output = fn(*args, **inputs)
        edges = list(output["neighbor_scores"])
        scores = list(output["repair_scores"])
        if len(edges) != len(matches) or len(scores) != len(repairs):
            raise ValueError("Expected one score per edge and one per repair action")
        pairs = checked_joint_scores(output["joint_scores"], ids)
        values = [float(v) for v in edges + scores]
        if not all(math.isfinite(v) for v in values):
            raise ValueError("non-finite score")
        return values + [v for index in sorted(pairs) for v in pairs[index]]

    try:
        original = replay((0, 1))
        reordered = replay((1, 0))
    finally:
        random.setstate(rng)
    if len(original) != len(reordered) or any(
        not math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-9)
        for a, b in zip(original, reordered)
    ):
        raise ValueError(
            "Scores changed after renumbering destroy actions. Use destroy_id to "
            "find the action and score its dropped edge indices."
        )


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
    if len(lines) > 2048:
        raise ValueError(f"scoring code has {len(lines)} lines, maximum is 2048")
    top_level_functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
    # The request contract permits private numerical helpers while retaining
    # exactly one public entry point. Legacy contracts remain single-function.
    public_functions = [node for node in top_level_functions if not node.name.startswith("_")]
    if len(public_functions) != 1 or public_functions[0].name != function_name:
        raise ValueError("scoring code must contain exactly one public function")
    function = public_functions[0]
    expected_arguments = HEN_ARGUMENTS
    actual_arguments = [argument.arg for argument in function.args.args]
    if (
        function.args.posonlyargs
        or actual_arguments not in (
            expected_arguments, HEN_MERGED_ARGUMENTS, HEN_UNIFIED_ARGUMENTS,
            HEN_REQUEST_ARGUMENTS
        )
        or function.args.vararg is not None
        or function.args.kwonlyargs
        or function.args.kwarg is not None
    ):
        raise ValueError(
            "scoring code must use the legacy, merged, unified, or request signature: "
            f"{HEN_SIGNATURE} or {HEN_REQUEST_FUNCTION_HEADER}"
        )
    for node in ast.walk(function):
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
    try:
        scan_text = " ".join(
            tok.string
            for tok in tokenize.generate_tokens(io.StringIO(cleaned).readline)
            if tok.type != tokenize.COMMENT
        )
    except (IndentationError, tokenize.TokenError):
        scan_text = cleaned
    if any(token in scan_text for token in forbidden_tokens):
        raise ValueError("scoring code uses a private helper, case lookup, or file access")
    namespace: dict[str, Any] = {}
    try:
        exec(compile(tree, "<lelmin-evolved-code>", "exec"), namespace, namespace)
    except Exception as exc:
        raise ValueError(f"code import failed: {exc}") from exc
    fn = namespace.get(function_name)
    if not callable(fn):
        raise ValueError(f"{function_name} is not callable")
    check_hen_score_signature(fn)
    is_merged = actual_arguments == HEN_MERGED_ARGUMENTS
    is_unified = actual_arguments == HEN_UNIFIED_ARGUMENTS
    is_request = actual_arguments == HEN_REQUEST_ARGUMENTS
    data, match_set = get_hen_interface("example1")
    smoke_matches = match_set.matches
    smoke_state = [0 for _ in smoke_matches]
    for i in range(min(3, len(smoke_state))):
        smoke_state[i] = 1
    physical_features = build_hen_public_edge_features(data, smoke_state, match_set)
    rng = random.getstate()
    try:
        call_args = (data, smoke_state, smoke_matches)
        call_kwargs = dict(
            base=1.0,
            hot_counts=None, cold_counts=None, qs=match_set.qs,
            exploration_history={}, restart_counter={"count": 0},
            physical_feature=pack_hen_public_physical_feature(physical_features),
            solver_context=None, source_state=list(smoke_state),
        )
        if is_merged or is_unified:
            call_kwargs.update(
                action_features=[{}],
                action_feature_names=[],
                action_states=[list(smoke_state)],
            )
        if is_unified:
            call_kwargs["candidate_bundle"] = {
                "destroy_actions": [{"dropped": [0]}],
                "repair_actions": [{"destroy_id": 0, "state": list(smoke_state)}],
            }
        if is_request:
            request = dict(call_kwargs)
            request.update({"data": data, "state": smoke_state, "matches": smoke_matches})
            request["action_features"] = [{}]
            request["action_feature_names"] = []
            request["action_states"] = [list(smoke_state)]
            request["candidate_bundle"] = {
                "destroy_actions": [{"dropped": [0]}],
                "repair_actions": [{"destroy_id": 0, "state": list(smoke_state), "features": {}}],
            }
            out = fn(request)
        else:
            out = fn(*call_args, **call_kwargs)
        neighbor_vals = (
            list(out.get("neighbor_scores", []))
            if isinstance(out, dict)
            else list(out)
        )
        repair_vals = []
        joint_vals = []
        if (is_merged or is_unified or is_request) and isinstance(out, dict):
            missing = {"neighbor_scores", "repair_scores", "joint_scores"} - set(out)
            if missing:
                raise ValueError(f"unified output is missing keys: {sorted(missing)}")
            repair_vals = list(out.get("repair_scores", []))
            joint_vals = out["joint_scores"]
            if len(repair_vals) != 1:
                raise ValueError(
                    f"smoke call returned {len(repair_vals)} repair scores, expected 1"
                )
            checked_joint_scores(joint_vals, [0])
            if is_unified or is_request:
                _check_action_relabeling(
                    fn, is_request, data, smoke_state, smoke_matches, call_kwargs
                )
        elif is_merged or is_unified or is_request:
            raise ValueError("merged/unified scorer must return a dictionary")
    except Exception as exc:
        raise ValueError(f"smoke call failed: {exc}") from exc
    finally:
        random.setstate(rng)
    if len(neighbor_vals) != len(smoke_matches):
        raise ValueError(
            f"smoke call returned {len(neighbor_vals)} neighbor scores, "
            f"expected {len(smoke_matches)}"
        )
    for value in [*neighbor_vals, *repair_vals]:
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
    profile = _aggregate_numeric_dicts(profiles)
    for key in ("Dmax", "Smax"):
        values = [float(row[key]) for row in profiles if key in row]
        if values:
            profile[key] = max(values)
    return fitness, profile, iteration_summary


def _require_complete_hen_evaluation(result: Mapping[str, Any], iterations: int) -> None:
    rows = result.get("cases", [])
    if not rows:
        raise ValueError("HEN evaluation has no case results")
    for row in rows:
        if row.get("iterations") != iterations:
            raise ValueError("incomplete HEN evaluation cannot enter fitness")
        try:
            initial, best = float(row["init_tac"]), float(row["best_tac"])
            witness = row["best_strict_verification"]
            valid = (math.isfinite(initial) and math.isfinite(best) and witness.get("feasible")
                     and math.isclose(float(witness["tac"]), best, abs_tol=1e-4, rel_tol=1e-8))
        except (KeyError, TypeError, ValueError, AttributeError):
            valid = False
        if not valid:
            raise ValueError("HEN evaluation requires finite costs and a verified final witness")


def _evaluation_protocol(config: RunnerConfig) -> dict[str, Any]:
    """Fingerprint the actual search configuration, environment and source."""
    fields = ("cases", "seeds", "destroy_sizes", "nt", "time_limit_s",
              "seed_eval_trials", "state_time_limit_s", "initial_state_method",
              "evaluation_parallelism")
    source = hashlib.sha256()
    for path in sorted(Path(__file__).parent.rglob("*.py")):
        source.update(str(path.relative_to(Path(__file__).parent)).encode())
        source.update(path.read_bytes())
    assets = hashlib.sha256()
    path = profile_path()
    assets.update(path.name.encode())
    assets.update(path.read_bytes())
    executables = {}
    executable = shutil.which("ipopt")
    if executable:
        path = Path(executable).resolve()
        executables["ipopt"] = (str(path), path.stat().st_size, path.stat().st_mtime_ns)
    return {
        "schema_version": 1,
        "shared_state_cache": bool(os.environ.get("LELMIN_STATE_CACHE_DIR")),
        "configuration": {name: getattr(config, name) for name in fields},
        "environment": {key: val for key, val in sorted(os.environ.items())
                        if key.startswith("LELMIN_HEN_") or key in
                        {"OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"}},
        "source_sha256": source.hexdigest(),
        "assets_sha256": assets.hexdigest(),
        "python": sys.version,
        "dependencies": {name: importlib.metadata.version(name)
                         for name in ("numpy", "scipy", "pyomo")},
        "solver_executables": executables,
    }


def _stamp_evaluation(result: dict, code: str, config: RunnerConfig) -> None:
    protocol = _evaluation_protocol(config)
    result["protocol"] = protocol
    result["protocol_sha256"] = hashlib.sha256(
        json.dumps(protocol, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()
    result["code_sha256"] = hashlib.sha256(code.encode()).hexdigest()


def _validate_resume(record: PopulationRecord, config: RunnerConfig) -> None:
    expected: dict[str, Any] = {}
    _stamp_evaluation(expected, record.code, config)
    for key in ("protocol_sha256", "code_sha256"):
        if record.evaluation.get(key) != expected[key]:
            raise ValueError("Resume evaluation protocol/code differs or is missing; "
                             "reevaluate the saved code with --seed-code")
    _require_complete_hen_evaluation(record.evaluation, config.nt)
    rows = record.evaluation.get("cases", [])
    pairs = sorted((row.get("case"), row.get("seed")) for row in rows)
    if pairs != sorted((case, seed) for case in config.cases for seed in config.seeds):
        raise ValueError("Resume evaluation cases/seeds are incomplete or different")
    if not rows or any(not row.get("evaluation_summary", {}).get("search_feedback") for row in rows):
        raise ValueError("Resume records lack measured feedback; reevaluate their code")
    fitness = mean_relative_improvement(rows)
    if not math.isfinite(record.fitness) or not math.isclose(record.fitness, fitness, abs_tol=1e-12):
        raise ValueError("Resume fitness disagrees with saved evaluations")


def _training_profile(cases: Sequence[str]) -> dict[str, Any]:
    profiles = [build_hen_profile(*get_hen_interface(case)) for case in cases]
    return {"scope": "HEN incidence proxy, not a proven symbolic Eq.(4)-(8) extraction",
            "training_cases": list(cases), "statistics": aggregate_profiles(profiles)}


def _comparison_record(record: PopulationRecord) -> dict[str, Any]:
    """Build a bounded, matched-evaluation view for the Analyzer.

    The Analyzer should compare measured behavior, rather than infer it from
    source-code text or a single aggregate fitness value.  This summary keeps
    per-case TAC, phase metrics, and sampled decision-diversity counts while
    omitting raw action traces, full state vectors and solver witnesses.
    """
    measured = evaluation_feedback(record.evaluation)
    cases = []
    for row in measured.get("cases", []):
        if not isinstance(row, Mapping):
            continue
        behavior = row.get("behavior_summary")
        if not isinstance(behavior, Mapping):
            behavior = {"status": "unavailable"}
        else:
            behavior = dict(behavior)
            # Detailed action samples remain in evaluation files. Do not let
            # them displace later cases or other individuals in the prompt.
            behavior.pop("decision_trace", None)
        cases.append({
            "case": row.get("case"),
            "seed": row.get("seed"),
            "initial_tac": row.get("initial_tac"),
            "best_tac": row.get("best_tac"),
            "relative_improvement": row.get("relative_improvement"),
            "elapsed_s": row.get("elapsed_s"),
            "iterations": row.get("iterations"),
            "failure_counters": row.get("failure_counters", {}),
            "behavior_summary": behavior,
        })
    return {
        "id": record.id,
        "generation": record.generation,
        "parent_id": record.parent_id,
        "fitness": float(record.fitness),
        "iterative_information": {
            key: val for key, val in record.iterative_information.items()
            if val is None or isinstance(val, (str, int, float, bool))
        },
        "cases": cases,
        "relative_to_parent": record.iterative_information.get(
            "relative_to_parent", {}
        ),
        "recent_offspring": list(record.iterative_information.get(
            "recent_offspring", []
        ))[-2:],
    }


def build_analyzer_comparison_context(
    parent: PopulationRecord,
    population: Sequence[PopulationRecord],
) -> dict[str, Any]:
    """Expose parent/peer measurements for one Analyzer call.

    All records in this context were evaluated with the same configured cases,
    seeds and search budget.  The context is evidence for comparison, not a
    replacement for the public scorer inputs and is never passed to generated
    scoring code.
    """
    ranked = sorted(population, key=lambda rec: float(rec.fitness), reverse=True)
    peers = [_comparison_record(rec) for rec in ranked if rec.id != parent.id]
    return {
        "comparison_contract": {
            "matched_cases_seeds_budget": True,
            "tac_change_percent": "100*(candidate_tac/parent_tac-1); negative is better",
            "decision_comparison": "observational; same discrete source does not prove identical continuous context",
        },
        "parent": _comparison_record(parent),
        "peers": peers,
        "best_id": max(population, key=lambda rec: float(rec.fitness)).id if population else None,
        "worst_id": min(population, key=lambda rec: float(rec.fitness)).id if population else None,
    }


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
        move_trace_path=str(Path(checkpoint_path).with_suffix(".moves.jsonl")) if checkpoint_path else None,
        move_trace_every=1,
    )
    _require_complete_hen_evaluation(result, config.nt)
    _stamp_evaluation(result, cleaned, config)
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
        move_trace_path=str(Path(checkpoint_path).with_suffix(".moves.jsonl")),
        move_trace_every=1,
    )


def _merge_evaluation_results(results: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    cases: list[dict[str, Any]] = []
    for result in results:
        rows = result.get("cases", [])
        if isinstance(rows, list):
            cases.extend(dict(row) for row in rows if isinstance(row, Mapping))
    fitness = mean_relative_improvement(cases)
    cases.sort(key=lambda row: (str(row.get("case")), int(row.get("seed", 0))))
    distinct_starts = {
        case: len({tuple(row.get("evaluation_summary", {}).get("initial_state", []))
                   for row in cases if row.get("case") == case})
        for case in {row.get("case") for row in cases}
    }
    return {"overall": fitness, "fitness": fitness, "cases": cases,
            "distinct_initial_states_per_case": distinct_starts}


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
        try:
            _require_complete_hen_evaluation(result, config.nt)
        except ValueError as exc:
            errors[record_id] = str(exc)
            continue
        _stamp_evaluation(result, str(spec["code"]), config)
        fitness, profile, iterative_information = summarize_hen_evaluation(result)
        record = PopulationRecord(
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
        _write_json(checkpoint_dir / f"{record_id}_evaluation.json", asdict(record))
        records.append(record)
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


def _generate_initial_unified_population(
    *,
    llm_complete: Callable[[str], str],
    size: int,
    retries: int,
    output_dir: Path,
    problem_profile: Mapping[str, Any] | None = None,
) -> list[str]:
    """Generate and validate generation zero with Coder, without a seed code."""
    generated: list[str] = []
    seen: set[str] = set()
    failures: dict[str, str] = {}
    prompt = build_initial_request_coder_prompt(
        signature=HEN_REQUEST_FUNCTION_HEADER,
        problem_profile=problem_profile,
    )
    audit_dir = output_dir / "initial_coder"
    audit_dir.mkdir(parents=True, exist_ok=True)
    (audit_dir / "prompt.txt").write_text(prompt, encoding="utf-8")
    for index in range(max(1, int(size))):
        last_error = "unknown generation error"
        for attempt in range(max(1, int(retries))):
            try:
                response = llm_complete(prompt)
                audit_dir = output_dir / "initial_coder"
                audit_dir.mkdir(parents=True, exist_ok=True)
                (audit_dir / f"response_{index}_{attempt}.txt").write_text(
                    str(response), encoding="utf-8"
                )
                code = validate_scoring_code(str(response))
                key = ast.dump(ast.parse(code), include_attributes=False)
                if key in seen:
                    raise ValueError("duplicate initial program")
                seen.add(key)
                generated.append(code)
                (audit_dir / f"accepted_{index}.py").write_text(
                    code + "\n", encoding="utf-8"
                )
                break
            except Exception as exc:
                last_error = str(exc)
        else:
            failures[str(index)] = last_error
    if failures:
        _write_json(output_dir / "initial_coder_errors.json", failures)
    if len(generated) != max(1, int(size)):
        raise RuntimeError(f"Coder produced {len(generated)} of {size} distinct valid initial scorers: {failures}")
    return generated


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
    resume_generation: int | None = None,
) -> list[PopulationRecord]:
    """Run a compact public LELMIN evolution loop for HEN scoring functions."""
    if config.analyzer_feedback not in {"rich", "aggregate"}:
        raise ValueError("analyzer_feedback must be rich or aggregate")
    if config.shared_cache_dir is not None:
        os.environ["LELMIN_STATE_CACHE_DIR"] = str(Path(config.shared_cache_dir).expanduser().resolve())
    os.environ["LELMIN_ANALYZER_FEEDBACK"] = config.analyzer_feedback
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
    population = list(resume_population or [])
    if population:
        for record in population:
            _validate_resume(record, config)
        if resume_generation is None or resume_generation < max(record.generation for record in population):
            raise ValueError("resume_generation must identify the completed checkpoint, not the creation generation of surviving programs")
        if pops_dir.exists() and any(pops_dir.glob("population_generation_*.json")):
            raise ValueError("Use a new output directory for a resumed population")
        population = manage_population(population, config.pop_size)
    out.mkdir(parents=True, exist_ok=True)
    _write_json(out / "config.json", asdict(config))
    base_generation = int(resume_generation) if population else 0
    if not population:
        generation_started_at = time.time()
        initial_codes = list(seed_codes or [])
        if not initial_codes:
            if llm_complete is None:
                raise RuntimeError(
                    "llm_complete is required to generate the initial unified Coder population"
                )
            initial_codes = _generate_initial_unified_population(
                llm_complete=llm_complete,
                size=max(1, int(config.pop_size)),
                retries=max(1, int(config.llm_retries)),
                output_dir=out,
                problem_profile=_training_profile(config.cases),
            )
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

    _write_population(pops_dir / f"population_generation_{base_generation}.json", population)
    _write_best_code(best_dir / f"best_generation_{base_generation}.py", population)
    _write_best_code(out / "best.py", population)

    if int(config.generations) <= 0:
        return population
    if llm_complete is None:
        raise RuntimeError("llm_complete is required when generations > 0")

    for generation in range(base_generation + 1, base_generation + int(config.generations) + 1):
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
                    comparison_context=build_analyzer_comparison_context(
                        parent, population
                    ),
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
        attempt_errors = dict(evaluation_errors)
        attempt_errors.update({identifier: payload.get("error", "generation failed")
                               for identifier, payload in trace_payloads.items()
                               if payload.get("status") == "failed"})
        attempt_specs = [{"record_id": identifier, "parent_id": payload.get("parent_id")}
                         for identifier, payload in trace_payloads.items()]
        register_offspring_feedback(population, offspring, attempt_errors, attempt_specs)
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
    comparison_context: Mapping[str, Any] | None = None,
) -> tuple[Individual, EvolutionTrace]:
    last_error: Exception | None = None
    individuals = [rec.as_individual() for rec in population]
    parent_ind = parent.as_individual()
    for _ in range(max(1, int(retries))):
        try:
            retry_context = dict(comparison_context or {})
            if last_error is not None:
                retry_context["previous_validation_error"] = str(last_error)
            child, trace = evolve_individual_two_stage(
                individual=parent_ind,
                population=individuals,
                llm_complete=llm_complete,
                signature=(
                    HEN_REQUEST_FUNCTION_HEADER
                    if "def compute_neighbor_score(request" in parent.code
                    else (HEN_UNIFIED_FUNCTION_HEADER
                          if "action_states" in parent.code
                          else HEN_SIGNATURE)
                ),
                comparison_context=retry_context,
            )
            child.code = validate_scoring_code(child.code)
            return child, trace
        except Exception as exc:
            last_error = exc
    raise RuntimeError(f"failed to evolve valid offspring: {last_error}")
