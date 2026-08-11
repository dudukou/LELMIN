"""Internal HEN evaluation component."""

from __future__ import annotations

import math
import multiprocessing as mp
import os
import queue
import signal
import time
from typing import Any, Optional, Sequence

from ...problems.hen.tac_model import evaluate_state
from ...profiles import HENMatchSet
from ..common import state_key

from .types import (
    load_case_data,
)

from .physics import (
    _build_hen_solve_context,
)


def _evaluation_counter() -> dict[str, int]:
    return {
        "states_solved": 0,
        "states_feasible": 0,
        "states_infeasible": 0,
        "solver_kernel_failures": 0,
        "solver_model_infeasible": 0,
        "solver_numerical_failures": 0,
        "solver_physical_infeasible": 0,
        "fast_screen_rejections": 0,
        "state_timeouts": 0,
        "state_exceptions": 0,
        "cache_hits": 0,
        "repair_candidates_generated": 0,
        "repair_candidates_unique": 0,
        "repair_candidates_duplicate": 0,
        "repair_candidates_active_cap_rejected": 0,
        "repair_candidates_evaluated": 0,
        "repair_candidates_feasible": 0,
        "repair_pool_calls": 0,
        "repair_source_fallbacks": 0,
        "archive_candidates_added": 0,
        "archive_restarts": 0,
        "infeasible_candidates_scored": 0,
        "infeasible_candidates_accepted": 0,
        "infeasible_reference_candidates": 0,
        "infeasible_reference_accepted": 0,
    }


def _record_counter(counters: dict[str, int] | None, key: str, amount: int = 1) -> None:
    if counters is not None:
        counters[key] = counters.get(key, 0) + int(amount)


def _record_evaluation_result(counters: dict[str, int] | None, result: dict[str, Any]) -> None:
    if counters is None:
        return
    feasible = bool(result.get("feasible"))
    _record_counter(counters, "states_feasible" if feasible else "states_infeasible")
    solver = str(result.get("solver") or "none").strip().lower().replace("-", "_")
    _record_counter(counters, f"solver_{solver}")
    reason = str(result.get("reason") or "").lower()
    failure_class = result.get("failure_class")
    if failure_class == "numerical_failure":
        _record_counter(counters, "solver_numerical_failures")
        _record_counter(counters, "solver_kernel_failures")
    elif failure_class == "physical_infeasible":
        _record_counter(counters, "solver_physical_infeasible")
        _record_counter(counters, "solver_model_infeasible")
    elif failure_class == "noncanonical_state":
        _record_counter(counters, "solver_noncanonical_states")
    if "all solver kernels failed" in reason:
        if failure_class in {"numerical_failure", "physical_infeasible"}:
            return
        attempts = result.get("attempts") if isinstance(result.get("attempts"), list) else []
        attempt_reasons = " ".join(
            str(attempt.get("reason") or "").lower()
            for attempt in attempts
            if isinstance(attempt, dict)
        )
        operational_markers = (
            "timeout",
            "timed out",
            "exception",
            "unavailable",
            "could not execute",
            "exited without result",
            "unknown solver kernel",
        )
        if any(marker in attempt_reasons for marker in operational_markers):
            _record_counter(counters, "solver_kernel_failures")
        else:
            _record_counter(counters, "solver_model_infeasible")
    if solver == "none" and "screen" in reason:
        _record_counter(counters, "fast_screen_rejections")


def _evaluation_health(counters: dict[str, int], iterations: int) -> dict[str, float]:
    solved = max(0, int(counters.get("states_solved", 0)))
    cache_hits = max(0, int(counters.get("cache_hits", 0)))
    generated = max(0, int(counters.get("repair_candidates_generated", 0)))
    unique = max(0, int(counters.get("repair_candidates_unique", 0)))
    duplicates = max(0, int(counters.get("repair_candidates_duplicate", 0)))
    active_cap_rejected = max(0, int(counters.get("repair_candidates_active_cap_rejected", 0)))
    evaluated = max(0, int(counters.get("repair_candidates_evaluated", 0)))
    feasible = max(0, int(counters.get("repair_candidates_feasible", 0)))
    pool_calls = max(0, int(counters.get("repair_pool_calls", 0)))
    fallbacks = max(0, int(counters.get("repair_source_fallbacks", 0)))
    return {
        "solver_kernel_failure_rate": float(counters.get("solver_kernel_failures", 0)) / float(max(1, solved)),
        "solver_model_infeasible_rate": float(counters.get("solver_model_infeasible", 0)) / float(max(1, solved)),
        "state_timeout_rate": float(counters.get("state_timeouts", 0)) / float(max(1, solved)),
        "cache_hit_rate": float(cache_hits) / float(max(1, solved + cache_hits)),
        "repair_duplicate_rate": float(duplicates) / float(max(1, generated)),
        "repair_active_cap_rejection_rate": float(active_cap_rejected) / float(max(1, generated)),
        "repair_novelty_rate": float(unique) / float(max(1, generated)),
        "repair_feasible_rate": float(feasible) / float(max(1, evaluated)),
        "source_fallback_rate": float(fallbacks) / float(max(1, pool_calls)),
    }


def _state_eval_worker(
    full_state: list[int],
    case: str,
    output: Any,
    kernel_timeout_s: float | None = None,
    solvers: Sequence[str] | None = None,
) -> None:
    if os.name == "posix":
        try:
            os.setsid()
        except Exception:
            pass
    if kernel_timeout_s is not None and "LELMIN_HEN_KERNEL_TIMEOUT" not in os.environ:
        try:
            timeout = float(kernel_timeout_s)
            if timeout > 0.0 and math.isfinite(timeout):
                os.environ["LELMIN_HEN_KERNEL_TIMEOUT"] = f"{timeout:.6g}"
        except Exception:
            pass
    try:
        output.put(
            (
                "ok",
                evaluate_state(
                    full_state,
                    case,
                    debug=_solver_context_enabled(),
                    solvers=solvers,
                ),
            )
        )
    except BaseException as exc:
        output.put(("error", repr(exc)))


def _configured_solver_order(case: str, solvers: Sequence[str] | None) -> list[str] | None:
    if solvers is not None:
        return [str(name) for name in solvers]
    raw = os.environ.get("LELMIN_HEN_SEARCH_SOLVERS", "").strip()
    if not raw:
        return None
    default: list[str] | None = None
    for entry in raw.split(";"):
        key, separator, values = entry.partition("=")
        if not separator:
            default = [name.strip() for name in entry.split(",") if name.strip()]
            continue
        order = [name.strip() for name in values.split(",") if name.strip()]
        if key.strip() == str(case):
            return order or None
        if key.strip() in {"*", "default"}:
            default = order or None
    return default


def _stop_process_tree(process: mp.Process) -> None:
    if process.pid is None:
        return
    if os.name == "posix":
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            process.terminate()
        except Exception:
            process.terminate()
    else:
        process.terminate()
    process.join(timeout=2.0)
    if process.is_alive():
        if os.name == "posix":
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                process.kill()
            except Exception:
                process.kill()
        else:
            process.kill()
        process.join(timeout=2.0)


def _evaluate_full_state(
    case: str,
    full_state: Sequence[int],
    state_time_limit_s: float | None = None,
    counters: dict[str, int] | None = None,
    solvers: Sequence[str] | None = None,
) -> dict[str, Any]:
    solvers = _configured_solver_order(case, solvers)
    _record_counter(counters, "states_solved")
    if state_time_limit_s is None or float(state_time_limit_s) <= 0.0:
        try:
            result = evaluate_state(
                full_state,
                case,
                debug=_solver_context_enabled(),
                solvers=solvers,
            )
            _record_evaluation_result(counters, result)
            return result
        except Exception as exc:
            _record_counter(counters, "state_exceptions")
            result = {"feasible": False, "tac": None, "reason": f"exception: {exc}", "solver": None}
            result["failure_class"] = "numerical_failure"
            _record_evaluation_result(counters, result)
            return result

    limit = float(state_time_limit_s)
    ctx_name = "fork" if os.name == "posix" and "fork" in mp.get_all_start_methods() else None
    ctx = mp.get_context(ctx_name) if ctx_name else mp.get_context()
    output = ctx.Queue(maxsize=1)
    started_at = time.time()
    kernel_timeout_s = max(1.0, min(8.0, limit / 3.0))
    process = ctx.Process(
        target=_state_eval_worker,
        args=(list(full_state), str(case), output, kernel_timeout_s, list(solvers) if solvers is not None else None),
    )
    process.start()
    process.join(timeout=limit)
    elapsed = time.time() - started_at
    if process.is_alive():
        _stop_process_tree(process)
        _record_counter(counters, "state_timeouts")
        result = {
            "feasible": False,
            "tac": None,
            "reason": f"state evaluation timeout after {limit:.3g}s",
            "solver": None,
            "elapsed_s": elapsed,
            "timeout": True,
            "failure_class": "numerical_failure",
        }
        _record_evaluation_result(counters, result)
        return result

    try:
        status, payload = output.get_nowait()
    except queue.Empty:
        _record_counter(counters, "state_exceptions")
        result = {
            "feasible": False,
            "tac": None,
            "reason": f"state evaluation process exited without result (code={process.exitcode})",
            "solver": None,
            "elapsed_s": elapsed,
            "failure_class": "numerical_failure",
        }
        _record_evaluation_result(counters, result)
        return result

    if status == "ok" and isinstance(payload, dict):
        payload.setdefault("elapsed_s", elapsed)
        _record_evaluation_result(counters, payload)
        return payload
    _record_counter(counters, "state_exceptions")
    result = {
        "feasible": False,
        "tac": None,
        "reason": f"exception: {payload}",
        "failure_class": "numerical_failure",
        "solver": None,
        "elapsed_s": elapsed,
    }
    _record_evaluation_result(counters, result)
    return result


def _solver_context_enabled() -> bool:
    return os.environ.get("LELMIN_HEN_SOLVER_CONTEXT", "0").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def evaluate_filtered_state(
    case: str,
    match_set: HENMatchSet,
    state: Sequence[int],
    cache: dict[tuple[int, ...], Optional[float]],
    state_time_limit_s: float | None = None,
    eval_counters: dict[str, int] | None = None,
    solve_context_cache: dict[tuple[int, ...], dict[str, Any]] | None = None,
) -> tuple[Optional[float], bool, bool]:
    key = state_key(state)
    repeated = key in cache
    if repeated:
        _record_counter(eval_counters, "cache_hits")
        return cache[key], True, True
    full_state = match_set.expand_state(state)
    result = _evaluate_full_state(case, full_state, state_time_limit_s=state_time_limit_s, counters=eval_counters)
    tac = result.get("tac") if result.get("feasible") else None
    if tac is not None:
        cache[key] = float(tac)
    elif result.get("failure_class") == "physical_infeasible":
        cache[key] = None
    if tac is not None and solve_context_cache is not None:
        data = load_case_data(case)
        solve_context_cache[key] = _build_hen_solve_context(data, state, match_set, result)
    return float(tac) if tac is not None else None, False, False


def evaluate_filtered_candidate_state(
    case: str,
    match_set: HENMatchSet,
    state: Sequence[int],
    cache: dict[tuple[int, ...], Optional[float]],
    state_time_limit_s: float | None = None,
    eval_counters: dict[str, int] | None = None,
    max_canonicalizations: int = 3,
    solve_context_cache: dict[tuple[int, ...], dict[str, Any]] | None = None,
) -> tuple[Optional[float], bool, bool, list[int]]:
    """Evaluate and prune zero-duty fixed units to a canonical physical state."""
    local = [int(value) for value in state]
    visited: set[tuple[int, ...]] = set()
    any_cache_hit = False
    for _ in range(max(0, int(max_canonicalizations)) + 1):
        key = state_key(local)
        if key in visited:
            return None, any_cache_hit, True, local
        visited.add(key)
        if key in cache:
            _record_counter(eval_counters, "cache_hits")
            any_cache_hit = True
            return cache[key], True, True, local

        full_state = match_set.expand_state(local)
        result = _evaluate_full_state(
            case,
            full_state,
            state_time_limit_s=state_time_limit_s,
            counters=eval_counters,
        )
        tac = result.get("tac") if result.get("feasible") else None
        if tac is not None:
            cache[key] = float(tac)
            if solve_context_cache is not None:
                data = load_case_data(case)
                solve_context_cache[key] = _build_hen_solve_context(data, local, match_set, result)
            return cache[key], any_cache_hit, False, local
        canonical_full = result.get("canonical_state_vector")
        if not isinstance(canonical_full, list):
            if result.get("failure_class") == "physical_infeasible":
                cache[key] = None
            return None, any_cache_hit, False, local
        try:
            canonical = [int(canonical_full[index]) for index in match_set.full_indices]
        except (IndexError, TypeError, ValueError):
            if result.get("failure_class") == "physical_infeasible":
                cache[key] = None
            return None, any_cache_hit, False, local
        if len(canonical) != len(match_set.matches) or state_key(canonical) == key:
            if result.get("failure_class") == "physical_infeasible":
                cache[key] = None
            return None, any_cache_hit, False, local
        _record_counter(eval_counters, "repair_candidates_canonicalized")
        local = canonical
    return None, any_cache_hit, False, local


__all__ = (
    "_evaluation_counter",
    "_record_counter",
    "_record_evaluation_result",
    "_evaluation_health",
    "_state_eval_worker",
    "_configured_solver_order",
    "_stop_process_tree",
    "_evaluate_full_state",
    "_solver_context_enabled",
    "evaluate_filtered_state",
    "evaluate_filtered_candidate_state",
)
