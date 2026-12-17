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
    _record_counter(counters, "actual_nlp_calls", int(result.get("nlp_attempts", 0)))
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
        result = evaluate_state(full_state, case, solvers=solvers)
        output.put(("ok", result))
    except BaseException as exc:
        output.put(("error", repr(exc)))


def _verified_cost(case, state, result):
    """Recompute the candidate cost with its actual branch heat-capacity rates."""
    if not result.get("feasible") or not result.get("exchangers"):
        return None, False
    from ...problems.hen.standalone_verify import verify_fixed_solution
    try:
        proof = verify_fixed_solution(case, state=state, q=result.get("q"),
                                      exchangers=result["exchangers"], emat_tol=1e-7)
    except (KeyError, TypeError, ValueError, ArithmeticError):
        return None, False
    if not proof["feasible"] or not math.isfinite(proof["tac"]):
        return None, False
    result.update(tac=proof["tac"], exchangers=proof["exchangers"])
    return float(proof["tac"]), True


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



def _fast_qopt_enabled() -> bool:
    return os.environ.get("LELMIN_HEN_FAST_QOPT", "0").strip().lower() in {
        "1", "true", "yes", "on",
    }


def _evaluate_fast_qopt(
    case: str,
    full_state: Sequence[int],
    counters: dict[str, int] | None = None,
    max_iter: int = 150,
) -> dict[str, Any]:
    """Optional heat-only solver for networks without parallel branches."""
    from ...problems.hen.fast_qopt import FixedStructureNLP, structure_from_state
    from ...problems.hen.instances import example as ExampleData
    from ...problems.hen.standalone_verify import UnpackData, verify_fixed_solution

    started_at = time.time()
    try:
        data = UnpackData(ExampleData().data(case))
        structure = structure_from_state(full_state, case, data)
    except Exception as exc:
        result = {
            "feasible": False, "tac": None,
            "reason": f"fast_qopt decode exception: {exc}",
            "failure_class": "numerical_failure", "solver": "fast_qopt",
            "elapsed_s": time.time() - started_at,
        }
        _record_evaluation_result(counters, result)
        return result
    try:
        nlp = FixedStructureNLP(data, structure)
        res = nlp.solve_best(max_iter=max_iter, n_starts=4)
    except Exception as exc:
        result = {
            "feasible": False, "tac": None,
            "reason": f"fast_qopt exception: {exc}",
            "failure_class": "numerical_failure", "solver": "fast_qopt",
            "elapsed_s": time.time() - started_at,
        }
        _record_evaluation_result(counters, result)
        return result
    if not res["success"] or res["q"] is None:
        result = {
            "feasible": False, "tac": None,
            "reason": f"fast_qopt: {res.get('reason', 'no feasible q')}",
            "failure_class": "numerical_failure", "solver": "fast_qopt",
            "elapsed_s": time.time() - started_at,
        }
        _record_evaluation_result(counters, result)
        return result
    q_map = nlp.structure_q_map(res["q"])
    q_rows = [
        {"hot": str(h), "cold": str(c), "q": float(v)}
        for (h, c), v in q_map.items() if float(v) > 1e-9
    ]
    verified = verify_fixed_solution(case, state=list(full_state), q=q_rows)
    if not verified.get("feasible") or verified.get("tac") is None:
        result = {
            "feasible": False, "tac": None,
            "reason": "fast_qopt: strict verify rejected",
            "failure_class": "physical_infeasible", "solver": "fast_qopt",
            "elapsed_s": time.time() - started_at,
        }
        _record_evaluation_result(counters, result)
        return result
    if os.environ.get("LELMIN_HEN_INTEGRATED_REFINE", "0") == "1":
        from .continuous_refine import refine_candidate
        try:
            q_map, verified, refine_stats = refine_candidate(
                case, full_state, q_map, verified,
                seconds=float(os.environ.get("LELMIN_HEN_INTEGRATED_REFINE_SECONDS", "2")))
            _record_counter(counters, "integrated_refine_calls")
            if refine_stats["improvements"]:
                _record_counter(counters, "integrated_refine_improved_states")
        except Exception:
            _record_counter(counters, "integrated_refine_exceptions")
    result = {
        "feasible": True,
        "tac": float(verified["tac"]),
        "solver": "fast_qopt",
        "q": q_map,
        "canonical_state_vector": [int(v) for v in verified["canonical_state_vector"]],
        "structure": verified["structure"],
        "stream_temp": verified["stream_temp"],
        "exchangers": verified["exchangers"],
        "elapsed_s": time.time() - started_at,
        "failure_class": None,
    }
    _record_evaluation_result(counters, result)
    return result


def _receive_worker_message(process: Any, output: Any, timeout: float | None) -> Any:
    """Drain a worker queue before joining; notice crashes even without a limit."""
    deadline = None if timeout is None else time.monotonic() + max(0.0, timeout)
    while True:
        remaining = None if deadline is None else deadline - time.monotonic()
        if remaining is not None and remaining <= 0:
            try:
                return output.get_nowait()
            except queue.Empty:
                return None
        try:
            return output.get(timeout=min(0.05, remaining) if remaining is not None else 0.05)
        except queue.Empty:
            if not process.is_alive():
                # A normally exited worker has flushed its feeder already.
                try:
                    return output.get_nowait()
                except queue.Empty:
                    return None


def _evaluate_full_state(
    case: str,
    full_state: Sequence[int],
    state_time_limit_s: float | None = None,
    counters: dict[str, int] | None = None,
    solvers: Sequence[str] | None = None,
) -> dict[str, Any]:
    from .shared_cache import enabled, protocol, verifies
    from ..state_cache import get_or_compute

    def solve():
        _record_counter(counters, "actual_state_evaluations")
        return _evaluate_full_state_uncached(case, full_state, state_time_limit_s,
                                            counters, solvers)
    if not enabled():
        return solve()
    order = _configured_solver_order(case, solvers)
    key = {"protocol": protocol(), "case": str(case), "state": list(full_state),
           "state_time_limit_s": state_time_limit_s, "solvers": order}
    result, hit = get_or_compute("hen_state", key, solve,
                                lambda result: verifies(case, full_state, result), counters)
    if hit:
        _record_counter(counters, "states_solved")
        _record_evaluation_result(counters, {**result, "nlp_attempts": 0})
    return result


def _evaluate_full_state_uncached(
    case: str,
    full_state: Sequence[int],
    state_time_limit_s: float | None = None,
    counters: dict[str, int] | None = None,
    solvers: Sequence[str] | None = None,
) -> dict[str, Any]:
    solvers = _configured_solver_order(case, solvers)
    _record_counter(counters, "states_solved")
    if _fast_qopt_enabled():
        from ...problems.hen.standalone_solve import has_splits
        from ...problems.hen.standalone_verify import structure_from_state
        if not has_splits(structure_from_state(full_state, case)):
            return _evaluate_fast_qopt(case, full_state, counters)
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
    kernel_timeout_s = limit
    process = ctx.Process(
        target=_state_eval_worker,
        args=(list(full_state), str(case), output, kernel_timeout_s, list(solvers) if solvers is not None else None),
    )
    process.start()
    message = _receive_worker_message(
        process, output, max(0.001, limit - (time.time() - started_at))
    )
    elapsed = time.time() - started_at
    if message is None and process.is_alive():
        _stop_process_tree(process)
        output.close()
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

    process.join(timeout=0.5)
    if process.is_alive():
        _stop_process_tree(process)
    output.close()
    try:
        if message is None:
            raise queue.Empty
        status, payload = message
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
    return os.environ.get("LELMIN_HEN_SOLVER_CONTEXT", "1").strip().lower() in {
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
    tac, feasible = _verified_cost(case, full_state, result)
    if tac is not None:
        cache[key] = float(tac)
    elif not feasible or result.get("failure_class") == "physical_infeasible":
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
        tac, feasible = _verified_cost(case, full_state, result)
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



def _parallel_evaluate_chunk(
    case: str,
    full_states: Sequence[Sequence[int]],
    state_time_limit_s: float | None = None,
    counters: dict[str, int] | None = None,
    n_workers: int = 4,
) -> list[dict[str, Any]]:
    """Evaluate up to ``n_workers`` full states concurrently (subprocess-per-state).

    Mirrors the accounting of :func:`_evaluate_full_state` (states_solved,
    state_timeouts, state_exceptions, per-result counters) and returns the raw
    result dicts in input order.  Wall time is bounded by the slowest state.
    """
    if not full_states:
        return []
    limit = (
        float(state_time_limit_s)
        if state_time_limit_s is not None and float(state_time_limit_s) > 0.0
        else None
    )
    ctx_name = "fork" if os.name == "posix" and "fork" in mp.get_all_start_methods() else None
    ctx = mp.get_context(ctx_name) if ctx_name else mp.get_context()
    solvers = _configured_solver_order(case, None)
    kernel_timeout_s = limit
    started_at = time.time()
    jobs: list[tuple[Any, Any]] = []
    for full_state in full_states:
        _record_counter(counters, "states_solved")
        output = ctx.Queue(maxsize=1)
        process = ctx.Process(
            target=_state_eval_worker,
            args=(list(full_state), str(case), output, kernel_timeout_s, solvers),
        )
        process.start()
        jobs.append((process, output))
    deadline = None if limit is None else started_at + limit
    # Receive before join; otherwise a full pipe keeps a successful worker
    # alive and it is incorrectly killed as a solver timeout.
    results: list[dict[str, Any]] = []
    for process, output in jobs:
        remaining = None if deadline is None else max(0.001, deadline - time.time())
        message = _receive_worker_message(process, output, remaining)
        elapsed = time.time() - started_at
        if message is None and process.is_alive():
            _stop_process_tree(process)
            output.close()
            result: dict[str, Any] = {
                "feasible": False,
                "tac": None,
                "reason": f"state evaluation timeout after {limit:.3g}s",
                "solver": None,
                "elapsed_s": elapsed,
                "timeout": True,
                "failure_class": "numerical_failure",
            }
            _record_counter(counters, "state_timeouts")
            _record_evaluation_result(counters, result)
            results.append(result)
            continue
        process.join(timeout=0.5)
        if process.is_alive():
            _stop_process_tree(process)
        output.close()
        try:
            if message is None:
                raise queue.Empty
            status, payload = message
        except queue.Empty:
            result = {
                "feasible": False,
                "tac": None,
                "reason": f"state evaluation process exited without result (code={process.exitcode})",
                "solver": None,
                "elapsed_s": elapsed,
                "failure_class": "numerical_failure",
            }
            _record_counter(counters, "state_exceptions")
            _record_evaluation_result(counters, result)
            results.append(result)
            continue
        if status == "ok" and isinstance(payload, dict):
            payload.setdefault("elapsed_s", elapsed)
            _record_evaluation_result(counters, payload)
            results.append(payload)
            continue
        result = {
            "feasible": False,
            "tac": None,
            "reason": f"exception: {payload}",
            "failure_class": "numerical_failure",
            "solver": None,
            "elapsed_s": elapsed,
        }
        _record_counter(counters, "state_exceptions")
        _record_evaluation_result(counters, result)
        results.append(result)
    return results


def _parallel_evaluate_states(
    case: str,
    full_states: Sequence[Sequence[int]],
    state_time_limit_s: float | None = None,
    counters: dict[str, int] | None = None,
    n_workers: int = 4,
) -> list[dict[str, Any]]:
    """Evaluate full states concurrently in bounded-size chunks."""
    workers = max(1, int(n_workers))
    results: list[dict[str, Any]] = []
    for start in range(0, len(full_states), workers):
        chunk = full_states[start : start + workers]
        if len(chunk) == 1:
            results.append(
                _evaluate_full_state(
                    case,
                    chunk[0],
                    state_time_limit_s=state_time_limit_s,
                    counters=counters,
                )
            )
        else:
            results.extend(
                _parallel_evaluate_chunk(
                    case,
                    chunk,
                    state_time_limit_s=state_time_limit_s,
                    counters=counters,
                    n_workers=workers,
                )
            )
    return results


def evaluate_filtered_candidate_batch(
    case: str,
    match_set: HENMatchSet,
    states: Sequence[Sequence[int]],
    cache: dict[tuple[int, ...], Optional[float]],
    state_time_limit_s: float | None = None,
    eval_counters: dict[str, int] | None = None,
    solve_context_cache: dict[tuple[int, ...], dict[str, Any]] | None = None,
    max_canonicalizations: int = 3,
    n_workers: int | None = None,
) -> list[dict[str, Any]]:
    """Evaluate candidate states concurrently.

    Returns one record per input state (in order) with the same meaning as
    :func:`evaluate_filtered_candidate_state`::

        {"tac", "cache_hit", "repeated", "state",
         "failure_class", "timeout", "kernel_failure", "model_infeasible"}

    Cache hits are resolved in the parent; uncached states are evaluated in a
    concurrent subprocess batch.  Canonical-state follow-ups (rare) fall back
    to the serial evaluator so accounting stays deterministic.
    """
    try:
        configured = int(os.environ.get("LELMIN_HEN_PARALLEL_EVAL_WORKERS", "4"))
    except ValueError:
        configured = 4
    workers = max(1, min(16, int(n_workers) if n_workers is not None else configured))
    records: list[dict[str, Any]] = []
    pending: list[tuple[int, list[int]]] = []
    for index, state in enumerate(states):
        local = [int(value) for value in state]
        key = state_key(local)
        if key in cache:
            _record_counter(eval_counters, "cache_hits")
            records.append(
                {
                    "tac": cache[key],
                    "cache_hit": True,
                    "repeated": True,
                    "state": local,
                    "failure_class": None,
                    "timeout": False,
                    "kernel_failure": False,
                    "model_infeasible": False,
                }
            )
        else:
            pending.append((index, local))
            records.append(None)
    if pending:
        full_states = [match_set.expand_state(local) for _index, local in pending]
        if _fast_qopt_enabled():
            raw_results = [
                _evaluate_full_state(
                    case,
                    full_state,
                    state_time_limit_s=state_time_limit_s,
                    counters=eval_counters,
                )
                for full_state in full_states
            ]
        else:
            raw_results = _parallel_evaluate_states(
                case,
                full_states,
                state_time_limit_s=state_time_limit_s,
                counters=eval_counters,
                n_workers=workers,
            )
        for (_index, local), raw in zip(pending, raw_results):
            tac, feasible = _verified_cost(case, match_set.expand_state(local), raw)
            timeout = bool(raw.get("timeout"))
            failure_class = raw.get("failure_class")
            if tac is not None:
                key = state_key(local)
                cache[key] = float(tac)
                if solve_context_cache is not None:
                    data = load_case_data(case)
                    solve_context_cache[key] = _build_hen_solve_context(
                        data, local, match_set, raw
                    )
                records[_index] = {
                    "tac": float(tac),
                    "cache_hit": False,
                    "repeated": False,
                    "state": local,
                    "failure_class": None,
                    "timeout": timeout,
                    "kernel_failure": False,
                    "model_infeasible": False,
                }
                continue
            canonical = None
            canonical_full = raw.get("canonical_state_vector")
            if isinstance(canonical_full, list):
                try:
                    canonical = [
                        int(canonical_full[column])
                        for column in match_set.full_indices
                    ]
                except (IndexError, TypeError, ValueError):
                    canonical = None
                if canonical is not None and state_key(canonical) == state_key(local):
                    canonical = None
            if canonical is not None:
                tac2, cache_hit2, repeated2, canonical_state = evaluate_filtered_candidate_state(
                    case,
                    match_set,
                    canonical,
                    cache,
                    state_time_limit_s=state_time_limit_s,
                    eval_counters=eval_counters,
                    max_canonicalizations=max(0, int(max_canonicalizations) - 1),
                    solve_context_cache=solve_context_cache,
                )
                records[_index] = {
                    "tac": tac2,
                    "cache_hit": bool(cache_hit2),
                    "repeated": bool(repeated2),
                    "state": canonical_state,
                    "failure_class": None if tac2 is not None else raw.get("failure_class"),
                    "timeout": False,
                    "kernel_failure": tac2 is None
                    and str(raw.get("failure_class") or "") == "numerical_failure",
                    "model_infeasible": tac2 is None
                    and str(raw.get("failure_class") or "") == "physical_infeasible",
                }
                continue
            if failure_class == "physical_infeasible":
                cache[state_key(local)] = None
            records[_index] = {
                "tac": None,
                "cache_hit": False,
                "repeated": False,
                "state": local,
                "failure_class": failure_class,
                "timeout": timeout,
                "kernel_failure": failure_class == "numerical_failure",
                "model_infeasible": failure_class == "physical_infeasible",
            }
    return records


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
    "evaluate_filtered_candidate_batch",
)
