"""Unified standalone HEN solver for LELMIN.

The public API is intentionally one evaluator:

    evaluate_state(state, example_id, debug=False)

Internally it tries the bundled fixed-structure solver kernels in a case-aware
order:

- SCIP/NISO guarded model for split-flow records such as H8C7/example7;
- ISO IPOPT fixed-structure NLP for cyclic ISO records such as H10C10/H13C7;
- fast serial topological evaluator for simple serial records such as H22C17.

The kernels live in :mod:`lelmin.problems.hen.kernels`, so an installed wheel does
not depend on the layout of the original research workspace.
"""

from __future__ import annotations

import importlib
import math
import os
import signal
import sys
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

from .standalone_verify import state_template
from .thermodynamics import ThermodynamicDomainError, lmtd

try:
    from .instances import example
except Exception:  # pragma: no cover - script-style fallback
    from instances import example  # type: ignore


EncodedState = Union[int, Iterable[int]]

MODEL_NAME = "standalone_solve"

_KERNEL_MODULES = {
    "niso_guarded": ".kernels.standalone_tac_SCIP_NISO_guarded",
    "iso_ipopt": ".kernels.standalone_tac_ISO_ipopt",
    "fast_serial": ".kernels.standalone_tac",
}

def _load_kernel(kernel: str):
    module_name = _KERNEL_MODULES[kernel]
    return importlib.import_module(module_name, package=__package__)


def _ensure_env_bin_on_path() -> None:
    env_bin = Path(sys.executable).resolve().parent
    if not env_bin.exists():
        return
    env_bin_str = str(env_bin)
    path_parts = os.environ.get("PATH", "").split(os.pathsep)
    if env_bin_str not in path_parts:
        os.environ["PATH"] = env_bin_str + os.pathsep + os.environ.get("PATH", "")


def _case_payload(example_id: Union[int, str]) -> tuple[Any, ...]:
    payload = example().data(example_id)
    if payload is None:
        raise ValueError(f"unknown HEN example: {example_id}")
    return payload


def _decode_values(encoded: EncodedState, columns: List[Tuple[str, str]], max_stage: int) -> List[int]:
    base = int(max_stage) + 1
    if isinstance(encoded, int):
        values: List[int] = []
        code = int(encoded)
        for _ in columns:
            values.append(code % base)
            code //= base
        return values
    values = [int(v) for v in encoded]
    if len(values) != len(columns):
        raise ValueError(f"expected {len(columns)} state values, got {len(values)}")
    return values


def _build_structure(values: List[int], columns: List[Tuple[str, str]], max_stage: int) -> Dict[Tuple[str, str], int]:
    struct: Dict[Tuple[str, str], int] = {}
    for value, pair in zip(values, columns):
        stage = int(value)
        if stage <= 0:
            continue
        struct[pair] = max(1, min(int(max_stage), stage))
    return struct


def _graph_cycle_count(edges: Iterable[Tuple[str, str]]) -> tuple[int, int, int, int]:
    adjacency: Dict[str, set[str]] = defaultdict(set)
    edge_count = 0
    for a, b in edges:
        left = str(a)
        right = str(b)
        adjacency[left].add(right)
        adjacency[right].add(left)
        edge_count += 1
    if not adjacency:
        return 0, 0, 0, 0

    seen: set[str] = set()
    components = 0
    for node in adjacency:
        if node in seen:
            continue
        components += 1
        queue = deque([node])
        seen.add(node)
        while queue:
            current = queue.popleft()
            for nxt in adjacency[current]:
                if nxt not in seen:
                    seen.add(nxt)
                    queue.append(nxt)
    node_count = len(adjacency)
    cycles = max(0, edge_count - node_count + components)
    max_degree = max((len(v) for v in adjacency.values()), default=0)
    return cycles, components, node_count, max_degree


def _fast_structure_screen(encoded: EncodedState, example_id: Union[int, str]) -> Dict[str, Any]:
    """Cheap state classifier before invoking Pyomo or fixed-structure kernels."""
    payload = _case_payload(example_id)
    thin = payload[0]
    tcin = payload[4]
    emat = float(payload[21])
    other = payload[23:]
    nmin_max = int(other[0])
    max_stage = int(other[1])
    tpl = state_template(example_id)
    columns = list(tpl["columns"])
    values = _decode_values(encoded, columns, max_stage)
    struct = _build_structure(values, columns, max_stage)

    covered_hot = {h for h, c in struct if h != "HU"}
    covered_cold = {c for h, c in struct if c != "CU"}
    missing_hot = sorted(set(thin) - covered_hot)
    missing_cold = sorted(set(tcin) - covered_cold)
    if not struct:
        return {
            "ok": False,
            "reason": "empty structure",
            "values": values,
            "columns": columns,
            "structure": struct,
        }
    if missing_hot or missing_cold:
        return {
            "ok": False,
            "reason": "structure does not cover all streams",
            "missing_hot": missing_hot,
            "missing_cold": missing_cold,
            "active_count": len(struct),
            "nmin_max": nmin_max,
            "values": values,
            "columns": columns,
            "structure": struct,
        }

    process_edges = [(h, c) for h, c in struct if h != "HU" and c != "CU"]
    all_edges = [(h, c) for h, c in struct]
    cycles, components, node_count, max_degree = _graph_cycle_count(all_edges)
    process_cycles, _, _, process_max_degree = _graph_cycle_count(process_edges)

    stage_groups: Dict[Tuple[str, int], int] = defaultdict(int)
    for (h, c), stage in struct.items():
        if h != "HU" and c != "CU":
            stage_groups[(str(h), int(stage))] += 1
            stage_groups[(str(c), int(stage))] += 1
    parallel_stage_splits = sum(1 for count in stage_groups.values() if count > 1)
    utility_count = sum(1 for h, c in struct if h == "HU" or c == "CU")
    process_count = len(process_edges)
    active_count = len(struct)
    no_process = process_count == 0
    serial_acyclic = process_cycles == 0 and parallel_stage_splits == 0
    split_like = parallel_stage_splits > 0
    cyclic_iso_like = process_cycles > 0

    # A very loose temperature-gap sanity check. The column generator already
    # filters most impossible pairs; this catches externally supplied states.
    invalid_gap = []
    for h, c in struct:
        if h == "HU" or c == "CU":
            continue
        if float(thin[h]) <= float(tcin[c]) + emat:
            invalid_gap.append((h, c))
    if invalid_gap:
        return {
            "ok": False,
            "reason": "process matches violate inlet EMAT screen",
            "invalid_gap": invalid_gap,
            "active_count": active_count,
            "nmin_max": nmin_max,
            "values": values,
            "columns": columns,
            "structure": struct,
        }

    return {
        "ok": True,
        "reason": None,
        "active_count": active_count,
        "nmin_max": nmin_max,
        "process_count": process_count,
        "utility_count": utility_count,
        "cycles": cycles,
        "process_cycles": process_cycles,
        "components": components,
        "node_count": node_count,
        "max_degree": max_degree,
        "process_max_degree": process_max_degree,
        "parallel_stage_splits": parallel_stage_splits,
        "serial_acyclic": serial_acyclic,
        "split_like": split_like,
        "cyclic_iso_like": cyclic_iso_like,
        "no_process": no_process,
        "values": values,
        "columns": columns,
        "structure": struct,
    }


def _niso_cases() -> set[str]:
    configured = os.environ.get("LELMIN_HEN_NISO_CASES", "example7")
    return {item.strip() for item in configured.split(",") if item.strip()}


def _solver_order(
    example_id: Union[int, str],
    solvers: Optional[Iterable[str]] = None,
    screen: Optional[Dict[str, Any]] = None,
) -> List[str]:
    requested: Optional[List[str]] = None
    if solvers is not None:
        requested = [str(s).strip() for s in solvers if str(s).strip()]

    env_order = os.environ.get("LELMIN_HEN_SOLVER_ORDER", "").strip()
    if requested is None and env_order:
        requested = [part.strip() for part in env_order.split(",") if part.strip()]

    nlp_order = (
        ["niso_guarded"]
        if str(example_id) in _niso_cases()
        else ["iso_ipopt"]
    )
    if not screen or not screen.get("ok"):
        return [
            kernel
            for kernel in (requested or nlp_order)
            if kernel != "fast_serial"
        ]

    serial_acyclic = (
        bool(screen.get("serial_acyclic"))
        and not bool(screen.get("split_like"))
        and str(example_id) not in _niso_cases()
    )
    if requested is not None:
        order = [
            kernel
            for kernel in requested
            if kernel in _KERNEL_MODULES
            and (kernel != "fast_serial" or serial_acyclic)
        ]
        if order:
            return order
        if serial_acyclic:
            return ["fast_serial"]
        return nlp_order

    if os.environ.get("LELMIN_HEN_STRUCTURE_ROUTING", "1").lower() in {"0", "false", "no"}:
        return ["fast_serial"] if serial_acyclic else nlp_order
    if serial_acyclic:
        if os.environ.get("LELMIN_HEN_ACYCLIC_FALLBACK_SLOW", "1").lower() in {"1", "true", "yes"}:
            return ["fast_serial", *nlp_order]
        return ["fast_serial"]
    if screen.get("split_like"):
        return nlp_order
    if screen.get("cyclic_iso_like"):
        return nlp_order
    return nlp_order


def _state_values(encoded: EncodedState, example_id: Union[int, str]) -> Optional[List[int]]:
    if isinstance(encoded, int):
        return None
    try:
        return [int(v) for v in encoded]
    except Exception:
        return None


def _normalize_exchangers(raw: Any) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    if not raw:
        return out
    for item in raw:
        if not isinstance(item, dict):
            continue
        q_val = item.get("q", item.get("Q"))
        if q_val is None:
            continue
        left_delta = float(item.get("left_delta", item.get("DT1")))
        right_delta = float(item.get("right_delta", item.get("DT2")))
        entry = {
            "hot": str(item["hot"]),
            "cold": str(item["cold"]),
            "stage": item.get("stage"),
            "q": float(q_val),
            "area": float(item["area"]) if item.get("area") is not None else None,
            "left_delta": left_delta,
            "right_delta": right_delta,
            "hot_in": item.get("hot_in", item.get("Th_in")),
            "hot_out": item.get("hot_out", item.get("Th_out")),
            "cold_in": item.get("cold_in", item.get("Tc_in")),
            "cold_out": item.get("cold_out", item.get("Tc_out")),
            "source": item.get("source", "solver"),
        }
        if left_delta > 0 and right_delta > 0:
            try:
                entry["lmtd"] = lmtd(left_delta, right_delta)
            except ThermodynamicDomainError:
                entry["lmtd"] = None
        if "emat_violation" in item:
            entry["emat_violation"] = bool(item["emat_violation"])
        if "type" in item:
            entry["type"] = item["type"]
        if "FH" in item:
            entry["hot_flow"] = float(item["FH"])
        if "FC" in item:
            entry["cold_flow"] = float(item["FC"])
        out.append(entry)
    return out


def _extract_details(result: Dict[str, Any], kernel: str) -> Tuple[Dict[Tuple[str, str], float], List[Dict[str, Any]], Any]:
    q_raw = result.get("q")
    exchangers_raw = result.get("exchangers")
    stream_temp = result.get("stream_temp")

    diagnostics = result.get("diagnostics") or {}
    if kernel == "niso_guarded":
        fixed = diagnostics.get("fixed_binaries") or {}
        exchangers_raw = exchangers_raw or fixed.get("exchangers")
        stream_temp = stream_temp or fixed.get("stream_temp")
    elif kernel == "iso_ipopt":
        exchangers_raw = exchangers_raw or diagnostics.get("exchangers")
        q_raw = q_raw or diagnostics.get("q")
        stream_temp = stream_temp or diagnostics.get("stream_temp")

    exchangers = _normalize_exchangers(exchangers_raw)
    q: Dict[Tuple[str, str], float] = {}
    if isinstance(q_raw, dict):
        for pair, value in q_raw.items():
            if isinstance(pair, tuple) and len(pair) == 2:
                q[(str(pair[0]), str(pair[1]))] = float(value)
            elif isinstance(pair, str) and "-" in pair:
                h, c = pair.split("-", 1)
                q[(h.strip(), c.strip())] = float(value)
    if not q and exchangers:
        for item in exchangers:
            q[(item["hot"], item["cold"])] = float(item["q"])
    return q, exchangers, stream_temp


def _strict_active_duty_enabled(example_id: Union[int, str]) -> bool:
    configured = os.environ.get("LELMIN_HEN_STRICT_ACTIVE_DUTY_CASES", "*")
    cases = {item.strip() for item in configured.split(",") if item.strip()}
    return "*" in cases or str(example_id) in cases


def _inactive_active_duty_pairs(
    example_id: Union[int, str],
    structure: Dict[Tuple[str, str], int],
    q: Dict[Tuple[str, str], float],
) -> List[Tuple[Tuple[str, str], float, float]]:
    """Return fixed units that the continuous solve leaves effectively unused."""
    if not _strict_active_duty_enabled(example_id):
        return []
    payload = _case_payload(example_id)
    thin, thout, fh = payload[0], payload[1], payload[3]
    tcin, tcout, fc = payload[4], payload[5], payload[7]
    try:
        fraction = max(0.0, float(os.environ.get("LELMIN_HEN_MIN_ACTIVE_DUTY_FRAC", "1e-8")))
    except ValueError:
        fraction = 1e-8
    try:
        absolute = max(0.0, float(os.environ.get("LELMIN_HEN_MIN_ACTIVE_DUTY", "1e-6")))
    except ValueError:
        absolute = 1e-6
    hot_duty = {
        str(h): max(0.0, float(fh[h]) * (float(thin[h]) - float(thout[h])))
        for h in thin
    }
    cold_duty = {
        str(c): max(0.0, float(fc[c]) * (float(tcout[c]) - float(tcin[c])))
        for c in tcin
    }
    inactive: List[Tuple[Tuple[str, str], float, float]] = []
    for h, c in structure:
        if h == "HU":
            scale = cold_duty.get(str(c), 0.0)
        elif c == "CU":
            scale = hot_duty.get(str(h), 0.0)
        else:
            scale = min(hot_duty.get(str(h), 0.0), cold_duty.get(str(c), 0.0))
        minimum = max(absolute, fraction * max(scale, 0.0))
        duty = float(q.get((str(h), str(c)), 0.0))
        if not math.isfinite(duty) or duty < minimum:
            inactive.append(((str(h), str(c)), duty, minimum))
    return inactive


def _active_duty_consistency_reason(
    example_id: Union[int, str],
    structure: Dict[Tuple[str, str], int],
    q: Dict[Tuple[str, str], float],
) -> Optional[str]:
    inactive = _inactive_active_duty_pairs(example_id, structure, q)
    if not inactive:
        return None
    (h, c), duty, minimum = inactive[0]
    return (
        f"active exchanger {h}-{c} has duty {duty:.6g} below "
        f"the consistency minimum {minimum:.6g}"
    )


def _call_kernel(kernel: str, encoded: EncodedState, example_id: Union[int, str], debug: bool) -> Dict[str, Any]:
    _ensure_env_bin_on_path()
    module = _load_kernel(kernel)
    start = time.time()

    # Details are needed for regression verification, so ask kernels for debug
    # data when the caller requests debug.  Normal ALNS calls can stay compact.
    timeout_s = 0.0
    try:
        timeout_s = float(os.environ.get("LELMIN_HEN_KERNEL_TIMEOUT", "0") or 0.0)
    except Exception:
        timeout_s = 0.0
    old_handler = None
    timer_armed = False
    if timeout_s > 0.0 and hasattr(signal, "SIGALRM"):
        def _raise_timeout(_signum, _frame):
            raise TimeoutError(f"{kernel} timed out after {timeout_s:.3g}s")

        old_handler = signal.getsignal(signal.SIGALRM)
        signal.signal(signal.SIGALRM, _raise_timeout)
        signal.setitimer(signal.ITIMER_REAL, timeout_s)
        timer_armed = True
    try:
        result = module.evaluate_state(encoded, example_id, debug=debug)
    finally:
        if timer_armed:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
            signal.signal(signal.SIGALRM, old_handler)
    elapsed = time.time() - start
    if not isinstance(result, dict):
        return {
            "feasible": False,
            "tac": None,
            "reason": f"{kernel} returned non-dict result",
            "solver": kernel,
            "elapsed_s": elapsed,
        }

    result = dict(result)
    result["solver"] = kernel
    result["elapsed_s"] = elapsed
    return result


def _result_failure_class(result: Dict[str, Any]) -> str:
    explicit = result.get("failure_class")
    if explicit in {
        "physical_infeasible",
        "numerical_failure",
        "noncanonical_state",
    }:
        return str(explicit)
    reason = str(result.get("reason") or "").lower()
    physical_markers = (
        "does not cover",
        "nmin",
        "infeasible",
        "emat",
        "temperature below",
        "heat-balance bounds",
        "invalid lmtd",
        "negative heat",
    )
    return (
        "physical_infeasible"
        if any(marker in reason for marker in physical_markers)
        else "numerical_failure"
    )


def evaluate_state(
    encoded: EncodedState,
    example_id: Union[int, str] = 1,
    debug: bool = False,
    solvers: Optional[Iterable[str]] = None,
) -> Dict[str, Any]:
    """Solve a new HEN state with a unified standalone solver cascade."""
    attempts: List[Dict[str, Any]] = []
    screen: Optional[Dict[str, Any]] = None
    if os.environ.get("LELMIN_HEN_FAST_SCREEN", "1").lower() not in {"0", "false", "no"}:
        try:
            screen = _fast_structure_screen(encoded, example_id)
        except Exception as exc:
            screen = {
                "ok": False,
                "reason": f"fast structure screen exception: {exc}",
                "values": _state_values(encoded, example_id),
                "columns": state_template(example_id)["columns"],
            }
        if not screen.get("ok"):
            return {
                "feasible": False,
                "tac": None,
                "reason": screen.get("reason", "fast structure screen failed"),
                "failure_class": "physical_infeasible",
                "solver": None,
                "attempts": [
                    {
                        "solver": "fast_screen",
                        "feasible": False,
                        "reason": screen.get("reason", "fast structure screen failed"),
                    }
                ],
                "state_vector": screen.get("values"),
                "columns": screen.get("columns", state_template(example_id)["columns"]),
                "diagnostics": {"fast_screen": screen} if debug else None,
            }

    order = _solver_order(example_id, solvers=solvers, screen=screen)
    values = _state_values(encoded, example_id)
    canonical_state_vector: Optional[List[int]] = None

    for kernel in order:
        if kernel not in _KERNEL_MODULES:
            attempts.append(
                {
                    "solver": kernel,
                    "feasible": False,
                    "reason": "unknown solver kernel",
                    "failure_class": "numerical_failure",
                }
            )
            continue
        try:
            kernel_debug = bool(debug) or _strict_active_duty_enabled(example_id)
            result = _call_kernel(kernel, encoded, example_id, debug=kernel_debug)
        except Exception as exc:
            attempts.append(
                {
                    "solver": kernel,
                    "feasible": False,
                    "reason": f"exception: {exc}",
                    "failure_class": "numerical_failure",
                }
            )
            continue

        failure_class = None if result.get("feasible") else _result_failure_class(result)
        attempts.append(
            {
                "solver": kernel,
                "feasible": bool(result.get("feasible")),
                "tac": result.get("tac"),
                "reason": result.get("reason"),
                "failure_class": failure_class,
                "elapsed_s": result.get("elapsed_s"),
            }
        )
        if not result.get("feasible") or result.get("tac") is None:
            continue

        q, exchangers, stream_temp = _extract_details(result, kernel)
        structure = result.get("structure") or (screen or {}).get("structure") or {}
        consistency_reason = _active_duty_consistency_reason(example_id, structure, q)
        if consistency_reason:
            attempts[-1]["feasible"] = False
            attempts[-1]["reason"] = consistency_reason
            attempts[-1]["failure_class"] = "noncanonical_state"
            inactive_pairs = {
                pair for pair, _, _ in _inactive_active_duty_pairs(example_id, structure, q)
            }
            if values is not None and inactive_pairs:
                columns = list((screen or {}).get("columns") or state_template(example_id)["columns"])
                if len(columns) == len(values):
                    canonical_state_vector = [
                        0 if (str(pair[0]), str(pair[1])) in inactive_pairs else int(value)
                        for value, pair in zip(values, columns)
                    ]
            if canonical_state_vector is not None:
                return {
                    "feasible": False,
                    "tac": None,
                    "reason": consistency_reason,
                    "failure_class": "noncanonical_state",
                    "solver": kernel,
                    "attempts": attempts,
                    "structure": structure,
                    "state_vector": values,
                    "columns": result.get(
                        "columns",
                        state_template(example_id)["columns"],
                    ),
                    "canonical_state_vector": canonical_state_vector,
                    "q": q,
                    "stream_temp": stream_temp,
                    "exchangers": exchangers,
                }
            continue
        response = {
            "feasible": True,
            "tac": float(result["tac"]),
            "reason": None,
            "solver": kernel,
            "attempts": attempts,
            "structure": result.get("structure"),
            "state_vector": result.get("state_vector", values),
            "columns": result.get("columns", state_template(example_id)["columns"]),
            "q": q,
            "stream_temp": stream_temp,
            "exchangers": exchangers,
        }
        if debug:
            diagnostics = result.get("diagnostics")
            if isinstance(diagnostics, dict):
                diagnostics = dict(diagnostics)
                diagnostics["fast_screen"] = screen
                diagnostics["solver_order"] = order
            else:
                diagnostics = {"fast_screen": screen, "solver_order": order}
            response["diagnostics"] = diagnostics
        return response

    aggregate_failure = (
        "numerical_failure"
        if any(
            attempt.get("failure_class") == "numerical_failure"
            for attempt in attempts
        )
        else "physical_infeasible"
    )
    return {
        "feasible": False,
        "tac": None,
        "reason": "all solver kernels failed",
        "failure_class": aggregate_failure,
        "solver": None,
        "attempts": attempts,
        "state_vector": values,
        "columns": state_template(example_id)["columns"],
        "canonical_state_vector": canonical_state_vector,
        "diagnostics": {"fast_screen": screen, "solver_order": order} if debug else None,
    }


def state_vector_format(example_id: Union[int, str] = 1) -> Dict[str, Any]:
    tpl = state_template(example_id)
    max_stage = tpl["max_stage"]
    return {
        "columns": tpl["columns"],
        "length": tpl["length"],
        "value_range": f"0..{max_stage}",
        "description": "align each value with columns[i]; non-positive means unused",
    }


def model_info() -> Dict[str, Any]:
    return {
        "name": MODEL_NAME,
        "verification_model": False,
        "solve_arbitrary_state": True,
        "kernels": dict(_KERNEL_MODULES),
        "routing": "fast_serial for confirmed serial states; otherwise ISO/NISO NLP",
        "niso_cases": sorted(_niso_cases()),
    }


evaluate_encoded_structure = evaluate_state
