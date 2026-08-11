"""Optional GAMS/BARON backend for joint topology-stage repair.

The public repair family remains ``topology_stage``.  This module provides a
solver-backed variant that frees the score-selected affected subnetwork while
fixing all discrete decisions outside it.  Continuous heat loads and stream
temperatures are reoptimized jointly, and every decoded solution is checked by
the independent strict HEN verifier before it enters the normal LNS pool.
"""

from __future__ import annotations

import math
import os
import time
from typing import Any, Sequence

from ....problems.hen.kernels import standalone_tac_ISO_ipopt as _iso_kernel
from ....problems.hen.standalone_verify import verify_fixed_solution
from ....problems.hen.thermodynamics import lmtd_expression
from ....profiles import HENMatchSet
from ...common import state_key


SynheatNLP = _iso_kernel.SynheatNLP
_HAVE_PYOMO = _iso_kernel._HAVE_PYOMO
pyo = getattr(_iso_kernel, "pyo", None)


def _edge_kind(pair: tuple[str, str]) -> str:
    if pair[0] == "HU":
        return "hu"
    if pair[1] == "CU":
        return "cu"
    return "process"


def _float_env(name: str, default: float, lower: float, upper: float) -> float:
    try:
        value = float(os.environ.get(name, str(default)))
    except (TypeError, ValueError):
        value = default
    return max(lower, min(upper, value))


def _int_env(name: str, default: int, lower: int, upper: int) -> int:
    try:
        value = int(os.environ.get(name, str(default)))
    except (TypeError, ValueError):
        value = default
    return max(lower, min(upper, value))


def _select_affected_region(
    source: Sequence[int],
    dropped: Sequence[int],
    match_set: HENMatchSet,
    destroy_scores: Sequence[float],
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Grow a small connected stream region around the destroyed edges."""
    matches = match_set.matches
    hot = {
        str(matches[index][0])
        for index in dropped
        if 0 <= int(index) < len(matches) and matches[index][0] != "HU"
    }
    cold = {
        str(matches[index][1])
        for index in dropped
        if 0 <= int(index) < len(matches) and matches[index][1] != "CU"
    }
    process = [
        index for index, pair in enumerate(matches) if _edge_kind(pair) == "process"
    ]
    scores = [
        float(destroy_scores[index])
        if index < len(destroy_scores) and math.isfinite(float(destroy_scores[index]))
        else 0.0
        for index in range(len(matches))
    ]

    def priority(index: int) -> tuple[float, float, int]:
        pair = matches[index]
        connected = float(pair[0] in hot) + float(pair[1] in cold)
        active = float(int(source[index]) > 0)
        q_proxy = float(match_set.qs[index]) if index < len(match_set.qs) else 0.0
        return connected + 0.35 * active + 0.15 * scores[index], q_proxy, -index

    # A destroyed utility edge identifies only one process stream.  Add its
    # strongest thermally valid process partner before growing the rectangle.
    if not hot and cold:
        candidates = [index for index in process if matches[index][1] in cold]
        if candidates:
            hot.add(str(matches[max(candidates, key=priority)][0]))
    if not cold and hot:
        candidates = [index for index in process if matches[index][0] in hot]
        if candidates:
            cold.add(str(matches[max(candidates, key=priority)][1]))
    if not hot or not cold:
        candidates = sorted(process, key=priority, reverse=True)
        if candidates:
            seed = matches[candidates[0]]
            hot.add(str(seed[0]))
            cold.add(str(seed[1]))

    large = len(matches) >= 250
    target_hot = _int_env("LELMIN_HEN_BARON_REGION_HOT", 3 if large else 2, 1, 4)
    target_cold = _int_env("LELMIN_HEN_BARON_REGION_COLD", 2 if large else 2, 1, 4)
    ordered = sorted(process, key=priority, reverse=True)
    while len(hot) < target_hot or len(cold) < target_cold:
        changed = False
        for index in ordered:
            edge_hot, edge_cold = (str(value) for value in matches[index])
            if edge_cold in cold and edge_hot not in hot and len(hot) < target_hot:
                hot.add(edge_hot)
                changed = True
            if edge_hot in hot and edge_cold not in cold and len(cold) < target_cold:
                cold.add(edge_cold)
                changed = True
            if len(hot) >= target_hot and len(cold) >= target_cold:
                break
        if not changed:
            break
    return tuple(sorted(hot)), tuple(sorted(cold))


def _configure_finite_bounds(model: Any, kernel: SynheatNLP) -> None:
    for hot in kernel.idx_i:
        hot_load = float(kernel.fh[hot] * (kernel.thin[hot] - kernel.thout[hot]))
        model.qc[hot].setub(max(0.0, hot_load))
        model.dtcu[hot].setub(
            float(kernel.EMAT)
            + max(
                abs(float(kernel.thin[hot]) - float(kernel.tcuout)),
                abs(float(kernel.thout[hot]) - float(kernel.tcuin)),
            )
        )
        for cold in kernel.idx_j:
            cold_load = float(kernel.fc[cold] * (kernel.tcout[cold] - kernel.tcin[cold]))
            gamma = float(kernel.EMAT) + max(
                abs(float(kernel.tcin[cold]) - float(kernel.thin[hot])),
                abs(float(kernel.tcin[cold]) - float(kernel.thout[hot])),
                abs(float(kernel.tcout[cold]) - float(kernel.thin[hot])),
                abs(float(kernel.tcout[cold]) - float(kernel.thout[hot])),
            )
            for stage in range(1, kernel.Stage_Num + 1):
                model.q[hot, cold, stage].setub(max(0.0, min(hot_load, cold_load)))
            for boundary in range(1, kernel.Stage_Num + 2):
                model.dt[hot, cold, boundary].setub(gamma)
    for cold in kernel.idx_j:
        cold_load = float(kernel.fc[cold] * (kernel.tcout[cold] - kernel.tcin[cold]))
        model.qh[cold].setub(max(0.0, cold_load))
        model.dthu[cold].setub(
            float(kernel.EMAT)
            + max(
                abs(float(kernel.thuin) - float(kernel.tcout[cold])),
                abs(float(kernel.thuout) - float(kernel.tcin[cold])),
            )
        )


def _configure_discrete_neighborhood(
    model: Any,
    kernel: SynheatNLP,
    source: Sequence[int],
    match_set: HENMatchSet,
    dropped: Sequence[int],
    affected_hot: Sequence[str],
    affected_cold: Sequence[str],
) -> dict[str, Any]:
    matches = match_set.matches
    index_by_pair = {tuple(pair): index for index, pair in enumerate(matches)}
    dropped_pairs = {
        tuple(matches[index]) for index in dropped if 0 <= int(index) < len(matches)
    }
    valid_pairs = set(index_by_pair)
    local_process = {
        (hot, cold)
        for hot in affected_hot
        for cold in affected_cold
        if (hot, cold) in valid_pairs
    }
    model.one_stage_per_match = pyo.Constraint(
        kernel.idx_i,
        kernel.idx_j,
        rule=lambda m, hot, cold: sum(
            m.z[hot, cold, stage] for stage in range(1, kernel.Stage_Num + 1)
        )
        <= 1,
    )
    free_binary_count = 0
    for hot in kernel.idx_i:
        for cold in kernel.idx_j:
            pair = (str(hot), str(cold))
            source_stage = int(source[index_by_pair[pair]]) if pair in index_by_pair else 0
            for stage in range(1, kernel.Stage_Num + 1):
                variable = model.z[hot, cold, stage]
                value = float(stage == source_stage)
                variable.set_value(value)
                if pair not in valid_pairs or pair in dropped_pairs:
                    variable.fix(0.0)
                elif pair in local_process:
                    variable.unfix()
                    free_binary_count += 1
                else:
                    variable.fix(value)
            model.zt[hot, cold].fix(float(source_stage > 0 and pair not in dropped_pairs))

    for hot in kernel.idx_i:
        pair = (str(hot), "CU")
        active = pair in index_by_pair and int(source[index_by_pair[pair]]) > 0
        model.zcu[hot].set_value(float(active))
        if pair not in valid_pairs or pair in dropped_pairs:
            model.zcu[hot].fix(0.0)
        elif str(hot) in affected_hot:
            model.zcu[hot].unfix()
            free_binary_count += 1
        else:
            model.zcu[hot].fix(float(active))
    for cold in kernel.idx_j:
        pair = ("HU", str(cold))
        active = pair in index_by_pair and int(source[index_by_pair[pair]]) > 0
        model.zhu[cold].set_value(float(active))
        if pair not in valid_pairs or pair in dropped_pairs:
            model.zhu[cold].fix(0.0)
        elif str(cold) in affected_cold:
            model.zhu[cold].unfix()
            free_binary_count += 1
        else:
            model.zhu[cold].fix(float(active))
    return {
        "affected_hot": list(affected_hot),
        "affected_cold": list(affected_cold),
        "dropped_pairs": [list(pair) for pair in sorted(dropped_pairs)],
        "free_binary_count": int(free_binary_count),
    }


def _replace_objective(model: Any, kernel: SynheatNLP, valid_pairs: set[tuple[str, str]]) -> None:
    model.obj.deactivate()
    epsilon = 1e-6

    def area_cost(area: Any, coefficient: float) -> Any:
        return float(coefficient) * (
            (area + epsilon) ** float(kernel.aexp) - epsilon ** float(kernel.aexp)
        )

    process_cost = 0.0
    for hot in kernel.idx_i:
        for cold in kernel.idx_j:
            if (str(hot), str(cold)) not in valid_pairs:
                continue
            resistance = 1.0 / float(kernel.hh[hot]) + 1.0 / float(kernel.hc[cold])
            for stage in range(1, kernel.Stage_Num + 1):
                delta = lmtd_expression(
                    model.dt[hot, cold, stage],
                    model.dt[hot, cold, stage + 1],
                    pyo,
                )
                process_cost += area_cost(
                    resistance * model.q[hot, cold, stage] / delta,
                    kernel.acoeff,
                )
    hu_cost = 0.0
    for cold in kernel.idx_j:
        if ("HU", str(cold)) not in valid_pairs:
            continue
        resistance = 1.0 / float(kernel.hhu) + 1.0 / float(kernel.hc[cold])
        delta = lmtd_expression(
            float(kernel.thuin) - float(kernel.tcout[cold]),
            model.dthu[cold],
            pyo,
        )
        hu_cost += area_cost(resistance * model.qh[cold] / delta, kernel.hucoeff)
    cu_cost = 0.0
    for hot in kernel.idx_i:
        if (str(hot), "CU") not in valid_pairs:
            continue
        resistance = 1.0 / float(kernel.hh[hot]) + 1.0 / float(kernel.hcu)
        delta = lmtd_expression(
            model.dtcu[hot],
            float(kernel.thout[hot]) - float(kernel.tcuin),
            pyo,
        )
        cu_cost += area_cost(resistance * model.qc[hot] / delta, kernel.cucoeff)
    utility_cost = sum(float(kernel.hucost) * model.qh[cold] for cold in kernel.idx_j)
    utility_cost += sum(float(kernel.cucost) * model.qc[hot] for hot in kernel.idx_i)
    fixed_cost = float(kernel.unitc) * (
        sum(
            model.z[hot, cold, stage]
            for hot in kernel.idx_i
            for cold in kernel.idx_j
            for stage in range(1, kernel.Stage_Num + 1)
            if (str(hot), str(cold)) in valid_pairs
        )
        + sum(model.zhu[cold] for cold in kernel.idx_j if ("HU", str(cold)) in valid_pairs)
        + sum(model.zcu[hot] for hot in kernel.idx_i if (str(hot), "CU") in valid_pairs)
    )
    model.baron_tac = pyo.Objective(
        expr=fixed_cost + utility_cost + process_cost + hu_cost + cu_cost,
        sense=pyo.minimize,
    )


def _initialize_heat_loads(
    model: Any,
    kernel: SynheatNLP,
    source: Sequence[int],
    match_set: HENMatchSet,
    actual_q: Sequence[float],
) -> None:
    for index, ((hot, cold), stage) in enumerate(zip(match_set.matches, source)):
        duty = max(0.0, float(actual_q[index])) if index < len(actual_q) else 0.0
        if hot == "HU":
            model.qh[cold].set_value(duty)
        elif cold == "CU":
            model.qc[hot].set_value(duty)
        elif int(stage) > 0:
            model.q[hot, cold, int(stage)].set_value(duty)


def _decode_solution(
    model: Any,
    kernel: SynheatNLP,
    match_set: HENMatchSet,
    tolerance: float,
) -> tuple[list[int], list[dict[str, Any]], dict[str, Any]]:
    state = [0] * len(match_set.matches)
    q_rows: list[dict[str, Any]] = []
    diagnostics: dict[str, Any] = {"fractional": [], "multiple_stages": []}
    for index, (hot, cold) in enumerate(match_set.matches):
        if hot == "HU":
            duty = max(0.0, float(pyo.value(model.qh[cold])))
            binary = float(pyo.value(model.zhu[cold]))
            if duty > tolerance and binary > 0.5:
                state[index] = 1
                q_rows.append({"hot": hot, "cold": cold, "q": duty})
            if 1e-5 < binary < 1.0 - 1e-5:
                diagnostics["fractional"].append([hot, cold, binary])
            continue
        if cold == "CU":
            duty = max(0.0, float(pyo.value(model.qc[hot])))
            binary = float(pyo.value(model.zcu[hot]))
            if duty > tolerance and binary > 0.5:
                state[index] = match_set.max_stage
                q_rows.append({"hot": hot, "cold": cold, "q": duty})
            if 1e-5 < binary < 1.0 - 1e-5:
                diagnostics["fractional"].append([hot, cold, binary])
            continue
        stages = [
            (
                stage,
                float(pyo.value(model.z[hot, cold, stage])),
                max(0.0, float(pyo.value(model.q[hot, cold, stage]))),
            )
            for stage in range(1, kernel.Stage_Num + 1)
        ]
        active = [row for row in stages if row[1] > 0.5 and row[2] > tolerance]
        if len(active) > 1:
            diagnostics["multiple_stages"].append([hot, cold, active])
        fractional = [row for row in stages if 1e-5 < row[1] < 1.0 - 1e-5]
        if fractional:
            diagnostics["fractional"].append([hot, cold, fractional])
        if active:
            selected = max(active, key=lambda row: (row[2], row[1], -row[0]))
            state[index] = int(selected[0])
            q_rows.append({"hot": hot, "cold": cold, "q": sum(row[2] for row in stages)})
    return state, q_rows, diagnostics


def build_baron_topology_stage_candidates(
    case: str,
    data: tuple[Any, ...],
    state: list[int],
    match_set: HENMatchSet,
    *,
    strategy: Any = None,
    destroy_context: dict[str, Any] | None = None,
    exploration_history: dict[str, Any] | None = None,
    restart_counter: dict[str, int] | None = None,
    limit: int = 1,
) -> list[dict[str, Any]]:
    """Generate one strict candidate with a restricted GAMS/BARON MINLP."""
    context = destroy_context if isinstance(destroy_context, dict) else {}
    report: dict[str, Any] = {
        "backend": "GAMS/BARON",
        "available": bool(_HAVE_PYOMO),
        "strict_feasible": False,
    }
    context["baron_repair"] = report
    if not _HAVE_PYOMO:
        report["error"] = "Pyomo is unavailable"
        return []

    source = [int(value) for value in context.get("source_state", state)]
    dropped = [
        int(index)
        for index in context.get("dropped", [])
        if 0 <= int(index) < len(source) and int(source[int(index)]) > 0
    ]
    if not dropped:
        report["error"] = "destroy selected no active edge"
        return []
    solver_context = (
        exploration_history.get("_solver_context")
        if isinstance(exploration_history, dict)
        else None
    )
    actual_q = (
        list(solver_context.get("actual_q", []))
        if isinstance(solver_context, dict)
        else []
    )
    destroy_scores = list(context.get("destroy_scores", []))
    affected_hot, affected_cold = _select_affected_region(
        source,
        dropped,
        match_set,
        destroy_scores,
    )
    report.update(
        {
            "affected_hot": list(affected_hot),
            "affected_cold": list(affected_cold),
            "dropped": dropped,
        }
    )

    started = time.time()
    try:
        kernel = SynheatNLP(data)
        source_struct = {
            tuple(pair): int(stage)
            for pair, stage in zip(match_set.matches, source)
            if int(stage) > 0
        }
        model = kernel._build_model(source_struct)
        _configure_finite_bounds(model, kernel)
        neighborhood = _configure_discrete_neighborhood(
            model,
            kernel,
            source,
            match_set,
            dropped,
            affected_hot,
            affected_cold,
        )
        _replace_objective(model, kernel, set(tuple(pair) for pair in match_set.matches))
        _initialize_heat_loads(model, kernel, source, match_set, actual_q)

        gams_root = os.environ.get("LELMIN_HEN_GAMS_ROOT", "").strip()
        if gams_root:
            os.environ["PATH"] = f"{gams_root}:{os.environ.get('PATH', '')}"
        solver = pyo.SolverFactory("gams")
        if solver is None or not solver.available(False):
            raise RuntimeError("GAMS shell is unavailable")
        time_limit = _float_env("LELMIN_HEN_BARON_TIME_LIMIT", 20.0, 1.0, 300.0)
        relative_gap = _float_env("LELMIN_HEN_BARON_RELATIVE_GAP", 0.02, 0.0, 0.5)
        solver.options["solver"] = "baron"
        solver.options["add_options"] = [
            f"option reslim={max(1, int(time_limit))};",
            f"option optcr={relative_gap:.8g};",
            "option limrow=0;",
            "option limcol=0;",
            "option solprint=off;",
        ]
        solve_started = time.time()
        results = solver.solve(model, tee=False)
        report["solve_elapsed_s"] = time.time() - solve_started
        report["solver_status"] = str(getattr(results.solver, "status", None))
        report["termination"] = str(
            getattr(results.solver, "termination_condition", None)
        )
        tolerance = _float_env("LELMIN_HEN_BARON_Q_TOLERANCE", 1e-5, 1e-9, 1.0)
        candidate, q_rows, decoding = _decode_solution(
            model,
            kernel,
            match_set,
            tolerance,
        )
        strict = verify_fixed_solution(case, state=candidate, q=q_rows)
        clean = not decoding["fractional"] and not decoding["multiple_stages"]
        strict_feasible = bool(
            clean and strict.get("feasible") and strict.get("tac") is not None
        )
        report.update(
            {
                "strict_feasible": strict_feasible,
                "strict_tac": float(strict["tac"]) if strict_feasible else None,
                "decoding": decoding,
                "neighborhood": neighborhood,
            }
        )
        if not strict_feasible or state_key(candidate) == state_key(source):
            return []
        removed = [
            index
            for index, (before, after) in enumerate(zip(source, candidate))
            if int(before) > 0 and int(after) <= 0
        ]
        added = [
            index
            for index, (before, after) in enumerate(zip(source, candidate))
            if int(before) <= 0 and int(after) > 0
        ]
        stage_changed = [
            index
            for index, (before, after) in enumerate(zip(source, candidate))
            if int(before) > 0 and int(after) > 0 and int(before) != int(after)
        ]
        return [
            {
                "state": candidate,
                "state_key": list(state_key(candidate)),
                "label": "topology_stage:baron",
                "family": "topology_stage",
                "variant": "baron_restricted_minlp",
                "physical_feasibility_score": 1.0,
                "transition_score": float(context.get("destroy_k", len(dropped))),
                "physical_transition": {
                    "removed_edges": removed,
                    "added_edges": added,
                    "stage_changed_edges": stage_changed,
                    "affected_hot": list(affected_hot),
                    "affected_cold": list(affected_cold),
                    "backend": "GAMS/BARON",
                    "strict_tac": float(strict["tac"]),
                },
            }
        ]
    except Exception as exc:
        report["error"] = repr(exc)
        return []
    finally:
        report["elapsed_s"] = time.time() - started


__all__ = ("build_baron_topology_stage_candidates",)
