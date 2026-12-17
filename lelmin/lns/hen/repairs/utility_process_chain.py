"""Strict multi-match utility-to-process repair for the isolated HEN lab.

The repair converts residual hot- and cold-utility duties into a sparse group
of process matches.  It uses only the incumbent physical snapshot and public
instance data.  Every returned candidate carries a complete fixed-q solution
that has passed the independent strict-LMTD verifier.
"""

from __future__ import annotations

import itertools
import math
import os
import time
from collections import defaultdict
from typing import Any, Sequence

import numpy as np
from lelmin.scipy_highs import linprog

from ....problems.hen.standalone_verify import verify_fixed_solution
from ....profiles import HENMatchSet
from ...common import finite_scores, state_key
from ..physics import _stream_duties, _thermal_edge_profiles


EPS = 1e-7


def _int_env(name: str, default: int, lower: int, upper: int) -> int:
    try:
        value = int(os.environ.get(name, str(default)))
    except (TypeError, ValueError):
        value = default
    return max(lower, min(upper, value))


def _float_env(name: str, default: float, lower: float, upper: float) -> float:
    try:
        value = float(os.environ.get(name, str(default)))
    except (TypeError, ValueError):
        value = default
    return max(lower, min(upper, value))


def _kind(pair: tuple[str, str]) -> str:
    if pair[0] == "HU":
        return "hu"
    if pair[1] == "CU":
        return "cu"
    return "process"


def _q_rows(values: dict[tuple[str, str], float]) -> list[dict[str, Any]]:
    return [
        {"hot": hot, "cold": cold, "q": float(value)}
        for (hot, cold), value in sorted(values.items())
        if float(value) > EPS
    ]


def _stage_conflicts(
    state: Sequence[int],
    matches: Sequence[tuple[str, str]],
) -> int:
    counts: defaultdict[tuple[str, int], int] = defaultdict(int)
    for stage_raw, (hot, cold) in zip(state, matches):
        stage = int(stage_raw)
        if stage <= 0:
            continue
        if hot != "HU":
            counts[(f"h:{hot}", stage)] += 1
        if cold != "CU":
            counts[(f"c:{cold}", stage)] += 1
    return sum(max(0, count - 1) for count in counts.values())


def _source_snapshot(
    source: Sequence[int],
    exploration_history: dict[str, Any] | None,
    matches: Sequence[tuple[str, str]],
) -> tuple[list[float], dict[tuple[str, str], float]] | None:
    solver_context = (
        exploration_history.get("_solver_context")
        if isinstance(exploration_history, dict)
        else None
    )
    if not isinstance(solver_context, dict):
        return None
    actual_q = finite_scores(
        solver_context.get("actual_q"),
        len(source),
        default=0.0,
    )
    values = {
        (str(matches[index][0]), str(matches[index][1])): float(actual_q[index])
        for index, stage in enumerate(source)
        if int(stage) > 0 and float(actual_q[index]) > EPS
    }
    if not values:
        return None
    return actual_q, values


def _candidate_process_edges(
    source: Sequence[int],
    source_q: dict[tuple[str, str], float],
    matches: Sequence[tuple[str, str]],
    profiles: Sequence[dict[str, Any]],
    destroy_context: dict[str, Any],
    data: tuple[Any, ...],
) -> list[dict[str, Any]]:
    hot_supply = {
        hot: float(value)
        for (hot, cold), value in source_q.items()
        if hot != "HU" and cold == "CU" and float(value) > EPS
    }
    cold_demand = {
        cold: float(value)
        for (hot, cold), value in source_q.items()
        if hot == "HU" and cold != "CU" and float(value) > EPS
    }
    if not hot_supply or not cold_demand:
        return []

    dropped = {
        int(index)
        for index in destroy_context.get("dropped", [])
        if 0 <= int(index) < len(matches)
    }
    anchor_hot = {
        str(matches[index][0])
        for index in dropped
        if str(matches[index][0]) != "HU"
    }
    anchor_cold = {
        str(matches[index][1])
        for index in dropped
        if str(matches[index][1]) != "CU"
    }
    utility_saving = max(1.0, abs(float(data[8])) + abs(float(data[13])))
    rows: list[dict[str, Any]] = []
    for index, pair_raw in enumerate(matches):
        hot, cold = str(pair_raw[0]), str(pair_raw[1])
        if hot == "HU" or cold == "CU" or int(source[index]) > 0:
            continue
        supply = float(hot_supply.get(hot, 0.0))
        demand = float(cold_demand.get(cold, 0.0))
        if supply <= EPS or demand <= EPS:
            continue
        profile = profiles[index]
        capacity = min(
            supply,
            demand,
            max(0.0, float(profile.get("best_q_upper", 0.0))),
        )
        if capacity <= max(EPS, 1e-5 * min(supply, demand)):
            continue
        margin = float(profile.get("best_margin", 0.0))
        overlap = float(profile.get("best_overlap", 0.0))
        emat = max(1.0, abs(float(data[21])))
        temperature_health = 0.5 + 0.5 * math.tanh(margin / max(5.0, emat))
        anchor = int(hot in anchor_hot) + int(cold in anchor_cold)
        balance = 1.0 - abs(supply - demand) / max(supply + demand, EPS)
        score = (
            utility_saving * capacity * (0.70 + 0.30 * temperature_health)
            + 0.08 * utility_saving * capacity * max(0.0, balance)
            + 0.015 * utility_saving * min(capacity, max(0.0, overlap))
            + float(anchor) * utility_saving * capacity * 0.12
        )
        rows.append(
            {
                "index": int(index),
                "hot": hot,
                "cold": cold,
                "supply": supply,
                "demand": demand,
                "capacity": capacity,
                "margin": margin,
                "temperature_health": temperature_health,
                "anchor": anchor,
                "score": score,
            }
        )
    return sorted(
        rows,
        key=lambda row: (
            -int(row["anchor"]),
            -float(row["score"]),
            -float(row["capacity"]),
            int(row["index"]),
        ),
    )


def _topology_proposals(
    edges: Sequence[dict[str, Any]],
    max_topologies: int,
) -> list[tuple[int, ...]]:
    """Build sparse, stream-covering process-edge groups."""
    if not edges:
        return []
    pool = list(edges[: min(len(edges), 36)])
    by_index = {int(row["index"]): row for row in pool}
    proposals: set[tuple[int, ...]] = set()

    # Singles preserve the direct utility bridge as a fallback lane.
    for row in pool[:8]:
        proposals.add((int(row["index"]),))

    def extend(seed_offset: int, size: int, mode: int) -> tuple[int, ...]:
        selected = [pool[seed_offset]]
        while len(selected) < size:
            used = {int(row["index"]) for row in selected}
            hot = {str(row["hot"]) for row in selected}
            cold = {str(row["cold"]) for row in selected}
            candidates = [row for row in pool if int(row["index"]) not in used]
            if not candidates:
                break

            def key(row: dict[str, Any]) -> tuple[float, ...]:
                shared = int(str(row["hot"]) in hot) + int(str(row["cold"]) in cold)
                new_stream = int(str(row["hot"]) not in hot) + int(str(row["cold"]) not in cold)
                # Alternate connected-chain and broad-coverage lanes.
                structural = (2.0 * shared + new_stream) if mode % 2 == 0 else (2.0 * new_stream + shared)
                disjoint_bonus = int(
                    str(row["hot"]) not in hot and str(row["cold"]) not in cold
                )
                return (
                    structural,
                    float(disjoint_bonus if mode >= 2 else shared),
                    float(row["score"]),
                    float(row["capacity"]),
                    -float(row["index"]),
                )

            selected.append(max(candidates, key=key))
        return tuple(sorted(int(row["index"]) for row in selected))

    seed_count = min(12, len(pool))
    for size in (2, 3, 4):
        for seed_offset in range(seed_count):
            for mode in range(4):
                proposal = extend(seed_offset, size, mode)
                if len(proposal) == size:
                    proposals.add(proposal)

    def proposal_key(proposal: tuple[int, ...]) -> tuple[Any, ...]:
        rows = [by_index[index] for index in proposal]
        hot = {str(row["hot"]) for row in rows}
        cold = {str(row["cold"]) for row in rows}
        capacity = sum(float(row["capacity"]) for row in rows)
        score = sum(float(row["score"]) for row in rows)
        anchors = sum(int(row["anchor"]) for row in rows)
        return (-anchors, -len(hot), -len(cold), -capacity, -score, proposal)

    ordered = sorted(proposals, key=proposal_key)
    selected: list[tuple[int, ...]] = []
    quota = {
        1: max(4, int(max_topologies) // 5),
        2: max(4, int(max_topologies) // 3),
        3: max(4, int(max_topologies) // 3),
        4: max(4, int(max_topologies) // 5),
    }
    for size in (1, 2, 3, 4):
        selected.extend(
            proposal
            for proposal in ordered
            if len(proposal) == size
        )
        selected = selected[: sum(quota[value] for value in range(1, size + 1))]
    if len(selected) < int(max_topologies):
        selected_set = set(selected)
        selected.extend(
            proposal for proposal in ordered if proposal not in selected_set
        )
    return selected[: max(1, int(max_topologies))]


def _stage_layouts(
    source: Sequence[int],
    topology: Sequence[int],
    matches: Sequence[tuple[str, str]],
    profiles: Sequence[dict[str, Any]],
    max_stage: int,
    width: int,
) -> list[dict[int, int]]:
    beam: list[tuple[dict[int, int], float]] = [({}, 0.0)]
    for index in topology:
        profile = profiles[index]
        stage_options = sorted(
            range(1, int(max_stage) + 1),
            key=lambda stage: (
                -float((profile.get("stage_q_upper") or {}).get(stage, 0.0)),
                -float((profile.get("stage_margin") or {}).get(stage, -1e12)),
                abs(stage - int(profile.get("best_stage", 1))),
                stage,
            ),
        )[: min(5, int(max_stage))]
        children: list[tuple[dict[int, int], float]] = []
        for layout, _ in beam:
            for stage in stage_options:
                next_layout = dict(layout)
                next_layout[int(index)] = int(stage)
                local = [int(value) for value in source]
                for edge, edge_stage in next_layout.items():
                    local[edge] = edge_stage
                margin = float(
                    (profile.get("stage_margin") or {}).get(stage, -1e6)
                )
                capacity = float(
                    (profile.get("stage_q_upper") or {}).get(stage, 0.0)
                )
                merit = (
                    3.0 * float(_stage_conflicts(local, matches))
                    - 0.002 * max(0.0, margin)
                    - 1e-8 * max(0.0, capacity)
                )
                children.append((next_layout, merit))
        beam = sorted(
            children,
            key=lambda row: (
                row[1],
                tuple(row[0].get(index, 0) for index in topology),
            ),
        )[: max(1, int(width))]
    return [layout for layout, _ in beam]


def _solve_flow(
    topology: Sequence[int],
    layout: dict[int, int],
    edges_by_index: dict[int, dict[str, Any]],
    profiles: Sequence[dict[str, Any]],
    source_q: dict[tuple[str, str], float],
    fraction: float,
    utility_saving: float,
) -> dict[int, float] | None:
    indices = [int(index) for index in topology]
    hot = sorted({str(edges_by_index[index]["hot"]) for index in indices})
    cold = sorted({str(edges_by_index[index]["cold"]) for index in indices})
    objective = []
    bounds: list[tuple[float, float]] = []
    for index in indices:
        row = edges_by_index[index]
        stage = int(layout[index])
        # The static stage-capacity proxy is intentionally not a hard bound.
        # It is computed before the neighboring duties are redistributed and
        # can be too conservative. The strict verifier remains authoritative.
        upper = min(
            float(row["supply"]),
            float(row["demand"]),
        ) * float(fraction)
        if upper <= EPS:
            return None
        lower_fraction = 0.06 if len(indices) >= 3 else 0.10
        lower = max(EPS, lower_fraction * upper)
        margin_health = float(row["temperature_health"])
        objective.append(
            -utility_saving * (0.85 + 0.15 * margin_health)
            - 1e-8 * float(row["score"])
        )
        bounds.append((lower, upper))

    a_ub: list[list[float]] = []
    b_ub: list[float] = []
    for stream in hot:
        a_ub.append(
            [
                1.0 if str(edges_by_index[index]["hot"]) == stream else 0.0
                for index in indices
            ]
        )
        b_ub.append(float(source_q.get((stream, "CU"), 0.0)))
    for stream in cold:
        a_ub.append(
            [
                1.0 if str(edges_by_index[index]["cold"]) == stream else 0.0
                for index in indices
            ]
        )
        b_ub.append(float(source_q.get(("HU", stream), 0.0)))
    solved = linprog(
        np.asarray(objective, dtype=float),
        A_ub=np.asarray(a_ub, dtype=float),
        b_ub=np.asarray(b_ub, dtype=float),
        bounds=bounds,
        method="highs",
        options={"time_limit": 0.35},
    )
    if not bool(solved.success) or solved.x is None:
        return None
    return {
        index: max(0.0, float(value))
        for index, value in zip(indices, solved.x)
        if float(value) > EPS
    }


def _candidate_from_flow(
    case: str,
    source: Sequence[int],
    source_q: dict[tuple[str, str], float],
    matches: Sequence[tuple[str, str]],
    topology: Sequence[int],
    layout: dict[int, int],
    flow: dict[int, float],
) -> tuple[list[int], dict[str, Any], dict[str, Any]] | None:
    values = dict(source_q)
    hot_transfer: defaultdict[str, float] = defaultdict(float)
    cold_transfer: defaultdict[str, float] = defaultdict(float)
    for index, amount in flow.items():
        hot, cold = str(matches[index][0]), str(matches[index][1])
        values[(hot, cold)] = float(values.get((hot, cold), 0.0)) + float(amount)
        hot_transfer[hot] += float(amount)
        cold_transfer[cold] += float(amount)
    for hot, amount in hot_transfer.items():
        pair = (hot, "CU")
        residual = float(values.get(pair, 0.0)) - amount
        if residual < -1e-5:
            return None
        if residual <= max(EPS, 1e-7 * max(1.0, amount)):
            values.pop(pair, None)
        else:
            values[pair] = residual
    for cold, amount in cold_transfer.items():
        pair = ("HU", cold)
        residual = float(values.get(pair, 0.0)) - amount
        if residual < -1e-5:
            return None
        if residual <= max(EPS, 1e-7 * max(1.0, amount)):
            values.pop(pair, None)
        else:
            values[pair] = residual

    candidate = [int(value) for value in source]
    pair_index = {tuple(map(str, pair)): index for index, pair in enumerate(matches)}
    for pair, index in pair_index.items():
        q_value = float(values.get(pair, 0.0))
        if q_value <= EPS:
            candidate[index] = 0
        elif index in flow:
            candidate[index] = int(layout[index])
    if state_key(candidate) == state_key(source):
        return None
    structure = {pair: k for pair, k in zip(matches, candidate) if k > 0}
    verified = verify_fixed_solution(case, structure=structure, q=_q_rows(values),
                                     allocate_branches=True, emat_tol=1e-7)
    if not verified.get("feasible") or verified.get("tac") is None:
        return None
    verified = dict(verified)
    verified["solver"] = "strict_multimatch_utility_process_lp"
    return candidate, verified, values


def build_utility_process_chain_candidates(
    case: str,
    data: tuple[Any, ...],
    state: list[int],
    match_set: HENMatchSet,
    *,
    strategy: Any = None,
    destroy_context: dict[str, Any] | None = None,
    exploration_history: dict[str, Any] | None = None,
    restart_counter: dict[str, int] | None = None,
    limit: int = 48,
) -> list[dict[str, Any]]:
    """Generate strict multi-match utility-to-process conversion moves."""
    del strategy, restart_counter
    context = destroy_context if isinstance(destroy_context, dict) else {}
    source = [int(value) for value in context.get("source_state", state)]
    matches = [(str(hot), str(cold)) for hot, cold in match_set.matches]
    report: dict[str, Any] = {
        "builder": "strict_multimatch_utility_process_lp",
        "strict_feasible": 0,
        "lp_feasible": 0,
        "attempts": 0,
    }
    context["utility_process_chain"] = report
    snapshot = _source_snapshot(source, exploration_history, matches)
    if snapshot is None:
        report["reason"] = "missing_incumbent_q_snapshot"
        return []
    _actual_q, source_q = snapshot
    profiles = _thermal_edge_profiles(data, match_set)
    edges = _candidate_process_edges(
        source,
        source_q,
        matches,
        profiles,
        context,
        data,
    )
    if not edges:
        report["reason"] = "no_utility_anchored_process_edge"
        return []
    edges_by_index = {int(row["index"]): row for row in edges}
    max_topologies = _int_env("LELMIN_HEN_UPCHAIN_TOPOLOGIES", 48, 4, 160)
    stage_width = _int_env("LELMIN_HEN_UPCHAIN_STAGE_WIDTH", 16, 2, 64)
    strict_limit = _int_env("LELMIN_HEN_UPCHAIN_STRICT_LIMIT", 320, 16, 1200)
    time_budget = _float_env("LELMIN_HEN_UPCHAIN_TIME_SEC", 6.0, 0.5, 60.0)
    deadline = time.monotonic() + time_budget
    topologies = _topology_proposals(edges, max_topologies)
    utility_saving = max(1.0, abs(float(data[8])) + abs(float(data[13])))
    accepted: dict[tuple[int, ...], dict[str, Any]] = {}
    source_tac = None
    reference = (
        exploration_history.get("_reference")
        if isinstance(exploration_history, dict)
        else None
    )
    if isinstance(reference, dict) and reference.get("tac") is not None:
        source_tac = float(reference["tac"])

    for topology_rank, topology in enumerate(topologies, 1):
        if time.monotonic() >= deadline or report["attempts"] >= strict_limit:
            break
        layouts = _stage_layouts(
            source,
            topology,
            matches,
            profiles,
            match_set.max_stage,
            stage_width,
        )
        for fraction in (0.35, 0.65, 1.0):
            for layout_rank, layout in enumerate(layouts, 1):
                if time.monotonic() >= deadline or report["attempts"] >= strict_limit:
                    break
                try:
                    flow = _solve_flow(
                        topology,
                        layout,
                        edges_by_index,
                        profiles,
                        source_q,
                        fraction,
                        utility_saving,
                    )
                except Exception:
                    continue
                if not flow or len(flow) != len(topology):
                    continue
                report["lp_feasible"] += 1
                report["attempts"] += 1
                try:
                    built = _candidate_from_flow(
                        case,
                        source,
                        source_q,
                        matches,
                        topology,
                        layout,
                        flow,
                    )
                except Exception:
                    continue
                if built is None:
                    continue
                candidate, verified, values = built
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
                utility_removed = [
                    index
                    for index in removed
                    if _kind(matches[index]) != "process"
                ]
                max_active_growth = _int_env(
                    "LELMIN_HEN_UPCHAIN_MAX_ACTIVE_GROWTH", 1, 0, 4
                )
                if (
                    not utility_removed
                    or len(added) - len(removed) > max_active_growth
                ):
                    continue
                report["strict_feasible"] += 1
                process_heat = sum(float(value) for value in flow.values())
                utility_before = sum(
                    float(value)
                    for pair, value in source_q.items()
                    if _kind(pair) != "process"
                )
                utility_after = sum(
                    float(value)
                    for pair, value in values.items()
                    if _kind(pair) != "process"
                )
                tac = float(verified["tac"])
                row = {
                    "state": candidate,
                    "state_key": list(state_key(candidate)),
                    "label": (
                        "fixed_q_compression_multimatch:"
                        f"{len(removed)}x{len(added)}:rank{topology_rank}"
                    ),
                    "family": "reroute_compression",
                    "variant": "upchain_strict_lp",
                    "physical_feasibility_score": 1.0,
                    "transition_score": process_heat * utility_saving,
                    "fixed_q_feasible": True,
                    "fixed_q_tac": tac,
                    "fixed_q_improvement": (
                        0.0 if source_tac is None else source_tac - tac
                    ),
                    "fixed_q_chain_selected": True,
                    "multimatch_utility_process": True,
                    "_fixed_q_result": verified,
                    "strict_record": verified,
                    "physical_transition": {
                        "phase": "strict_multimatch_utility_process",
                        "removed_edges": removed,
                        "added_edges": added,
                        "added_stages": [int(candidate[index]) for index in added],
                        "stage_changed_edges": stage_changed,
                        "process_heat_added": process_heat,
                        "utility_q_before": utility_before,
                        "utility_q_after": utility_after,
                        "utility_q_reduction": utility_before - utility_after,
                        "utility_edges_removed": utility_removed,
                        "active_growth": len(added) - len(removed),
                        "topology_rank": topology_rank,
                        "layout_rank": layout_rank,
                        "transfer_fraction": fraction,
                    },
                }
                key = state_key(candidate)
                old = accepted.get(key)
                if old is None or tac < float(old["fixed_q_tac"]):
                    accepted[key] = row

    report["elapsed_s"] = time.monotonic() - (deadline - time_budget)
    report["candidate_edges"] = len(edges)
    report["topologies"] = len(topologies)
    rows = sorted(
        accepted.values(),
        key=lambda row: (
            0 if float(row.get("fixed_q_improvement") or 0.0) > EPS else 1,
            float(row["fixed_q_tac"]),
            -float(
                (row.get("physical_transition") or {}).get(
                    "utility_q_reduction", 0.0
                )
            ),
            state_key(row["state"]),
        ),
    )
    return rows[: max(1, int(limit))]


__all__ = ("build_utility_process_chain_candidates",)
