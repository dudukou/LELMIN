"""Internal HEN physics component."""

from __future__ import annotations

import inspect
import math
import os
import random
import warnings
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Callable, Sequence

from ...profiles import HENMatchSet, Match
from ..common import finite_scores, state_key

from .bundle_scoring import checked_joint_scores
from .types import (
    HEN_ACTION_FEATURE_NAMES,
    HEN_PUBLIC_EDGE_FEATURE_NAMES,
    coverage_counts,
)


def _build_hen_solve_context(
    data: tuple[Any, ...],
    state: Sequence[int],
    match_set: HENMatchSet,
    result: dict[str, Any],
) -> dict[str, Any]:
    """Normalize a feasible fixed-topology solve into compact edge physics."""
    local = [int(value) for value in state]
    n = len(match_set.matches)
    actual_q = [0.0] * n
    actual_area = [0.0] * n
    actual_lmtd = [0.0] * n
    actual_dt_min = [0.0] * n
    pair_indices: defaultdict[tuple[str, str], list[int]] = defaultdict(list)
    for index, (h, c) in enumerate(match_set.matches):
        pair_indices[(str(h), str(c))].append(index)

    def choose_index(h: str, c: str, stage: Any = None) -> int | None:
        indices = pair_indices.get((str(h), str(c)), [])
        if not indices:
            return None
        if stage is not None:
            try:
                target_stage = int(stage)
                for index in indices:
                    if int(local[index]) == target_stage:
                        return index
            except Exception:
                pass
        active = [index for index in indices if int(local[index]) > 0]
        return (active or indices)[0]

    q_raw = result.get("q") if isinstance(result.get("q"), dict) else {}
    for pair, value in q_raw.items():
        if isinstance(pair, tuple) and len(pair) == 2:
            h, c = str(pair[0]), str(pair[1])
        elif isinstance(pair, str) and "-" in pair:
            h, c = (part.strip() for part in pair.split("-", 1))
        else:
            continue
        index = choose_index(h, c)
        if index is not None:
            try:
                actual_q[index] += max(0.0, float(value))
            except Exception:
                pass

    for exchanger in result.get("exchangers", []) or []:
        if not isinstance(exchanger, dict):
            continue
        index = choose_index(str(exchanger.get("hot")), str(exchanger.get("cold")), exchanger.get("stage"))
        if index is None:
            continue
        try:
            q_value = max(0.0, float(exchanger.get("q", exchanger.get("Q", 0.0)) or 0.0))
        except Exception:
            q_value = 0.0
        if actual_q[index] <= 0.0:
            actual_q[index] = q_value
        try:
            actual_area[index] += max(0.0, float(exchanger.get("area") or 0.0))
        except Exception:
            pass
        try:
            actual_lmtd[index] = max(actual_lmtd[index], max(0.0, float(exchanger.get("lmtd") or 0.0)))
        except Exception:
            pass
        deltas = []
        for name in ("left_delta", "right_delta"):
            try:
                value = float(exchanger.get(name))
                if math.isfinite(value):
                    deltas.append(value)
            except Exception:
                pass
        if deltas:
            actual_dt_min[index] = min(deltas)

    hot_loads, cold_loads = _stream_duties(data)
    process_hot: defaultdict[str, float] = defaultdict(float)
    process_cold: defaultdict[str, float] = defaultdict(float)
    utility_hot: defaultdict[str, float] = defaultdict(float)
    utility_cold: defaultdict[str, float] = defaultdict(float)
    for index, q_value in enumerate(actual_q):
        if int(local[index]) <= 0 or q_value <= 0.0:
            continue
        h, c = match_set.matches[index]
        kind = _edge_kind((h, c))
        if kind == "process":
            process_hot[str(h)] += q_value
            process_cold[str(c)] += q_value
        elif kind == "hu":
            utility_cold[str(c)] += q_value
        else:
            utility_hot[str(h)] += q_value
    hot_residual = {
        str(stream): max(0.0, float(load) - process_hot.get(str(stream), 0.0))
        for stream, load in hot_loads.items()
    }
    cold_residual = {
        str(stream): max(0.0, float(load) - process_cold.get(str(stream), 0.0))
        for stream, load in cold_loads.items()
    }
    active_count = sum(int(value) > 0 for value in local)
    nmin = max(1, int(data[-2]))
    return {
        "state_key": list(state_key(local)),
        "tac": float(result["tac"]) if result.get("tac") is not None else None,
        "solver": result.get("solver"),
        "actual_q": actual_q,
        "exchangers": result.get("exchangers", []),
        "actual_area": actual_area,
        "actual_lmtd": actual_lmtd,
        "actual_dt_min": actual_dt_min,
        "hot_process_q": dict(process_hot),
        "cold_process_q": dict(process_cold),
        "hot_process_residual": hot_residual,
        "cold_process_residual": cold_residual,
        "hot_utility_duty": dict(utility_hot),
        "cold_utility_duty": dict(utility_cold),
        "total_process_q": float(sum(process_hot.values())),
        "total_utility_q": float(sum(utility_hot.values()) + sum(utility_cold.values())),
        "total_area": float(sum(actual_area)),
        "active_count": int(active_count),
        "fixed_cost_pressure": max(0.0, float(active_count - nmin)) / max(1.0, float(nmin)),
        "detail_edge_count": int(sum(value > 0.0 for value in actual_q)),
        "stream_temp": dict(result.get("stream_temp") or {}),
    }


def _valid_hen_solve_context(context: Any, state: Sequence[int], n: int) -> dict[str, Any] | None:
    if not isinstance(context, dict):
        return None
    try:
        if tuple(int(value) for value in context.get("state_key", [])) != state_key(state):
            return None
        if len(context.get("actual_q", [])) != int(n):
            return None
    except Exception:
        return None
    return context


def build_hen_public_edge_features(
    data: tuple[Any, ...],
    state: Sequence[int],
    match_set: HENMatchSet,
    *,
    destroy_context: dict[str, Any] | None = None,
    source_state: Sequence[int] | None = None,
    physical_profiles: list[dict[str, Any]] | None = None,
    solver_context: dict[str, Any] | None = None,
) -> list[list[float]]:
    """Build the documented, weight-free physical feature matrix for LELMIN."""
    local = [int(value) for value in state]
    profiles = (
        physical_profiles
        if isinstance(physical_profiles, list) and len(physical_profiles) == len(match_set.matches)
        else _thermal_edge_profiles(data, match_set)
    )
    proxy = _thermal_state_proxy(data, local, match_set, profiles=profiles)
    counts = _structure_counts(data, local, match_set.matches)
    hot_loads, cold_loads = _stream_duties(data)
    qmax = max((float(value) for value in match_set.qs), default=1.0)
    qmax = max(qmax, 1e-12)
    active_count = max(1, int(counts.active))
    utility_fraction = float(counts.hu + counts.cu) / float(active_count)
    context = destroy_context if isinstance(destroy_context, dict) else {}
    source = (
        [int(value) for value in source_state]
        if isinstance(source_state, Sequence) and len(source_state) == len(local)
        else [int(value) for value in context.get("source_state", [])]
        if isinstance(context.get("source_state"), list) and len(context["source_state"]) == len(local)
        else local
    )
    dropped = {
        int(index)
        for index in context.get("dropped", [])
        if isinstance(index, int) and 0 <= int(index) < len(local)
    }
    dropped_hot = {str(match_set.matches[index][0]) for index in dropped if match_set.matches[index][0] != "HU"}
    dropped_cold = {str(match_set.matches[index][1]) for index in dropped if match_set.matches[index][1] != "CU"}
    replaceable = set(proxy.get("replaceable_utility", []))
    margin_scale = max(10.0, abs(float(data[21])))
    max_stage = max(1, int(match_set.max_stage))
    # During repair the solve belongs to the pre-destroy source, while local is
    # the damaged state.  Matching against source keeps actual duties available
    # without pretending that the destroyed topology has already been solved.
    solved = _valid_hen_solve_context(solver_context, source, len(match_set.matches))
    actual_q = finite_scores(solved.get("actual_q") if solved else None, len(local), default=0.0)
    actual_area = finite_scores(solved.get("actual_area") if solved else None, len(local), default=0.0)
    actual_lmtd = finite_scores(solved.get("actual_lmtd") if solved else None, len(local), default=0.0)
    total_area = max(float(solved.get("total_area", 0.0)) if solved else 0.0, 1e-12)
    max_area_per_heat = max(
        (actual_area[i] / max(actual_q[i], 1e-12) for i in range(len(local)) if actual_area[i] > 0.0),
        default=1.0,
    )
    fixed_cost_pressure = float(solved.get("fixed_cost_pressure", 0.0)) if solved else 0.0
    released_hot: defaultdict[str, float] = defaultdict(float)
    released_cold: defaultdict[str, float] = defaultdict(float)
    post_drop_hot = {
        str(key): float(value)
        for key, value in ((solved or {}).get("hot_process_residual", {}) or {}).items()
    }
    post_drop_cold = {
        str(key): float(value)
        for key, value in ((solved or {}).get("cold_process_residual", {}) or {}).items()
    }
    for dropped_index in dropped:
        dropped_h, dropped_c = match_set.matches[dropped_index]
        dropped_q = max(0.0, actual_q[dropped_index])
        dropped_kind = _edge_kind((dropped_h, dropped_c))
        if dropped_h != "HU":
            released_hot[str(dropped_h)] += dropped_q
        if dropped_c != "CU":
            released_cold[str(dropped_c)] += dropped_q
        if dropped_kind == "process":
            post_drop_hot[str(dropped_h)] = post_drop_hot.get(str(dropped_h), 0.0) + dropped_q
            post_drop_cold[str(dropped_c)] = post_drop_cold.get(str(dropped_c), 0.0) + dropped_q
    rows: list[list[float]] = []
    for index, (h, c) in enumerate(match_set.matches):
        kind = _edge_kind((h, c))
        profile = profiles[index]
        hot_count = 0 if h == "HU" else int(counts.hot_counts.get(h, 0))
        cold_count = 0 if c == "CU" else int(counts.cold_counts.get(c, 0))
        redundancy = max(0, hot_count - 1) + max(0, cold_count - 1)
        guard = int(h != "HU" and hot_count <= 1) + int(c != "CU" and cold_count <= 1)
        missing = int(h != "HU" and hot_count <= 0) + int(c != "CU" and cold_count <= 0)
        q_value = max(0.0, float(match_set.qs[index]))
        hot_load = max(float(hot_loads.get(str(h), 0.0)), 1e-12) if h != "HU" else 1.0
        cold_load = max(float(cold_loads.get(str(c), 0.0)), 1e-12) if c != "CU" else 1.0
        hot_residual = float(proxy["process_hot_residual"].get(str(h), 0.0)) if h != "HU" else 0.0
        cold_residual = float(proxy["process_cold_residual"].get(str(c), 0.0)) if c != "CU" else 0.0
        if kind == "process":
            residual_fraction = 0.5 * (hot_residual / hot_load + cold_residual / cold_load)
            ideal_heat = min(hot_residual, cold_residual)
        elif kind == "hu":
            residual_fraction = cold_residual / cold_load
            ideal_heat = cold_residual
        else:
            residual_fraction = hot_residual / hot_load
            ideal_heat = hot_residual
        if ideal_heat <= 1e-12:
            residual_fit = -1.0
        else:
            heat_ratio = max(0.02, min(50.0, q_value / ideal_heat))
            residual_fit = max(-2.5, 1.0 - abs(math.log(heat_ratio)) / 1.25)
        stage = int(local[index]) if int(local[index]) > 0 else int(profile.get("best_stage", 1))
        if int(local[index]) <= 0 and int(source[index]) > 0:
            stage = int(source[index])
        stage = max(1, min(max_stage, stage))
        best_q = max(float(profile.get("best_q_upper", 0.0)), 1e-12)
        stage_q = float((profile.get("stage_q_upper") or {}).get(stage, 0.0))
        margin = float((profile.get("stage_margin") or {}).get(stage, profile.get("best_margin", 0.0)))
        overlap = float((profile.get("stage_overlap") or {}).get(stage, profile.get("best_overlap", 0.0)))
        conflict = 0
        for other, value in enumerate(local):
            if other == index or int(value) != stage:
                continue
            other_h, other_c = match_set.matches[other]
            conflict += int(h != "HU" and other_h == h)
            conflict += int(c != "CU" and other_c == c)
        shared_hot = float(h != "HU" and str(h) in dropped_hot)
        shared_cold = float(c != "CU" and str(c) in dropped_cold)
        hot_release_fraction = released_hot.get(str(h), 0.0) / hot_load if h != "HU" else 0.0
        cold_release_fraction = released_cold.get(str(c), 0.0) / cold_load if c != "CU" else 0.0
        post_hot_fraction = post_drop_hot.get(str(h), hot_residual) / hot_load if h != "HU" else 0.0
        post_cold_fraction = post_drop_cold.get(str(c), cold_residual) / cold_load if c != "CU" else 0.0
        if kind == "process":
            conditional_target = min(
                post_drop_hot.get(str(h), hot_residual),
                post_drop_cold.get(str(c), cold_residual),
            )
        elif kind == "hu":
            conditional_target = post_drop_cold.get(str(c), cold_residual)
        else:
            conditional_target = post_drop_hot.get(str(h), hot_residual)
        conditional_capacity_fit = (
            min(float(profile.get("best_q_upper", 0.0)), conditional_target)
            / max(conditional_target, 1e-12)
            if conditional_target > 0.0
            else 0.0
        )
        utility_replacement = 0.0
        if int(local[index]) > 0 and kind in {"hu", "cu"}:
            utility_replacement = float(index in replaceable)
        elif int(local[index]) <= 0 and kind == "process":
            utility_replacement = 0.5 * (
                float(proxy["utility_hot"].get(str(h), 0.0) > 0.0)
                + float(proxy["utility_cold"].get(str(c), 0.0) > 0.0)
            )
        affinity = 0.5 * (
            float(h != "HU" and str(h) in dropped_hot)
            + float(c != "CU" and str(c) in dropped_cold)
        )
        stream_scale = max(1e-12, min(hot_load, cold_load)) if kind == "process" else max(hot_load, cold_load)
        q_fraction = actual_q[index] / stream_scale if solved and int(local[index]) > 0 else 0.0
        stream_load_share = actual_q[index] / max(1e-12, 0.5 * (hot_load + cold_load)) if solved else 0.0
        if kind == "process":
            actual_utility_fraction = 0.5 * (
                float((solved or {}).get("hot_utility_duty", {}).get(str(h), 0.0)) / max(hot_load, 1e-12)
                + float((solved or {}).get("cold_utility_duty", {}).get(str(c), 0.0)) / max(cold_load, 1e-12)
            )
        elif kind == "hu":
            actual_utility_fraction = actual_q[index] / max(cold_load, 1e-12)
        else:
            actual_utility_fraction = actual_q[index] / max(hot_load, 1e-12)
        area_share = actual_area[index] / total_area if solved else 0.0
        area_per_heat = (
            actual_area[index] / max(actual_q[index], 1e-12) / max(max_area_per_heat, 1e-12)
            if solved and actual_area[index] > 0.0
            else 0.0
        )
        lmtd_margin = actual_lmtd[index] / max(1.0, float(data[21])) if solved else 0.0
        low_duty = float(solved is not None and int(local[index]) > 0 and q_fraction <= 0.03)
        zero_duty = float(solved is not None and int(local[index]) > 0 and actual_q[index] <= 1e-8 * stream_scale)
        alternative_capacity = min(2.0, max(0.0, float(profile.get("best_q_upper", 0.0)) / stream_scale))
        if kind == "process":
            replacement_capacity = min(
                2.0,
                max(
                    0.0,
                    min(
                        float((solved or {}).get("hot_process_residual", {}).get(str(h), hot_residual)),
                        float((solved or {}).get("cold_process_residual", {}).get(str(c), cold_residual)),
                        float(profile.get("best_q_upper", 0.0)),
                    )
                    / stream_scale,
                ),
            )
        else:
            replacement_capacity = float(utility_replacement)
        rows.append(
            [
                q_value / qmax,
                max(0.0, min(2.0, residual_fraction)),
                float(residual_fit),
                max(-2.0, min(4.0, margin / margin_scale)),
                max(0.0, min(4.0, overlap / margin_scale)),
                max(0.0, min(1.5, stage_q / best_q)),
                float(redundancy - guard),
                float(missing),
                float(utility_replacement),
                float(affinity),
                max(0.0, min(4.0, float(conflict))),
                max(0.0, min(1.0, utility_fraction)),
                max(0.0, min(2.0, q_fraction)),
                max(0.0, min(2.0, stream_load_share)),
                max(0.0, min(2.0, actual_utility_fraction)),
                max(0.0, min(1.0, area_share)),
                max(0.0, min(1.0, area_per_heat)),
                max(0.0, min(4.0, lmtd_margin)),
                low_duty,
                zero_duty,
                alternative_capacity,
                replacement_capacity,
                max(0.0, min(3.0, fixed_cost_pressure)),
                shared_hot * shared_cold,
                max(0.0, min(2.0, hot_release_fraction)),
                max(0.0, min(2.0, cold_release_fraction)),
                max(0.0, min(2.0, post_hot_fraction)),
                max(0.0, min(2.0, post_cold_fraction)),
                max(0.0, min(1.0, conditional_capacity_fit)),
                float(conflict) / max(1.0, float(hot_count + cold_count)),
            ]
        )
    return rows


def unpack_hen_public_edge_quantities(
    rows: Sequence[Sequence[float]],
) -> list[dict[str, float]]:
    """Expose public edge physics by name without adding scoring weights."""
    quantities: list[dict[str, float]] = []
    for row in rows:
        if len(row) != len(HEN_PUBLIC_EDGE_FEATURE_NAMES):
            raise ValueError(
                "HEN physical feature row has "
                f"{len(row)} values; expected {len(HEN_PUBLIC_EDGE_FEATURE_NAMES)}"
            )
        quantities.append(
            {
                name: float(row[index])
                for index, name in enumerate(HEN_PUBLIC_EDGE_FEATURE_NAMES)
            }
        )
    return quantities


def pack_hen_public_physical_feature(
    rows: Sequence[Sequence[float]],
    *,
    destroy_context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Bundle the physical inputs consumed by a complete edge score."""
    return {
        "edge_quantities": unpack_hen_public_edge_quantities(rows),
        "destroy_context": dict(destroy_context or {}),
    }


def _hen_action_features(
    data: tuple[Any, ...],
    source: Sequence[int],
    candidate_row: dict[str, Any],
    match_set: HENMatchSet,
    solver_context: dict[str, Any] | None,
    profiles: Sequence[dict[str, Any]],
    baseline_rank: int,
    pool_size: int,
) -> list[float]:
    context = solver_context if isinstance(solver_context, dict) else {}
    transition = candidate_row.get("physical_transition") or {}
    removed = sorted({int(value) for value in transition.get("removed_edges", [])})
    added = sorted({int(value) for value in transition.get("added_edges", [])})
    candidate = candidate_row.get("state")
    if not isinstance(candidate, list) or len(candidate) != len(source):
        candidate = list(source)
    source_counts = _structure_counts(data, source, match_set.matches)
    source_active = max(1, int(source_counts.active))
    utility_count = int(source_counts.hu + source_counts.cu)
    total_process_q = max(0.0, float(context.get("total_process_q", 0.0) or 0.0))
    total_utility_q = max(0.0, float(context.get("total_utility_q", 0.0) or 0.0))
    total_heat = max(total_process_q + total_utility_q, 1e-12)
    added_kinds = [_edge_kind(match_set.matches[index]) for index in added]
    add_denominator = max(1, len(added))
    removed_hot = {
        str(match_set.matches[index][0])
        for index in removed
        if match_set.matches[index][0] != "HU"
    }
    removed_cold = {
        str(match_set.matches[index][1])
        for index in removed
        if match_set.matches[index][1] != "CU"
    }
    added_hot = [
        str(match_set.matches[index][0])
        for index in added
        if match_set.matches[index][0] != "HU"
    ]
    added_cold = [
        str(match_set.matches[index][1])
        for index in added
        if match_set.matches[index][1] != "CU"
    ]
    conflicts = 0
    margins: list[float] = []
    capacities: list[float] = []
    for index in added:
        stage = max(1, min(int(match_set.max_stage), int(candidate[index]) or 1))
        h, c = match_set.matches[index]
        for other, value in enumerate(candidate):
            if other == index or int(value) != stage:
                continue
            oh, oc = match_set.matches[other]
            conflicts += int(h != "HU" and h == oh)
            conflicts += int(c != "CU" and c == oc)
        profile = profiles[index]
        margins.append(
            float(
                (profile.get("stage_margin") or {}).get(
                    stage, profile.get("best_margin", 0.0)
                )
            )
        )
        capacities.append(
            max(
                0.0,
                float(
                    (profile.get("stage_q_upper") or {}).get(
                        stage, profile.get("best_q_upper", 0.0)
                    )
                ),
            )
        )
    if os.environ.get("LELMIN_HEN_SINGLE_ACTION_SCORE", "0") == "1":
        transition = dict(transition)
        actual_q = context.get("actual_q", [])
        actual_area = context.get("actual_area", [])
        transition["removed_actual_q"] = sum(max(0.0, float(actual_q[i])) for i in removed if i < len(actual_q))
        transition["removed_area"] = sum(max(0.0, float(actual_area[i])) for i in removed if i < len(actual_area))
        transition["active_delta"] = len(added) - len(removed)
        transition["process_delta"] = sum(_edge_kind(match_set.matches[i]) == "process" for i in added) - sum(_edge_kind(match_set.matches[i]) == "process" for i in removed)
        transition["utility_delta"] = transition["active_delta"] - transition["process_delta"]
    released_q = max(0.0, float(transition.get("removed_actual_q", 0.0) or 0.0))
    retained_stage_changes = [
        index
        for index, (before, after) in enumerate(zip(source, candidate))
        if int(before) > 0 and int(after) > 0 and int(before) != int(after)
    ]
    stage_shifts = [
        int(candidate[index]) - int(source[index])
        for index in retained_stage_changes
    ]

    def network_stage_conflicts(local: Sequence[int]) -> float:
        stage_streams: Counter[tuple[str, int]] = Counter()
        active = 0
        for index, value in enumerate(local):
            if int(value) <= 0:
                continue
            active += 1
            stage = max(1, min(int(match_set.max_stage), int(value)))
            h, c = match_set.matches[index]
            if h != "HU":
                stage_streams[(f"h:{h}", stage)] += 1
            if c != "CU":
                stage_streams[(f"c:{c}", stage)] += 1
        conflicts = sum(max(0, count - 1) for count in stage_streams.values())
        return float(conflicts) / max(1.0, 2.0 * float(active))

    source_stage_conflict = network_stage_conflicts(source)
    candidate_stage_conflict = network_stage_conflicts(candidate)
    candidate_active = [index for index, value in enumerate(candidate) if int(value) > 0]
    candidate_stage_margins = [
        float(
            (profiles[index].get("stage_margin") or {}).get(
                int(candidate[index]), profiles[index].get("best_margin", 0.0)
            )
            or 0.0
        )
        for index in candidate_active
    ]
    candidate_capacity_fractions = [
        max(
            0.0,
            float(
                (profiles[index].get("stage_q_upper") or {}).get(
                    int(candidate[index]), profiles[index].get("best_q_upper", 0.0)
                )
                or 0.0
            ),
        )
        / max(1e-12, float(match_set.qs[index]))
        for index in candidate_active
    ]
    return [
        len(removed) / 2.0,
        len(added) / 2.0,
        float(transition.get("active_delta", 0.0) or 0.0) / 2.0,
        float(transition.get("process_delta", 0.0) or 0.0) / 2.0,
        float(transition.get("utility_delta", 0.0) or 0.0) / 2.0,
        source_active / max(1, len(source)),
        utility_count / source_active,
        total_utility_q / total_heat,
        math.log1p(max(0.0, float(context.get("tac", 0.0) or 0.0))) / 20.0,
        math.log1p(max(0.0, float(context.get("total_area", 0.0) or 0.0))) / 15.0,
        max(0.0, float(context.get("fixed_cost_pressure", 0.0) or 0.0)),
        max(0, int(baseline_rank) - 1) / max(1, int(pool_size) - 1),
        float(candidate_row.get("transition_score", 0.0) or 0.0),
        max(0.0, float(candidate_row.get("duty_risk_rate", 0.0) or 0.0)),
        math.log1p(released_q) / 15.0,
        math.log1p(max(0.0, float(transition.get("removed_area", 0.0) or 0.0))) / 12.0,
        max(0.0, min(2.0, float(transition.get("estimated_reroute_fraction", 0.0) or 0.0))),
        sum(kind == "process" for kind in added_kinds) / add_denominator,
        sum(kind == "hu" for kind in added_kinds) / add_denominator,
        sum(kind == "cu" for kind in added_kinds) / add_denominator,
        (len(added_hot) - len(set(added_hot))) / max(1, len(added_hot)),
        (len(added_cold) - len(set(added_cold))) / max(1, len(added_cold)),
        sum(stream in removed_hot for stream in added_hot) / max(1, len(added_hot)),
        sum(stream in removed_cold for stream in added_cold) / max(1, len(added_cold)),
        conflicts / max(1, 2 * len(added)),
        min(margins, default=0.0) / max(10.0, abs(float(data[21]))),
        (sum(margins) / max(1, len(margins))) / max(10.0, abs(float(data[21]))),
        min(2.0, sum(capacities) / max(released_q, 1e-12)),
        len(retained_stage_changes) / max(1, source_active),
        (
            sum(abs(shift) for shift in stage_shifts)
            / max(1, len(stage_shifts))
            / max(1, int(match_set.max_stage) - 1)
        ),
        max((abs(shift) for shift in stage_shifts), default=0)
        / max(1, int(match_set.max_stage) - 1),
        (sum(stage_shifts) / max(1, len(stage_shifts)))
        / max(1, int(match_set.max_stage) - 1),
        source_stage_conflict,
        candidate_stage_conflict,
        candidate_stage_conflict - source_stage_conflict,
        min(candidate_stage_margins, default=0.0)
        / max(10.0, abs(float(data[21]))),
        (sum(candidate_stage_margins) / max(1, len(candidate_stage_margins)))
        / max(10.0, abs(float(data[21]))),
        min(
            2.0,
            sum(candidate_capacity_fractions)
            / max(1, len(candidate_capacity_fractions)),
        ),
    ]


def _action_feature_mapping(features):
    """Map the stable feature vector to its public names."""
    if isinstance(features, dict):
        return dict(features)
    if len(features) != len(HEN_ACTION_FEATURE_NAMES):
        raise ValueError("HEN action feature vector has the wrong length")
    return dict(zip(HEN_ACTION_FEATURE_NAMES, features))


def _rank_hen_action_rows(
    data: tuple[Any, ...],
    source: Sequence[int],
    match_set: HENMatchSet,
    rows: Sequence[dict[str, Any]],
    solver_context: dict[str, Any] | None,
    score_fn: Callable | None = None,
    physical_feature: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    unified_enabled = bool(
        callable(score_fn) and getattr(score_fn, "_lelmin_action_aware", False)
    )
    if not unified_enabled or not rows:
        return []
    eligible: list[tuple[int, dict[str, Any]]] = []
    for baseline_rank, row in enumerate(rows, 1):
        transition = row.get("physical_transition") or {}
        removed = transition.get("removed_edges", []) or []
        added = transition.get("added_edges", []) or []
        if os.environ.get("LELMIN_HEN_SINGLE_ACTION_SCORE", "0") == "1" or (1 <= len(removed) <= 2 and 1 <= len(added) <= 2):
            eligible.append((baseline_rank, row))
    if not eligible:
        return []
    try:
        profiles = _thermal_edge_profiles(data, match_set)
        feature_rows = [
            row.get("_si_g_cached_features") or _hen_action_features(
                data, source, row, match_set, solver_context, profiles,
                baseline_rank, len(rows))
            for baseline_rank, row in eligible
        ]
    except Exception as exc:
        warnings.warn(f"HEN action features unavailable: {exc}", RuntimeWarning, stacklevel=2)
        return []

    try:
        if physical_feature is None and profiles:
            physical_feature = pack_hen_public_physical_feature(
                build_hen_public_edge_features(
                    data, source, match_set, physical_profiles=profiles, solver_context=solver_context
                )
            )
        if physical_feature is not None and len(physical_feature.get("edge_quantities", ())) != len(match_set.matches):
            raise ValueError("Rank input must contain one physical row per edge")
        raw_unified = getattr(score_fn, "_lelmin_unified_raw", None)
        if callable(raw_unified):
            # Exercise the exact unified SI-G contract for action ranking.  A
            # candidate bundle is passed in the same call as action features
            # and action states; the returned joint score is the authoritative
            # priority for the complete candidate.
            bundle_repairs = []
            bundle_destroys = []
            for index, (_, row) in enumerate(eligible):
                transition = row.get("physical_transition") or {}
                dropped = transition.get("removed_edges")
                if dropped is None:
                    dropped = [e for e, (prev, nxt) in enumerate(zip(source, row["state"]))
                               if int(prev) > 0 and int(nxt) <= 0]
                dropped = list(dropped)
                bundle_destroys.append({"destroy_id": index, "dropped": dropped})
                bundle_repairs.append({
                    "destroy_id": index,
                    "state": list(row["state"]),
                    "features": _action_feature_mapping(
                        row.get("_si_g_cached_features") or feature_rows[index]
                    ),
                })
            bundle = {
                "matches": match_set.matches,
                "qs": match_set.qs,
                "destroy_actions": bundle_destroys,
                "repair_actions": bundle_repairs,
                "action_feature_names": HEN_ACTION_FEATURE_NAMES,
            }
            raw_bundle = raw_unified(
                data, list(source), match_set.matches, base=0.0,
                qs=match_set.qs, physical_feature=physical_feature,
                solver_context=solver_context, source_state=source,
                action_features=[row["features"] for row in bundle_repairs],
                action_feature_names=HEN_ACTION_FEATURE_NAMES,
                action_states=[row["state"] for row in bundle_repairs],
                candidate_bundle=bundle,
            )
            if isinstance(raw_bundle, dict):
                pairs = checked_joint_scores(
                    raw_bundle.get("joint_scores", []), [r["destroy_id"] for r in bundle_repairs]
                )
                rank_scores = [
                    pairs[index][2] if pairs else float(value)
                    for index, value in enumerate(raw_bundle.get("repair_scores", []))
                ]
                if len(rank_scores) == len(eligible):
                    if not all(math.isfinite(float(value)) for value in rank_scores):
                        raise ValueError("unified action score returned a non-finite value")
                    ranked = []
                    for (_, row), score in zip(eligible, rank_scores):
                        row["unified_action_score"] = float(score)
                        ranked.append(row)
                    ranked.sort(key=lambda row: (-float(row.get("unified_action_score", 0.0)), state_key(row["state"])))
                    return ranked

        repair_score_fn = getattr(score_fn, "_lelmin_repair_action_score", None)
        if not callable(repair_score_fn):
            repair_score_fn = score_fn
        # Some legacy repair functions predate the physical_feature argument.
        inputs = dict(
            base=0.0, qs=match_set.qs, action_features=feature_rows,
            action_feature_names=HEN_ACTION_FEATURE_NAMES, solver_context=solver_context,
        )
        parameters = inspect.signature(repair_score_fn).parameters
        if "physical_feature" in parameters or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in parameters.values()
        ):
            inputs["physical_feature"] = physical_feature
        if getattr(score_fn, "_lelmin_needs_action_states", False):
            inputs["action_states"] = [list(row["state"]) for _, row in eligible]
        raw = repair_score_fn(data, list(source), match_set.matches, **inputs)
        if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
            raise TypeError("action-aware score must return a sequence")
        if len(raw) != len(eligible):
            raise ValueError("action-aware score returned the wrong number of rows")
        rank_scores = [float(value) for value in raw]
        if not all(math.isfinite(value) for value in rank_scores):
            raise ValueError("action-aware score returned a non-finite value")
    except Exception as exc:
        warnings.warn(f"HEN action scoring failed: {exc}", RuntimeWarning, stacklevel=2)
        return []
    ranked: list[dict[str, Any]] = []
    for (_, row), score in zip(eligible, rank_scores):
        row["unified_action_score"] = float(score)
        ranked.append(row)
    ranked.sort(
        key=lambda row: (
            -float(row.get("unified_action_score", 0.0)),
            state_key(row["state"]),
        )
    )
    return ranked


def _expand_hen_action_stage_rows(
    data: tuple[Any, ...],
    source: Sequence[int],
    match_set: HENMatchSet,
    rows: Sequence[dict[str, Any]],
    solver_context: dict[str, Any] | None,
    score_fn: Callable | None = None,
) -> list[dict[str, Any]]:
    try:
        output_limit = int(os.environ.get("LELMIN_HEN_ACTION_STAGE_BEAM_ROWS", "0"))
    except ValueError:
        output_limit = 0
    unified_enabled = bool(
        callable(score_fn) and getattr(score_fn, "_lelmin_action_aware", False)
    )
    if (
        output_limit <= 0
        or not unified_enabled
        or not rows
    ):
        return []
    try:
        topology_limit = max(
            1, min(24, int(os.environ.get("LELMIN_HEN_ACTION_STAGE_TOPOLOGIES", "8")))
        )
        beam_width = max(
            1, min(32, int(os.environ.get("LELMIN_HEN_ACTION_STAGE_WIDTH", "8")))
        )
        max_depth = max(
            1, min(24, int(os.environ.get("LELMIN_HEN_ACTION_STAGE_DEPTH", "12")))
        )
        edge_limit = max(
            4, min(48, int(os.environ.get("LELMIN_HEN_ACTION_STAGE_EDGES", "24")))
        )
    except ValueError:
        topology_limit, beam_width, max_depth, edge_limit = 8, 8, 12, 24

    context = solver_context if isinstance(solver_context, dict) else {}
    profiles = _thermal_edge_profiles(data, match_set)
    actual_area = finite_scores(context.get("actual_area"), len(source), default=0.0)
    actual_lmtd = finite_scores(context.get("actual_lmtd"), len(source), default=0.0)
    total_area = max(sum(actual_area), 1e-12)
    max_lmtd = max(actual_lmtd, default=1.0)
    max_stage = max(1, int(match_set.max_stage))

    initially_ranked = _rank_hen_action_rows(
        data, source, match_set, rows, solver_context, score_fn=score_fn
    )
    mixed = list(initially_ranked[: 2 * topology_limit]) + list(rows[: 2 * topology_limit])
    topology_rows: list[dict[str, Any]] = []
    topology_seen: set[tuple[tuple[int, ...], tuple[int, ...]]] = set()
    for row in mixed:
        transition = row.get("physical_transition") or {}
        removed = tuple(sorted(int(value) for value in transition.get("removed_edges", [])))
        added = tuple(sorted(int(value) for value in transition.get("added_edges", [])))
        if not (1 <= len(removed) <= 2 and 1 <= len(added) <= 2):
            continue
        signature = (removed, added)
        if signature in topology_seen:
            continue
        topology_seen.add(signature)
        topology_rows.append(row)
        if len(topology_rows) >= topology_limit:
            break

    output: list[dict[str, Any]] = []
    output_seen: set[tuple[int, ...]] = {state_key(source)}

    def conflict(local: Sequence[int], index: int, stage: int) -> int:
        h, c = match_set.matches[index]
        return sum(
            int(h != "HU" and h == other_h) + int(c != "CU" and c == other_c)
            for other, value in enumerate(local)
            if other != index and int(value) == int(stage)
            for other_h, other_c in (match_set.matches[other],)
        )

    for topology_rank, base_row in enumerate(topology_rows, 1):
        base = [int(value) for value in base_row["state"]]
        transition = base_row.get("physical_transition") or {}
        added = {int(value) for value in transition.get("added_edges", [])}
        removed = {int(value) for value in transition.get("removed_edges", [])}
        affected_hot = {
            match_set.matches[index][0]
            for index in removed | added
            if match_set.matches[index][0] != "HU"
        }
        affected_cold = {
            match_set.matches[index][1]
            for index in removed | added
            if match_set.matches[index][1] != "CU"
        }
        mutable = [
            index
            for index, value in enumerate(base)
            if int(value) > 0 and int(source[index]) > 0 and index not in added
        ]

        def edge_priority(index: int) -> tuple[float, int]:
            h, c = match_set.matches[index]
            current = int(base[index])
            best = max(1, min(max_stage, int(profiles[index].get("best_stage", current))))
            shared = float(h in affected_hot) + float(c in affected_cold)
            score = (
                1.4 * float(best != current)
                + 0.9 * min(3, conflict(base, index, current))
                + 1.2 * actual_area[index] / total_area
                + 0.4 * (1.0 - actual_lmtd[index] / max(max_lmtd, 1e-12))
                + 0.35 * shared
            )
            return score, -index

        mutable.sort(key=edge_priority, reverse=True)
        mutable = mutable[:edge_limit]
        beam: list[dict[str, Any]] = [dict(base_row)]
        beam[0]["_action_stage_changed"] = []
        for depth in range(1, min(max_depth, len(mutable)) + 1):
            expansions: list[dict[str, Any]] = []
            expansion_seen: set[tuple[int, ...]] = set()
            for parent in beam:
                parent_state = [int(value) for value in parent["state"]]
                changed = {int(value) for value in parent.get("_action_stage_changed", [])}
                for index in mutable:
                    if index in changed:
                        continue
                    profile = profiles[index]
                    margin = profile.get("stage_margin") or {}
                    capacity = profile.get("stage_q_upper") or {}
                    stages = sorted(
                        range(1, max_stage + 1),
                        key=lambda stage: (
                            conflict(parent_state, index, stage),
                            -float(capacity.get(stage, 0.0)),
                            -float(margin.get(stage, 0.0)),
                            abs(stage - int(parent_state[index])),
                            stage,
                        ),
                    )
                    for stage in stages:
                        if stage == int(parent_state[index]):
                            continue
                        candidate = parent_state.copy()
                        candidate[index] = int(stage)
                        key = state_key(candidate)
                        if key in expansion_seen or key in output_seen:
                            continue
                        expansion_seen.add(key)
                        local_transition = dict(transition)
                        local_changed = sorted(changed | {index})
                        local_transition["phase"] = "action_stage_beam"
                        local_transition["stage_changed_edges"] = local_changed
                        row = dict(base_row)
                        row.update(
                            {
                                "state": candidate,
                                "state_key": list(key),
                                "label": (
                                    f"action_stage_beam:t{topology_rank}:d{depth}:"
                                    f"{base_row.get('label', 'candidate')}"
                                ),
                                "family": "action_stage_beam",
                                "physical_transition": local_transition,
                                "_action_stage_changed": local_changed,
                            }
                        )
                        expansions.append(row)
            if not expansions:
                break
            ranked = _rank_hen_action_rows(
                data,
                source,
                match_set,
                expansions,
                solver_context,
                score_fn=score_fn,
            )
            beam = ranked[:beam_width]
            for row in beam:
                key = state_key(row["state"])
                if key in output_seen:
                    continue
                output_seen.add(key)
                output_row = dict(row)
                output_row.pop("_action_stage_changed", None)
                output.append(output_row)
                if len(output) >= output_limit:
                    return output
    return output


def _stream_duties(data: tuple[Any, ...]) -> tuple[dict[str, float], dict[str, float]]:
    thin, thout, _, fh = data[0], data[1], data[2], data[3]
    tcin, tcout, _, fc = data[4], data[5], data[6], data[7]
    hot = {h: max(0.0, float(fh[h]) * (float(thin[h]) - float(thout[h]))) for h in thin}
    cold = {c: max(0.0, float(fc[c]) * (float(tcout[c]) - float(tcin[c]))) for c in tcin}
    return hot, cold


def _legacy_gap(data: tuple[Any, ...], match: Match) -> float:
    thin = data[0]
    tcin = data[4]
    h, c = match
    if h == "HU":
        return float(data[10]) - float(tcin[c])
    if c == "CU":
        return float(thin[h]) - float(data[15])
    return float(thin[h]) - float(tcin[c])


def _structural_infeasibility_score(
    data: tuple[Any, ...],
    state: Sequence[int],
    match_set: HENMatchSet,
) -> float:
    counts = _structure_counts(data, state, match_set.matches)
    targets = _structure_targets(data, match_set)
    missing_hot = sum(1 for value in counts.hot_counts.values() if value <= 0)
    missing_cold = sum(1 for value in counts.cold_counts.values() if value <= 0)
    score = 0.0
    score += 10000.0 * float(missing_hot + missing_cold)
    score += 1000.0 * float(max(0, int(data[-2]) - counts.active))
    score += 250.0 * float(max(0, counts.active - targets.upper_active))
    score += 400.0 * float(max(0, targets.process_target - counts.process))
    score += 150.0 * float(max(0, counts.hu - targets.hu_target - 1))
    score += 150.0 * float(max(0, counts.cu - targets.cu_target - 1))
    score += 80.0 * sum(max(0, value - targets.hot_max_degree) for value in counts.hot_counts.values())
    score += 80.0 * sum(max(0, value - targets.cold_max_degree) for value in counts.cold_counts.values())
    return max(0.0, score)


def _search_objective_value(tac: float | None, infeasibility_score: float | None) -> float:
    if tac is not None:
        return float(tac)
    return 1.0e12 + float(infeasibility_score if infeasibility_score is not None else 1.0e9)


def _load_stage(i: int, match_set: HENMatchSet) -> int:
    max_stage = max(1, match_set.max_stage)
    if max_stage == 1:
        return 1
    qmax = max(match_set.qs) if match_set.qs else 1.0
    qnorm = match_set.qs[i] / max(qmax, 1e-12)
    base_stage = 1 + int(round((1.0 - qnorm) * (max_stage - 1)))
    return max(1, min(max_stage, base_stage + random.choice([-1, 0, 0, 1])))


def _coverage_safe_without(data: tuple[Any, ...], state: Sequence[int], matches: Sequence[Match], remove_i: int) -> bool:
    nmin = int(data[-2])
    active = [i for i, v in enumerate(state) if int(v) > 0 and i != remove_i]
    if len(active) < nmin:
        return False
    hot = {h: 0 for h in data[0]}
    cold = {c: 0 for c in data[4]}
    for i in active:
        h, c = matches[i]
        if h != "HU":
            hot[h] += 1
        if c != "CU":
            cold[c] += 1
    return all(v > 0 for v in hot.values()) and all(v > 0 for v in cold.values())


@dataclass(frozen=True)
class HENStructureTargets:
    target_active: int
    lower_active: int
    upper_active: int
    process_target: int
    hu_target: int
    cu_target: int
    hot_max_degree: int
    cold_max_degree: int


@dataclass(frozen=True)
class HENStructureCounts:
    active: int
    process: int
    hu: int
    cu: int
    hot_counts: dict[str, int]
    cold_counts: dict[str, int]


def _clamp_float(value: float, low: float, high: float) -> float:
    return max(low, min(high, float(value)))


def _edge_kind(match: Match) -> str:
    h, c = match
    if h == "HU":
        return "hu"
    if c == "CU":
        return "cu"
    return "process"


def _structure_targets(data: tuple[Any, ...], match_set: HENMatchSet) -> HENStructureTargets:
    n_hot = max(1, len(data[0]))
    n_cold = max(1, len(data[4]))
    n_matches = max(1, len(match_set.matches))
    nmin = max(1, int(data[-2]))

    # HEN topologies should stay sparse, keep all process streams covered, and
    # avoid unnecessary high-degree stream hubs. These formulas use only case
    # dimensions, not case ids or stored solution records.
    hot_to_cold = float(n_hot) / float(n_cold)
    if n_matches >= 300 and nmin - 2 >= max(n_hot, n_cold):
        target_active = nmin - 2
    elif n_matches >= 80 and hot_to_cold >= 1.5:
        target_active = nmin + 1
    elif n_matches >= 80:
        target_active = nmin
    elif n_matches >= 65:
        target_active = nmin + 1
    else:
        target_active = nmin
    target_active = max(max(n_hot, n_cold), min(n_matches, target_active))
    lower_active = target_active
    upper_active = min(n_matches, target_active + (1 if n_matches < 80 else 2))

    extreme_hot_rich = n_cold <= 3 and hot_to_cold >= 3.0
    if n_matches >= 65:
        process_frac = _clamp_float(
            0.62 + 0.26 * max(0.0, hot_to_cold - 1.0) + 0.006 * max(0, n_hot - 10),
            0.62,
            0.88,
        )
        if 65 <= n_matches < 80:
            process_frac += 0.05
    else:
        process_frac = _clamp_float(
            0.50 + 0.32 * max(0.0, hot_to_cold - 1.0) + 0.008 * max(0, n_hot - 10),
            0.50,
            0.82,
        )
        if n_matches >= 60:
            process_frac = max(process_frac, 0.62)
    if extreme_hot_rich:
        process_frac = min(process_frac, 0.68)
    process_target = int(round(target_active * process_frac))
    process_target = max(1, min(target_active, process_target))
    utility_remaining = max(0, target_active - process_target)
    if utility_remaining >= 2:
        if extreme_hot_rich:
            hu_share = 0.18
        else:
            balance = float(n_hot - n_cold) / float(max(n_hot, n_cold))
            hu_share = 0.52 - 0.20 * max(0.0, balance) - 0.025 * max(0, n_hot - 13)
            if n_cold <= 7 and n_hot >= 10:
                hu_share += 0.15
        hu_share = _clamp_float(hu_share, 0.10 if extreme_hot_rich else 0.30, 0.62)
        hu_target = int(round(utility_remaining * hu_share))
        hu_target = max(1, min(utility_remaining - 1, hu_target))
        cu_target = utility_remaining - hu_target
    else:
        hu_target = utility_remaining
        cu_target = 0

    hot_max_degree = max(2, int(math.ceil(target_active / float(n_hot))) + 1)
    hot_max_degree = min(4, hot_max_degree)
    cold_extra = 2 if hot_to_cold >= 1.45 else 1
    cold_max_degree = max(2, int(math.ceil(target_active / float(n_cold))) + cold_extra)
    cold_max_degree = min(6, cold_max_degree)
    return HENStructureTargets(
        target_active=target_active,
        lower_active=lower_active,
        upper_active=upper_active,
        process_target=process_target,
        hu_target=hu_target,
        cu_target=cu_target,
        hot_max_degree=hot_max_degree,
        cold_max_degree=cold_max_degree,
    )


def _structure_counts(
    data: tuple[Any, ...],
    state: Sequence[int],
    matches: Sequence[Match],
) -> HENStructureCounts:
    hot_counts, cold_counts = coverage_counts(data, state, matches)
    process = 0
    hu = 0
    cu = 0
    active = 0
    for value, match in zip(state, matches):
        if int(value) <= 0:
            continue
        active += 1
        kind = _edge_kind(match)
        if kind == "process":
            process += 1
        elif kind == "hu":
            hu += 1
        else:
            cu += 1
    return HENStructureCounts(
        active=active,
        process=process,
        hu=hu,
        cu=cu,
        hot_counts=hot_counts,
        cold_counts=cold_counts,
    )


def _structure_diagnostics(
    data: tuple[Any, ...],
    state: Sequence[int],
    match_set: HENMatchSet,
) -> dict[str, Any]:
    counts = _structure_counts(data, state, match_set.matches)
    targets = _structure_targets(data, match_set)
    degree_over_hot = [
        str(stream)
        for stream, count in counts.hot_counts.items()
        if int(count) > int(targets.hot_max_degree)
    ]
    degree_over_cold = [
        str(stream)
        for stream, count in counts.cold_counts.items()
        if int(count) > int(targets.cold_max_degree)
    ]
    return {
        "active": int(counts.active),
        "target_active": int(targets.target_active),
        "active_deficit": max(0, int(targets.lower_active) - int(counts.active)),
        "active_surplus": max(0, int(counts.active) - int(targets.upper_active)),
        "process": int(counts.process),
        "hu": int(counts.hu),
        "cu": int(counts.cu),
        "kind_targets": {
            "process": int(targets.process_target),
            "hu": int(targets.hu_target),
            "cu": int(targets.cu_target),
        },
        "kind_deficits": {
            "process": max(0, int(targets.process_target) - int(counts.process)),
            "hu": max(0, int(targets.hu_target) - int(counts.hu)),
            "cu": max(0, int(targets.cu_target) - int(counts.cu)),
        },
        "missing_hot": [str(stream) for stream, count in counts.hot_counts.items() if int(count) <= 0],
        "missing_cold": [str(stream) for stream, count in counts.cold_counts.items() if int(count) <= 0],
        "degree_over_hot": degree_over_hot,
        "degree_over_cold": degree_over_cold,
        "hot_counts": {str(stream): int(count) for stream, count in counts.hot_counts.items()},
        "cold_counts": {str(stream): int(count) for stream, count in counts.cold_counts.items()},
    }


def _stream_degree_caps(
    data: tuple[Any, ...],
    targets: HENStructureTargets,
) -> tuple[dict[str, int], dict[str, int], dict[str, int], dict[str, int]]:
    """Load-weighted degree limits and soft targets for stream splitting.

    Uniform degree caps are too restrictive for large HEN cases: high-duty
    streams may need several matches, while low-duty streams should usually
    stay close to one or two matches.
    """
    hot_loads, cold_loads = _stream_duties(data)
    hot_total = max(sum(hot_loads.values()), 1e-12)
    cold_total = max(sum(cold_loads.values()), 1e-12)
    hot_edge_budget = max(1, int(targets.process_target + targets.cu_target))
    cold_edge_budget = max(1, int(targets.process_target + targets.hu_target))

    hot_soft: dict[str, int] = {}
    hot_caps: dict[str, int] = {}
    for h, load in hot_loads.items():
        expected = max(1, int(round(hot_edge_budget * float(load) / hot_total)))
        hot_soft[h] = expected
        hot_caps[h] = max(targets.hot_max_degree, expected + 2)

    cold_soft: dict[str, int] = {}
    cold_caps: dict[str, int] = {}
    for c, load in cold_loads.items():
        expected = max(1, int(round(cold_edge_budget * float(load) / cold_total)))
        cold_soft[c] = expected
        cold_caps[c] = max(targets.cold_max_degree, expected + 2)

    return hot_caps, cold_caps, hot_soft, cold_soft


def _transition_edge_signals(
    data: tuple[Any, ...],
    state: Sequence[int],
    matches: Sequence[Match],
    qs: Sequence[float] | None = None,
    max_stage: int = 1,
) -> list[dict[str, float]]:
    """Compute runtime structural signals for destroy and repair.

    The signal is deliberately feature-based rather than case-based. For active
    edges, `delete_score` estimates whether a macro destroy should remove the
    edge. For inactive edges, `add_score` estimates whether repair should use
    the edge as a process-backbone replacement.
    """
    qvals = [float(v) for v in (qs or [1.0 for _ in matches])]
    if len(qvals) != len(matches):
        qvals = [1.0 for _ in matches]
    qmax = max(qvals) if qvals else 1.0
    max_stage = max(1, int(max_stage or 1))
    hot_loads, cold_loads = _stream_duties(data)
    hot_avg = sum(hot_loads.values()) / max(1, len(hot_loads)) if hot_loads else 1.0
    cold_avg = sum(cold_loads.values()) / max(1, len(cold_loads)) if cold_loads else 1.0
    counts = _structure_counts(data, state, matches)

    process_heat_hot: Counter[str] = Counter()
    process_heat_cold: Counter[str] = Counter()
    total_heat_hot: Counter[str] = Counter()
    total_heat_cold: Counter[str] = Counter()
    utility_heat_hot: Counter[str] = Counter()
    utility_heat_cold: Counter[str] = Counter()
    process_by_hot: defaultdict[str, list[int]] = defaultdict(list)
    process_by_cold: defaultdict[str, list[int]] = defaultdict(list)
    active_stage_groups: Counter[tuple[str, int]] = Counter()

    for i, (h, c) in enumerate(matches):
        if h != "HU" and c != "CU" and _legacy_gap(data, (h, c)) > 0:
            process_by_hot[str(h)].append(i)
            process_by_cold[str(c)].append(i)
        if int(state[i]) <= 0:
            continue
        q = max(0.0, qvals[i])
        stage = max(1, min(max_stage, int(state[i])))
        kind = _edge_kind((h, c))
        if h != "HU":
            total_heat_hot[str(h)] += q
            active_stage_groups[(str(h), stage)] += 1
        if c != "CU":
            total_heat_cold[str(c)] += q
            active_stage_groups[(str(c), stage)] += 1
        if kind == "process":
            process_heat_hot[str(h)] += q
            process_heat_cold[str(c)] += q
        elif kind == "hu":
            utility_heat_cold[str(c)] += q
        elif kind == "cu":
            utility_heat_hot[str(h)] += q

    total_q = max(1e-12, sum(qvals[i] for i, value in enumerate(state) if int(value) > 0))
    process_q = sum(
        qvals[i]
        for i, value in enumerate(state)
        if int(value) > 0 and _edge_kind(matches[i]) == "process"
    )
    utility_frac = 1.0 - float(process_q) / total_q
    process_frac = float(process_q) / total_q

    def q_fit(q: float, ideal: float) -> float:
        if ideal <= 1e-12:
            return -1.0
        ratio = max(0.02, min(50.0, float(q) / max(float(ideal), 1e-12)))
        return max(-2.5, 1.0 - abs(math.log(ratio)) / 1.20)

    def process_add_score(i: int, *, remove_i: int | None = None) -> float:
        h, c = matches[i]
        if h == "HU" or c == "CU" or _legacy_gap(data, (h, c)) <= 0 or int(state[i]) > 0:
            return -1e6
        q = max(0.0, qvals[i])
        h_load = max(float(hot_loads.get(str(h), 0.0)), 1e-12)
        c_load = max(float(cold_loads.get(str(c), 0.0)), 1e-12)
        h_res = max(0.0, h_load - process_heat_hot.get(str(h), 0.0))
        c_res = max(0.0, c_load - process_heat_cold.get(str(c), 0.0))
        ideal = min(max(h_res, 0.0), max(c_res, 0.0))
        h_ratio = q / h_load
        c_ratio = q / c_load
        min_ratio = min(h_ratio, c_ratio)
        h_over = max(0.0, q - h_res) / max(h_load, hot_avg, 1e-12)
        c_over = max(0.0, q - c_res) / max(c_load, cold_avg, 1e-12)
        block_fit = 0.0
        if 0.25 <= min_ratio <= 1.05:
            block_fit += 1.6
        elif 0.12 <= min_ratio <= 1.35:
            block_fit += 0.65
        if 0.70 <= h_ratio <= 1.08:
            block_fit += 0.85
        if 0.55 <= c_ratio <= 1.08:
            block_fit += 0.65
        utility_pressure = 0.0
        utility_pressure += utility_heat_hot.get(str(h), 0.0) / max(h_load, 1e-12)
        utility_pressure += utility_heat_cold.get(str(c), 0.0) / max(c_load, 1e-12)
        coverage_gain = 0.0
        if counts.hot_counts.get(h, 0) <= 0:
            coverage_gain += 5.0
        elif process_heat_hot.get(str(h), 0.0) <= 1e-9:
            coverage_gain += 1.4
        if counts.cold_counts.get(c, 0) <= 0:
            coverage_gain += 5.0
        elif process_heat_cold.get(str(c), 0.0) <= 1e-9:
            coverage_gain += 1.4
        score = 2.4 * q_fit(q, ideal)
        score += block_fit
        score += 1.1 * min(2.2, utility_pressure)
        score += coverage_gain
        score -= 2.2 * (h_over + c_over)
        score += 0.35 * q / max(qmax, 1e-12)
        if remove_i is not None:
            rh, rc = matches[remove_i]
            if (rh != "HU" and rh == h) or (rc != "CU" and rc == c):
                score += 1.8
            score += 0.75 * q_fit(q, qvals[remove_i])
        return float(score)

    def replaceability(i: int) -> tuple[int, float]:
        h, c = matches[i]
        kind = _edge_kind((h, c))
        if kind == "hu":
            pool = process_by_cold.get(str(c), [])
        elif kind == "cu":
            pool = process_by_hot.get(str(h), [])
        else:
            return 0, 0.0
        best = -1e9
        count = 0
        for j in pool:
            if int(state[j]) > 0:
                continue
            score = process_add_score(j, remove_i=i)
            if score > -0.50:
                count += 1
                best = max(best, score)
        return count, best if count else 0.0

    signals: list[dict[str, float]] = []
    for i, (h, c) in enumerate(matches):
        active = int(state[i]) > 0
        kind = _edge_kind((h, c))
        q = max(0.0, qvals[i])
        qnorm = q / max(qmax, 1e-12)
        stage = max(1, min(max_stage, int(state[i]))) if active else 0
        add_score = process_add_score(i) if not active and kind == "process" else -1e6
        delete_score = 0.0
        protect_score = 0.0
        replace_count = 0
        replace_score = 0.0
        if active and kind in {"hu", "cu"}:
            replace_count, replace_score = replaceability(i)
            delete_score += 1.15 + 0.30 * qnorm
            delete_score += 1.45 * min(2.0, utility_frac)
            if replace_count:
                delete_score += 1.85 + 0.22 * min(8, replace_count) + 0.35 * max(0.0, replace_score)
            if kind == "hu":
                load = max(float(cold_loads.get(str(c), 0.0)), 1e-12)
                delete_score += min(1.4, utility_heat_cold.get(str(c), 0.0) / load)
                if counts.cold_counts.get(c, 0) <= 1 and replace_count <= 0:
                    protect_score += 3.5
            else:
                load = max(float(hot_loads.get(str(h), 0.0)), 1e-12)
                delete_score += min(1.4, utility_heat_hot.get(str(h), 0.0) / load)
                if counts.hot_counts.get(h, 0) <= 1 and replace_count <= 0:
                    protect_score += 3.5
        elif active and kind == "process":
            h_load = max(float(hot_loads.get(str(h), 0.0)), 1e-12)
            c_load = max(float(cold_loads.get(str(c), 0.0)), 1e-12)
            min_ratio = min(q / h_load, q / c_load)
            if counts.hot_counts.get(h, 0) <= 1:
                protect_score += 2.8
            if counts.cold_counts.get(c, 0) <= 1:
                protect_score += 2.8
            if process_frac < 0.55:
                protect_score += 1.0
            if 0.25 <= min_ratio <= 1.05:
                protect_score += 0.95
            if active_stage_groups.get((str(h), stage), 0) > 1:
                delete_score += 0.25
            if active_stage_groups.get((str(c), stage), 0) > 1:
                delete_score += 0.25
            if counts.hot_counts.get(h, 0) >= 4:
                delete_score += 0.25
            if counts.cold_counts.get(c, 0) >= 5:
                delete_score += 0.25
            delete_score += 0.20 * (1.0 - min(1.0, min_ratio))
        signals.append(
            {
                "add_score": float(add_score),
                "delete_score": float(delete_score - protect_score),
                "protect_score": float(protect_score),
                "replaceability_count": float(replace_count),
                "replaceability_score": float(replace_score),
                "utility_frac": float(utility_frac),
                "process_frac": float(process_frac),
            }
        )
    return signals


def _structure_safe_without(
    data: tuple[Any, ...],
    state: Sequence[int],
    matches: Sequence[Match],
    remove_i: int,
    lower_active: int,
) -> bool:
    active = [i for i, v in enumerate(state) if int(v) > 0 and i != remove_i]
    if len(active) < lower_active:
        return False
    hot = {h: 0 for h in data[0]}
    cold = {c: 0 for c in data[4]}
    for i in active:
        h, c = matches[i]
        if h != "HU":
            hot[h] += 1
        if c != "CU":
            cold[c] += 1
    return all(v > 0 for v in hot.values()) and all(v > 0 for v in cold.values())


def _kind_target(targets: HENStructureTargets, kind: str) -> int:
    if kind == "process":
        return targets.process_target
    if kind == "hu":
        return targets.hu_target
    return targets.cu_target


def _kind_count(counts: HENStructureCounts, kind: str) -> int:
    if kind == "process":
        return counts.process
    if kind == "hu":
        return counts.hu
    return counts.cu


def _candidate_move_info(
    source: Sequence[int],
    candidate: Sequence[int],
    matches: Sequence[Match],
    label: str,
) -> dict[str, Any]:
    source_active = {i for i, value in enumerate(source) if int(value) > 0}
    candidate_active = {i for i, value in enumerate(candidate) if int(value) > 0}
    added = sorted(candidate_active - source_active)
    removed = sorted(source_active - candidate_active)
    stage_changed = sorted(
        i for i in source_active & candidate_active if int(source[i]) != int(candidate[i])
    )
    added_kinds = [_edge_kind(matches[i]) for i in added]
    removed_kinds = [_edge_kind(matches[i]) for i in removed]
    move_type = label
    if len(added) == 1 and len(removed) == 1:
        rk = removed_kinds[0]
        ak = added_kinds[0]
        rh, rc = matches[removed[0]]
        ah, ac = matches[added[0]]
        if rk in {"hu", "cu"} and ak == "process":
            move_type = f"{rk}_to_process"
        elif rk == ak:
            move_type = f"same_kind_{ak}"
        elif (rh != "HU" and ah == rh) or (rc != "CU" and ac == rc):
            move_type = "same_stream_swap"
        else:
            move_type = f"{rk}_to_{ak}"
    elif added and removed:
        move_type = "multi_swap"
    elif stage_changed:
        move_type = "stage_only"
    elif not added and not removed:
        move_type = "source_or_restore"
    return {
        "label": label,
        "move_type": move_type,
        "added": added,
        "removed": removed,
        "stage_changed": stage_changed,
        "added_kinds": added_kinds,
        "removed_kinds": removed_kinds,
    }


def _cheap_feasibility_score(
    data: tuple[Any, ...],
    state: Sequence[int],
    match_set: HENMatchSet,
) -> float:
    counts = _structure_counts(data, state, match_set.matches)
    targets = _structure_targets(data, match_set)
    hot_caps, cold_caps, hot_soft, cold_soft = _stream_degree_caps(data, targets)
    hot_loads, cold_loads = _stream_duties(data)
    qmax = max(match_set.qs) if match_set.qs else 1.0
    max_stage = max(1, int(match_set.max_stage))
    active = [i for i, value in enumerate(state) if int(value) > 0]

    hot_capacity = {str(h): 0.0 for h in hot_loads}
    cold_capacity = {str(c): 0.0 for c in cold_loads}
    score = _structural_infeasibility_score(data, state, match_set)
    process_count = 0
    utility_count = 0
    for i in active:
        h, c = match_set.matches[i]
        q = float(match_set.qs[i])
        stage = max(1, min(max_stage, int(state[i])))
        qnorm = q / max(qmax, 1e-12)
        if h != "HU":
            hot_capacity[str(h)] += q
        if c != "CU":
            cold_capacity[str(c)] += q
        kind = _edge_kind((h, c))
        if kind == "process":
            process_count += 1
            gap = _legacy_gap(data, (h, c))
            if gap <= 0:
                score += 6000.0
            else:
                score += 120.0 / max(gap, 1.0)
            stage_frac = float(stage) / float(max_stage)
            score += 35.0 * qnorm * abs(stage_frac - 0.45)
        else:
            utility_count += 1
            edge_stage = float(stage) / float(max_stage)
            if kind == "hu":
                score += 12.0 * abs(edge_stage - 0.18)
            else:
                score += 12.0 * abs(edge_stage - 0.85)

    for h, duty in hot_loads.items():
        if duty <= 0:
            continue
        ratio = hot_capacity.get(str(h), 0.0) / max(float(duty), 1e-12)
        if ratio < 0.85:
            score += 8000.0 * (0.85 - ratio) ** 2
        count = counts.hot_counts.get(h, 0)
        if count < hot_soft.get(h, 1):
            score += 80.0 * (hot_soft.get(h, 1) - count)
        if count > hot_caps.get(h, targets.hot_max_degree):
            score += 140.0 * (count - hot_caps.get(h, targets.hot_max_degree))

    for c, duty in cold_loads.items():
        if duty <= 0:
            continue
        ratio = cold_capacity.get(str(c), 0.0) / max(float(duty), 1e-12)
        if ratio < 0.85:
            score += 8000.0 * (0.85 - ratio) ** 2
        count = counts.cold_counts.get(c, 0)
        if count < cold_soft.get(c, 1):
            score += 80.0 * (cold_soft.get(c, 1) - count)
        if count > cold_caps.get(c, targets.cold_max_degree):
            score += 140.0 * (count - cold_caps.get(c, targets.cold_max_degree))

    score += 250.0 * max(0, targets.process_target - process_count)
    score += 90.0 * max(0, utility_count - (targets.hu_target + targets.cu_target + 1))
    return float(score)


def _thermal_edge_profiles(data: tuple[Any, ...], match_set: HENMatchSet) -> list[dict[str, Any]]:
    """Temperature-window proxy for each edge in the fixed-stage superstructure.

    The proxy mirrors the NISO evaluator's stage orientation: hot stream boundary
    `k` is the hot inlet of stage k, while cold boundary `k + 1` is the cold
    inlet of stage k. It is intentionally heuristic; the fixed evaluator remains
    the source of truth.
    """
    max_stage = max(1, int(match_set.max_stage))
    thin, thout, fh = data[0], data[1], data[3]
    tcin, tcout, fc = data[4], data[5], data[7]
    thuin, thuout = float(data[10]), float(data[11])
    tcuin, tcuout = float(data[15]), float(data[16])
    emat = max(0.0, float(data[21]))
    hot_loads, cold_loads = _stream_duties(data)

    def hot_boundary(h: str, boundary: int) -> float:
        frac = float(max(0, min(max_stage, int(boundary) - 1))) / float(max_stage)
        return float(thin[h]) - frac * (float(thin[h]) - float(thout[h]))

    def cold_boundary(c: str, boundary: int) -> float:
        frac = float(max(0, min(max_stage, int(boundary) - 1))) / float(max_stage)
        return float(tcout[c]) - frac * (float(tcout[c]) - float(tcin[c]))

    profiles: list[dict[str, Any]] = []
    qmax = max(match_set.qs) if match_set.qs else 1.0
    for i, (h, c) in enumerate(match_set.matches):
        kind = _edge_kind((h, c))
        if kind == "hu":
            load = float(cold_loads.get(str(c), 0.0))
            margin = min(float(thuin) - float(tcout[c]), float(thuout) - float(tcin[c])) - emat
            profiles.append(
                {
                    "kind": kind,
                    "best_stage": 1,
                    "best_q_upper": max(0.0, load if margin >= -emat else 0.0),
                    "best_overlap": max(0.0, margin + emat),
                    "best_margin": float(margin),
                    "stage_q_upper": {1: max(0.0, load if margin >= -emat else 0.0)},
                    "stage_overlap": {1: max(0.0, margin + emat)},
                    "stage_margin": {1: float(margin)},
                    "q_norm": float(match_set.qs[i]) / max(qmax, 1e-12),
                }
            )
            continue
        if kind == "cu":
            load = float(hot_loads.get(str(h), 0.0))
            margin = min(float(thin[h]) - float(tcuout), float(thout[h]) - float(tcuin)) - emat
            profiles.append(
                {
                    "kind": kind,
                    "best_stage": max_stage,
                    "best_q_upper": max(0.0, load if margin >= -emat else 0.0),
                    "best_overlap": max(0.0, margin + emat),
                    "best_margin": float(margin),
                    "stage_q_upper": {max_stage: max(0.0, load if margin >= -emat else 0.0)},
                    "stage_overlap": {max_stage: max(0.0, margin + emat)},
                    "stage_margin": {max_stage: float(margin)},
                    "q_norm": float(match_set.qs[i]) / max(qmax, 1e-12),
                }
            )
            continue

        stream_cap = max(0.0, min(float(hot_loads.get(str(h), 0.0)), float(cold_loads.get(str(c), 0.0))))
        stage_q_upper: dict[int, float] = {}
        stage_overlap: dict[int, float] = {}
        stage_margin: dict[int, float] = {}
        for stage in range(1, max_stage + 1):
            hot_in = hot_boundary(str(h), stage)
            hot_out = hot_boundary(str(h), stage + 1)
            cold_out = cold_boundary(str(c), stage)
            cold_in = cold_boundary(str(c), stage + 1)
            shifted_low = hot_out - emat
            shifted_high = hot_in - emat
            overlap = max(0.0, min(shifted_high, cold_out) - max(shifted_low, cold_in))
            dt1_margin = hot_in - cold_out - emat
            dt2_margin = hot_out - cold_in - emat
            margin = min(dt1_margin, dt2_margin)
            relaxed = min(
                stream_cap,
                max(0.0, float(fh[h]) * max(0.0, hot_in - cold_in - emat)),
                max(0.0, float(fc[c]) * max(0.0, hot_in - cold_in - emat)),
            )
            span_cap = min(
                max(0.0, float(fh[h]) * max(0.0, hot_in - hot_out)),
                max(0.0, float(fc[c]) * max(0.0, cold_out - cold_in)),
            )
            if relaxed <= 1e-12 or (overlap <= 1e-12 and margin < 0.0):
                q_upper = 0.0
            else:
                # Linear stage boundaries can under-estimate split-flow capacity.
                # Keep a relaxed fraction when the stage intervals overlap.
                q_upper = min(stream_cap, max(span_cap, 0.30 * relaxed if overlap > 0.0 else 0.0))
            stage_q_upper[stage] = float(max(0.0, q_upper))
            stage_overlap[stage] = float(overlap)
            stage_margin[stage] = float(margin)

        best_stage = max(
            range(1, max_stage + 1),
            key=lambda stage: (
                stage_q_upper.get(stage, 0.0) > 1e-9,
                stage_overlap.get(stage, 0.0),
                stage_q_upper.get(stage, 0.0),
                stage_margin.get(stage, -1e9),
                -abs(stage - (max_stage + 1) / 2.0),
            ),
        )
        profiles.append(
            {
                "kind": kind,
                "best_stage": int(best_stage),
                "best_q_upper": float(stage_q_upper.get(best_stage, 0.0)),
                "best_overlap": float(stage_overlap.get(best_stage, 0.0)),
                "best_margin": float(stage_margin.get(best_stage, 0.0)),
                "stage_q_upper": stage_q_upper,
                "stage_overlap": stage_overlap,
                "stage_margin": stage_margin,
                "q_norm": float(match_set.qs[i]) / max(qmax, 1e-12),
            }
        )
    return profiles


def _thermal_state_proxy(
    data: tuple[Any, ...],
    state: Sequence[int],
    match_set: HENMatchSet,
    profiles: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Cheap thermal feasibility proxy used by physical candidate screening."""
    max_stage = max(1, int(match_set.max_stage))
    profiles = profiles if profiles is not None else _thermal_edge_profiles(data, match_set)
    hot_loads, cold_loads = _stream_duties(data)
    hot_remaining: dict[str, float] = {str(h): float(load) for h, load in hot_loads.items()}
    cold_remaining: dict[str, float] = {str(c): float(load) for c, load in cold_loads.items()}
    process_hot: defaultdict[str, float] = defaultdict(float)
    process_cold: defaultdict[str, float] = defaultdict(float)
    utility_hot: defaultdict[str, float] = defaultdict(float)
    utility_cold: defaultdict[str, float] = defaultdict(float)
    q_alloc: dict[int, float] = {}
    qmax = max(match_set.qs) if match_set.qs else 1.0
    counts = _structure_counts(data, state, match_set.matches)

    active_process = [
        i
        for i, value in enumerate(state)
        if int(value) > 0 and _edge_kind(match_set.matches[i]) == "process"
    ]
    active_process.sort(
        key=lambda i: (
            -float((profiles[i].get("stage_q_upper") or {}).get(max(1, min(max_stage, int(state[i]))), 0.0)),
            -float(profiles[i].get("best_overlap", 0.0)),
            -float(match_set.qs[i]),
        )
    )
    for i in active_process:
        h, c = match_set.matches[i]
        stage = max(1, min(max_stage, int(state[i])))
        stage_q = float((profiles[i].get("stage_q_upper") or {}).get(stage, 0.0))
        q = min(stage_q, hot_remaining.get(str(h), 0.0), cold_remaining.get(str(c), 0.0))
        q = max(0.0, q)
        q_alloc[i] = q
        hot_remaining[str(h)] = max(0.0, hot_remaining.get(str(h), 0.0) - q)
        cold_remaining[str(c)] = max(0.0, cold_remaining.get(str(c), 0.0) - q)
        process_hot[str(h)] += q
        process_cold[str(c)] += q

    process_hot_residual = dict(hot_remaining)
    process_cold_residual = dict(cold_remaining)

    for i, value in enumerate(state):
        if int(value) <= 0:
            continue
        h, c = match_set.matches[i]
        kind = _edge_kind((h, c))
        if kind == "hu":
            q = min(cold_remaining.get(str(c), 0.0), float(cold_loads.get(str(c), 0.0)))
            cold_remaining[str(c)] = max(0.0, cold_remaining.get(str(c), 0.0) - q)
            utility_cold[str(c)] += q
        elif kind == "cu":
            q = min(hot_remaining.get(str(h), 0.0), float(hot_loads.get(str(h), 0.0)))
            hot_remaining[str(h)] = max(0.0, hot_remaining.get(str(h), 0.0) - q)
            utility_hot[str(h)] += q

    hot_total = max(sum(float(v) for v in hot_loads.values()), 1e-12)
    cold_total = max(sum(float(v) for v in cold_loads.values()), 1e-12)
    total_load = max(hot_total + cold_total, 1e-12)

    def process_add_capacity(i: int, local_hot_remaining: dict[str, float], local_cold_remaining: dict[str, float]) -> float:
        h, c = match_set.matches[i]
        if _edge_kind((h, c)) != "process":
            return 0.0
        return max(
            0.0,
            min(
                float(profiles[i].get("best_q_upper", 0.0)),
                local_hot_remaining.get(str(h), 0.0),
                local_cold_remaining.get(str(c), 0.0),
            ),
        )

    replaceable_utility: list[int] = []
    for i, value in enumerate(state):
        if int(value) <= 0:
            continue
        h, c = match_set.matches[i]
        kind = _edge_kind((h, c))
        if kind not in {"hu", "cu"}:
            continue
        candidates = []
        if kind == "hu":
            load = max(float(cold_loads.get(str(c), 0.0)), 1e-12)
            residual = process_cold_residual.get(str(c), 0.0)
            for j, (hh, cc) in enumerate(match_set.matches):
                if int(state[j]) > 0 or _edge_kind((hh, cc)) != "process" or cc != c:
                    continue
                cap = process_add_capacity(j, process_hot_residual, process_cold_residual)
                if cap > 0.06 * load:
                    candidates.append(cap)
        else:
            load = max(float(hot_loads.get(str(h), 0.0)), 1e-12)
            residual = process_hot_residual.get(str(h), 0.0)
            for j, (hh, cc) in enumerate(match_set.matches):
                if int(state[j]) > 0 or _edge_kind((hh, cc)) != "process" or hh != h:
                    continue
                cap = process_add_capacity(j, process_hot_residual, process_cold_residual)
                if cap > 0.06 * load:
                    candidates.append(cap)
        if candidates and sum(sorted(candidates, reverse=True)[:3]) >= 0.18 * max(load, residual, 1e-12):
            replaceable_utility.append(i)

    bad_process: list[int] = []
    stage_mismatch: list[int] = []
    for i in active_process:
        stage = max(1, min(max_stage, int(state[i])))
        info = profiles[i]
        best_q = max(1e-12, float(info.get("best_q_upper", 0.0)))
        stage_q = float((info.get("stage_q_upper") or {}).get(stage, 0.0))
        if stage != int(info.get("best_stage", stage)) and stage_q < 0.65 * best_q:
            stage_mismatch.append(i)
        if best_q <= 1e-9 or stage_q <= 0.10 * best_q or q_alloc.get(i, 0.0) <= 0.02 * max(float(match_set.qs[i]), 1e-12):
            bad_process.append(i)

    process_residual_frac = (
        sum(process_hot_residual.values()) / hot_total + sum(process_cold_residual.values()) / cold_total
    ) / 2.0
    final_residual_frac = (sum(hot_remaining.values()) / hot_total + sum(cold_remaining.values()) / cold_total) / 2.0
    utility_total = sum(utility_hot.values()) + sum(utility_cold.values())
    utility_frac = utility_total / max(total_load / 2.0, 1e-12)
    thermal_score = 0.0
    thermal_score += 420.0 * float(final_residual_frac)
    thermal_score += 110.0 * float(process_residual_frac)
    thermal_score += 12.0 * float(len(bad_process))
    thermal_score += 8.0 * float(len(replaceable_utility))
    thermal_score += 4.0 * float(len(stage_mismatch))
    thermal_score += 18.0 * max(0.0, utility_frac - 0.45)

    delete_scores = [0.0 for _ in match_set.matches]
    add_scores = [0.0 for _ in match_set.matches]
    for i, (h, c) in enumerate(match_set.matches):
        kind = _edge_kind((h, c))
        info = profiles[i]
        qnorm = float(match_set.qs[i]) / max(qmax, 1e-12)
        if int(state[i]) > 0:
            if kind == "process":
                stage = max(1, min(max_stage, int(state[i])))
                best_q = max(1e-12, float(info.get("best_q_upper", 0.0)))
                stage_q = float((info.get("stage_q_upper") or {}).get(stage, 0.0))
                badness = 2.2 * max(0.0, 1.0 - stage_q / best_q)
                badness += 1.2 if i in bad_process else 0.0
                badness += 0.7 if i in stage_mismatch else 0.0
                if counts.hot_counts.get(h, 0) <= 1:
                    badness -= 1.7
                if counts.cold_counts.get(c, 0) <= 1:
                    badness -= 1.7
                badness -= 0.35 * qnorm
                delete_scores[i] = float(badness)
            elif kind == "hu":
                load = max(float(cold_loads.get(str(c), 0.0)), 1e-12)
                process_res = process_cold_residual.get(str(c), 0.0) / load
                badness = 0.7 + 1.6 * float(i in replaceable_utility) + 0.35 * max(0.0, 1.0 - process_res)
                if counts.cold_counts.get(c, 0) <= 1 and i not in replaceable_utility:
                    badness -= 1.8
                delete_scores[i] = float(badness)
            else:
                load = max(float(hot_loads.get(str(h), 0.0)), 1e-12)
                process_res = process_hot_residual.get(str(h), 0.0) / load
                badness = 0.7 + 1.6 * float(i in replaceable_utility) + 0.35 * max(0.0, 1.0 - process_res)
                if counts.hot_counts.get(h, 0) <= 1 and i not in replaceable_utility:
                    badness -= 1.8
                delete_scores[i] = float(badness)
        elif kind == "process":
            cap = process_add_capacity(i, process_hot_residual, process_cold_residual)
            h_load = max(float(hot_loads.get(str(h), 0.0)), 1e-12)
            c_load = max(float(cold_loads.get(str(c), 0.0)), 1e-12)
            stream_cover = cap / max(1e-12, min(h_load, c_load))
            add = 5.0 * stream_cover
            add += 0.04 * float(info.get("best_overlap", 0.0))
            add += 0.08 * max(0.0, float(info.get("best_margin", 0.0)))
            add += 0.60 * qnorm
            if counts.hot_counts.get(h, 0) <= 0:
                add += 3.0
            if counts.cold_counts.get(c, 0) <= 0:
                add += 3.0
            if utility_hot.get(str(h), 0.0) > 0.0:
                add += 0.8
            if utility_cold.get(str(c), 0.0) > 0.0:
                add += 0.8
            add_scores[i] = float(add)

    return {
        "thermal_score": float(thermal_score),
        "process_residual_frac": float(process_residual_frac),
        "final_residual_frac": float(final_residual_frac),
        "process_hot_residual": process_hot_residual,
        "process_cold_residual": process_cold_residual,
        "final_hot_residual": dict(hot_remaining),
        "final_cold_residual": dict(cold_remaining),
        "process_hot": dict(process_hot),
        "process_cold": dict(process_cold),
        "utility_hot": dict(utility_hot),
        "utility_cold": dict(utility_cold),
        "q_alloc": q_alloc,
        "bad_process": bad_process,
        "stage_mismatch": stage_mismatch,
        "replaceable_utility": replaceable_utility,
        "delete_scores": delete_scores,
        "add_scores": add_scores,
    }


__all__ = (
    "_build_hen_solve_context",
    "_valid_hen_solve_context",
    "build_hen_public_edge_features",
    "unpack_hen_public_edge_quantities",
    "pack_hen_public_physical_feature",
    "_hen_action_features",
    "_rank_hen_action_rows",
    "_expand_hen_action_stage_rows",
    "_stream_duties",
    "_legacy_gap",
    "_structural_infeasibility_score",
    "_search_objective_value",
    "_load_stage",
    "_coverage_safe_without",
    "HENStructureTargets",
    "HENStructureCounts",
    "_clamp_float",
    "_edge_kind",
    "_structure_targets",
    "_structure_counts",
    "_structure_diagnostics",
    "_stream_degree_caps",
    "_transition_edge_signals",
    "_structure_safe_without",
    "_kind_target",
    "_kind_count",
    "_candidate_move_info",
    "_cheap_feasibility_score",
    "_thermal_edge_profiles",
    "_thermal_state_proxy",
)
