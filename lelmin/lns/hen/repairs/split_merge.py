"""Internal HEN repair component: split_merge."""

from __future__ import annotations

import math
from typing import Any, Sequence

from ....profiles import HENMatchSet
from ...common import finite_scores, state_key

from ..types import (
    HENStrategyProgram,
    HEN_PUBLIC_EDGE_FEATURE_NAMES,
    coverage_counts,
)

from ..physics import (
    _edge_kind,
    _legacy_gap,
    _stream_duties,
    _structure_counts,
    _thermal_edge_profiles,
    _valid_hen_solve_context,
    build_hen_public_edge_features,
    pack_hen_public_physical_feature,
    unpack_hen_public_edge_quantities,
)

from ..strategy import (
    default_compute_neighbor_score,
)

from .foundation import (
    _build_physical_context_candidates,
)


def _build_split_merge_candidates(
    case: str,
    data: tuple[Any, ...],
    state: list[int],
    match_set: HENMatchSet,
    strategy: HENStrategyProgram | None = None,
    destroy_context: dict[str, Any] | None = None,
    exploration_history: dict[str, Any] | None = None,
    restart_counter: dict[str, int] | None = None,
    limit: int = 180,
) -> list[dict[str, Any]]:
    """Build actual-duty remove-and-reroute neighborhoods.

    A compression move removes two solved exchangers whose hot-side and
    cold-side duties can be joined by one inactive process match. Utility
    reroutes replace one active utility exchanger with one process match.
    The NLP remains responsible for the final heat allocation.
    """
    context = destroy_context if isinstance(destroy_context, dict) else {}
    history = exploration_history if isinstance(exploration_history, dict) else {}
    max_stage = max(1, int(match_set.max_stage))
    source_raw = context.get("source_state")
    source = (
        [max(0, min(max_stage, int(value))) for value in source_raw]
        if isinstance(source_raw, list) and len(source_raw) == len(match_set.matches)
        else [max(0, min(max_stage, int(value))) for value in state]
    )
    solved = _valid_hen_solve_context(history.get("_solver_context"), source, len(match_set.matches))
    if solved is None or int(solved.get("detail_edge_count", 0)) <= 0:
        return _build_physical_context_candidates(
            case,
            data,
            state,
            match_set,
            strategy=strategy,
            destroy_context=context,
            exploration_history=history,
            restart_counter=restart_counter,
            limit=limit,
        )

    profiles = _thermal_edge_profiles(data, match_set)
    actual_q = finite_scores(solved.get("actual_q"), len(source), default=0.0)
    actual_area = finite_scores(solved.get("actual_area"), len(source), default=0.0)
    raw_scores = context.get("destroy_raw_scores")
    if not isinstance(raw_scores, list) or len(raw_scores) != len(source):
        raw_scores = context.get("destroy_scores")
    edge_scores = finite_scores(raw_scores, len(source), default=0.0)
    hot_loads, cold_loads = _stream_duties(data)
    source_counts = _structure_counts(data, source, match_set.matches)
    coverage_floor = max(1, len(data[0]), len(data[4]))
    total_q = max(1e-12, sum(actual_q))
    total_area = max(1e-12, sum(actual_area))
    active = [index for index, value in enumerate(source) if int(value) > 0]
    inactive_process = [
        index
        for index, value in enumerate(source)
        if int(value) <= 0
        and _edge_kind(match_set.matches[index]) == "process"
        and float(profiles[index].get("best_q_upper", 0.0)) > 1e-9
        and _legacy_gap(data, match_set.matches[index]) > 0.0
    ]

    def normalize(values: Sequence[float]) -> list[float]:
        finite = [float(value) if math.isfinite(float(value)) else 0.0 for value in values]
        low = min(finite, default=0.0)
        high = max(finite, default=0.0)
        span = high - low
        if span <= 1e-12:
            return [0.5 for _ in finite]
        return [(value - low) / span for value in finite]

    normalized_scores = normalize(edge_scores)
    score_fn = strategy.score_fn if strategy is not None else default_compute_neighbor_score
    conditional_score_cache: dict[tuple[int, ...], list[float]] = {}

    def conditional_add_scores(removed: Sequence[int]) -> list[float]:
        """Score additions against the duties released by this removal set."""
        removed_key = tuple(sorted({int(index) for index in removed}))
        cached = conditional_score_cache.get(removed_key)
        if cached is not None:
            return cached
        local = source.copy()
        for index in removed_key:
            local[index] = 0
        local_context = dict(context)
        local_context["source_state"] = source
        local_context["dropped"] = list(removed_key)
        try:
            features = build_hen_public_edge_features(
                data,
                local,
                match_set,
                destroy_context=local_context,
                source_state=source,
                physical_profiles=profiles,
                solver_context=solved,
            )
            hot_counts, cold_counts = coverage_counts(data, local, match_set.matches)
            raw = finite_scores(
                score_fn(
                    data,
                    local,
                    match_set.matches,
                    base=1.0,
                    hot_counts=hot_counts,
                    cold_counts=cold_counts,
                    qs=match_set.qs,
                    exploration_history=history,
                    restart_counter=restart_counter or {"count": 0},
                    max_stage=max_stage,
                    match_set=match_set,
                    repair_name="split_merge",
                    source_state=source,
                    destroy_context=local_context,
                    physical_feature=pack_hen_public_physical_feature(
                        features,
                        destroy_context=local_context,
                    ),
                    physical_feature_names=HEN_PUBLIC_EDGE_FEATURE_NAMES,
                    physical_features=features,
                    physical_quantities=unpack_hen_public_edge_quantities(features),
                    solver_context=solved,
                ),
                len(source),
                default=0.0,
            )
            inactive_values = [raw[index] for index in inactive_process]
            normalized_inactive = normalize(inactive_values)
            scores = normalized_scores.copy()
            for index, value in zip(inactive_process, normalized_inactive):
                scores[index] = value
        except Exception:
            scores = normalized_scores.copy()
        conditional_score_cache[removed_key] = scores
        return scores

    def stream_scale(index: int) -> float:
        h, c = match_set.matches[index]
        if h == "HU":
            return max(float(cold_loads.get(str(c), 0.0)), 1e-12)
        if c == "CU":
            return max(float(hot_loads.get(str(h), 0.0)), 1e-12)
        return max(
            min(float(hot_loads.get(str(h), 0.0)), float(cold_loads.get(str(c), 0.0))),
            1e-12,
        )

    area_per_heat = [
        actual_area[index] / max(actual_q[index], 1e-12)
        if actual_area[index] > 0.0
        else 0.0
        for index in range(len(source))
    ]
    area_scale = max((area_per_heat[index] for index in active), default=1.0)

    def remove_priority(index: int) -> float:
        kind = _edge_kind(match_set.matches[index])
        q_fraction = actual_q[index] / stream_scale(index)
        return (
            1.25 * normalized_scores[index]
            + 1.10 * actual_area[index] / total_area
            + 0.75 * area_per_heat[index] / max(area_scale, 1e-12)
            + 0.65 * float(kind in {"hu", "cu"})
            + 0.35 * max(0.0, 1.0 - q_fraction / 0.08)
        )

    def stage_conflict(local: Sequence[int], index: int, stage: int) -> int:
        h, c = match_set.matches[index]
        conflict = 0
        for other, value in enumerate(local):
            if other == index or int(value) != int(stage):
                continue
            oh, oc = match_set.matches[other]
            conflict += int(h != "HU" and h == oh)
            conflict += int(c != "CU" and c == oc)
        return conflict

    def preferred_stage(local: Sequence[int], index: int, removed: Sequence[int]) -> int:
        profile = profiles[index]
        best = max(1, min(max_stage, int(profile.get("best_stage", 1))))
        candidates = {best, max(1, best - 1), min(max_stage, best + 1)}
        candidates.update(int(source[item]) for item in removed if int(source[item]) > 0)
        return min(
            candidates,
            key=lambda stage: (
                stage_conflict(local, index, stage),
                -float((profile.get("stage_q_upper") or {}).get(stage, 0.0)),
                abs(stage - best),
            ),
        )

    def coverage_ok(local: Sequence[int]) -> bool:
        hot_counts, cold_counts = coverage_counts(data, local, match_set.matches)
        return all(value > 0 for value in hot_counts.values()) and all(value > 0 for value in cold_counts.values())

    rows: list[dict[str, Any]] = []
    seen: set[tuple[int, ...]] = {state_key(source)}

    def add_row(
        removed: Sequence[int],
        added: Sequence[int],
        family: str,
        label: str,
        estimated_reroute_q: float,
        rank: float,
        residual_support: float = 1.0,
    ) -> None:
        local = source.copy()
        for index in removed:
            local[index] = 0
        for index in added:
            local[index] = preferred_stage(local, index, removed)
        key = state_key(local)
        if key in seen or sum(int(value) > 0 for value in local) < coverage_floor or not coverage_ok(local):
            return
        seen.add(key)
        counts = _structure_counts(data, local, match_set.matches)
        removed_q = sum(actual_q[index] for index in removed)
        removed_area = sum(actual_area[index] for index in removed)
        removed_utility = sum(
            actual_q[index]
            for index in removed
            if _edge_kind(match_set.matches[index]) in {"hu", "cu"}
        )
        active_delta = int(counts.active - source_counts.active)
        reroute_fraction = min(
            1.0,
            float(len(removed)) * float(estimated_reroute_q) / max(removed_q, 1e-12),
        )
        rows.append(
            {
                "state": local,
                "state_key": list(key),
                "label": label,
                "family": family,
                "coverage_ok": True,
                "active": int(counts.active),
                "process": int(counts.process),
                "hu": int(counts.hu),
                "cu": int(counts.cu),
                "active_distance": abs(active_delta),
                "topology_distance": int(len(removed) + len(added)),
                "duty_risk": int(reroute_fraction < 0.45),
                "duty_risk_rate": max(0.0, 1.0 - reroute_fraction),
                "transition_score": float(rank + 1.15 * max(0, -active_delta)),
                "physical_transition": {
                    "phase": "remove_and_reroute",
                    "process_delta": int(counts.process - source_counts.process),
                    "utility_delta": int(
                        (counts.hu + counts.cu) - (source_counts.hu + source_counts.cu)
                    ),
                    "active_delta": active_delta,
                    "removed_edges": [int(index) for index in removed],
                    "added_edges": [int(index) for index in added],
                    "removed_actual_q": float(removed_q),
                    "removed_utility_q": float(removed_utility),
                    "removed_area": float(removed_area),
                    "estimated_reroute_q": float(estimated_reroute_q),
                    "estimated_reroute_fraction": float(reroute_fraction),
                    "residual_support": float(residual_support),
                },
            }
        )

    # Two solved units can be compressed into one process match when one
    # removal frees the candidate hot stream and the other frees its cold stream.
    compression_plans: list[tuple[float, int, int, int, float, float]] = []
    positive_active = [index for index in active if actual_q[index] > 1e-9]
    for add_index in inactive_process:
        add_h, add_c = match_set.matches[add_index]
        capacity = max(0.0, float(profiles[add_index].get("best_q_upper", 0.0)))
        hot_side = [index for index in positive_active if match_set.matches[index][0] == add_h]
        cold_side = [index for index in positive_active if match_set.matches[index][1] == add_c]
        hot_side = sorted(hot_side, key=remove_priority, reverse=True)[:5]
        cold_side = sorted(cold_side, key=remove_priority, reverse=True)[:5]
        for hot_remove in hot_side:
            for cold_remove in cold_side:
                if hot_remove == cold_remove:
                    continue
                reroute_q = min(capacity, actual_q[hot_remove], actual_q[cold_remove])
                balance = min(actual_q[hot_remove], actual_q[cold_remove]) / max(
                    actual_q[hot_remove], actual_q[cold_remove], 1e-12
                )
                fit = reroute_q / max(actual_q[hot_remove], actual_q[cold_remove], 1e-12)
                if fit < 0.18:
                    continue
                utility_pair = float(
                    _edge_kind(match_set.matches[hot_remove]) == "cu"
                    and _edge_kind(match_set.matches[cold_remove]) == "hu"
                )
                orphan_cold = match_set.matches[hot_remove][1]
                orphan_hot = match_set.matches[cold_remove][0]
                if orphan_cold == "CU":
                    cold_support = 1.0
                else:
                    cold_support = min(
                        1.0,
                        max(
                            (
                                actual_q[index] / max(actual_q[hot_remove], 1e-12)
                                for index in positive_active
                                if index not in {hot_remove, cold_remove}
                                and match_set.matches[index][1] == orphan_cold
                            ),
                            default=0.0,
                        ),
                    )
                if orphan_hot == "HU":
                    hot_support = 1.0
                else:
                    hot_support = min(
                        1.0,
                        max(
                            (
                                actual_q[index] / max(actual_q[cold_remove], 1e-12)
                                for index in positive_active
                                if index not in {hot_remove, cold_remove}
                                and match_set.matches[index][0] == orphan_hot
                            ),
                            default=0.0,
                        ),
                    )
                residual_support = min(hot_support, cold_support)
                add_score = conditional_add_scores((hot_remove, cold_remove))[add_index]
                rank = (
                    remove_priority(hot_remove)
                    + remove_priority(cold_remove)
                    + 1.40 * add_score
                    + 1.80 * fit
                    + 0.70 * balance
                    + 1.10 * utility_pair
                    + 1.60 * residual_support
                )
                compression_plans.append(
                    (rank, hot_remove, cold_remove, add_index, reroute_q, residual_support)
                )
    compression_plans.sort(reverse=True)
    for position, (rank, hot_remove, cold_remove, add_index, reroute_q, residual_support) in enumerate(
        compression_plans[:48]
    ):
        add_row(
            [hot_remove, cold_remove],
            [add_index],
            "reroute_compression",
            f"reroute_compression:o{position}",
            reroute_q,
            rank,
            residual_support,
        )

    # Replace an active utility exchanger by a process match incident to the
    # same process stream. This preserves unit count while attacking utility TAC.
    utility_plans: list[tuple[float, int, int, float]] = []
    for add_index in inactive_process:
        add_h, add_c = match_set.matches[add_index]
        capacity = max(0.0, float(profiles[add_index].get("best_q_upper", 0.0)))
        for remove_index in positive_active:
            remove_h, remove_c = match_set.matches[remove_index]
            kind = _edge_kind((remove_h, remove_c))
            if not ((kind == "cu" and remove_h == add_h) or (kind == "hu" and remove_c == add_c)):
                continue
            reroute_q = min(capacity, actual_q[remove_index])
            fit = reroute_q / max(actual_q[remove_index], 1e-12)
            if fit < 0.20:
                continue
            add_score = conditional_add_scores((remove_index,))[add_index]
            rank = (
                1.30 * remove_priority(remove_index)
                + 1.50 * add_score
                + 2.10 * fit
                + 0.80 * actual_q[remove_index] / total_q
            )
            utility_plans.append((rank, remove_index, add_index, reroute_q))
    utility_plans.sort(reverse=True)
    for position, (rank, remove_index, add_index, reroute_q) in enumerate(utility_plans[:36]):
        add_row(
            [remove_index],
            [add_index],
            "utility_reroute",
            f"utility_reroute:o{position}",
            reroute_q,
            rank,
        )

    # Area-heavy one-for-one alternatives provide a conservative path when a
    # direct two-to-one compression is thermally too aggressive.
    area_candidates = sorted(
        [index for index in positive_active if actual_area[index] > 0.0],
        key=lambda index: (area_per_heat[index], remove_priority(index)),
        reverse=True,
    )[:10]
    for remove_index in area_candidates:
        remove_h, remove_c = match_set.matches[remove_index]
        alternatives = [
            index
            for index in inactive_process
            if match_set.matches[index][0] == remove_h or match_set.matches[index][1] == remove_c
        ]
        alternatives.sort(
            key=lambda index: (
                conditional_add_scores((remove_index,))[index]
                + min(
                    float(profiles[index].get("best_q_upper", 0.0)),
                    actual_q[remove_index],
                )
                / max(actual_q[remove_index], 1e-12)
            ),
            reverse=True,
        )
        for add_index in alternatives[:3]:
            reroute_q = min(
                float(profiles[add_index].get("best_q_upper", 0.0)),
                actual_q[remove_index],
            )
            fit = reroute_q / max(actual_q[remove_index], 1e-12)
            if fit < 0.25:
                continue
            add_score = conditional_add_scores((remove_index,))[add_index]
            rank = remove_priority(remove_index) + add_score + 1.25 * fit
            add_row(
                [remove_index],
                [add_index],
                "area_reroute",
                f"area_reroute:r{remove_index}:a{add_index}",
                reroute_q,
                rank,
            )

    rows.sort(
        key=lambda row: (
            -int(row.get("physical_transition", {}).get("active_delta", 0) < 0),
            -float(row.get("transition_score", 0.0)),
            float(row.get("duty_risk_rate", 1.0)),
        )
    )

    inherited = _build_physical_context_candidates(
        case,
        data,
        state,
        match_set,
        strategy=strategy,
        destroy_context=context,
        exploration_history=history,
        restart_counter=restart_counter,
        limit=max(24, int(limit)),
    )
    for row in inherited:
        candidate = row.get("state")
        if not isinstance(candidate, list):
            continue
        key = state_key(candidate)
        if key in seen:
            continue
        seen.add(key)
        rows.append(row)
    return rows[: max(1, int(limit))]


__all__ = (
    "_build_split_merge_candidates",
)
