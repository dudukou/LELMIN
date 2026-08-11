"""Internal HEN repair component: conditional."""

from __future__ import annotations

import math
from collections import defaultdict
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

from .split_merge import (
    _build_split_merge_candidates,
)


def _build_conditional_reroute_candidates(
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
    """Build solver-backed one-to-one and two-to-two reroute steps.

    Each proposal starts from the solved source, chooses a small removal set,
    then calls the same edge score on the released-duty state to rank additions.
    No reference topology or case-specific edge identifier is used.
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
    solved = _valid_hen_solve_context(history.get("_solver_context"), source, len(source))
    if solved is None or int(solved.get("detail_edge_count", 0)) <= 0:
        return _build_split_merge_candidates(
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
    source_counts = _structure_counts(data, source, match_set.matches)
    active = [index for index, value in enumerate(source) if int(value) > 0]
    inactive_candidates = [
        index
        for index, value in enumerate(source)
        if int(value) <= 0
        and float(profiles[index].get("best_q_upper", 0.0)) > 1e-9
        and _legacy_gap(data, match_set.matches[index]) > 0.0
    ]
    score_fn = strategy.score_fn if strategy is not None else default_compute_neighbor_score

    def normalize(values: Sequence[float]) -> list[float]:
        finite = [float(value) if math.isfinite(float(value)) else 0.0 for value in values]
        low = min(finite, default=0.0)
        high = max(finite, default=0.0)
        if high - low <= 1e-12:
            return [0.5 for _ in finite]
        return [(value - low) / (high - low) for value in finite]

    source_features = build_hen_public_edge_features(
        data,
        source,
        match_set,
        source_state=source,
        physical_profiles=profiles,
        solver_context=solved,
    )
    source_hot, source_cold = coverage_counts(data, source, match_set.matches)
    source_raw_scores = finite_scores(
        score_fn(
            data,
            source,
            match_set.matches,
            base=1.0,
            hot_counts=source_hot,
            cold_counts=source_cold,
            qs=match_set.qs,
            exploration_history=history,
            restart_counter=restart_counter or {"count": 0},
            max_stage=max_stage,
            match_set=match_set,
            repair_name="conditional_reroute",
            source_state=source,
            destroy_context={"source_state": source, "dropped": []},
            physical_feature=pack_hen_public_physical_feature(
                source_features,
                destroy_context={"source_state": source, "dropped": []},
            ),
            physical_feature_names=HEN_PUBLIC_EDGE_FEATURE_NAMES,
            physical_features=source_features,
            physical_quantities=unpack_hen_public_edge_quantities(source_features),
            solver_context=solved,
        ),
        len(source),
        default=0.0,
    )
    active_normalized = normalize([source_raw_scores[index] for index in active])
    remove_score = {index: value for index, value in zip(active, active_normalized)}
    conditioned_cache: dict[tuple[int, ...], list[float]] = {}

    def conditioned_scores(removed: Sequence[int]) -> list[float]:
        key = tuple(sorted({int(index) for index in removed}))
        cached = conditioned_cache.get(key)
        if cached is not None:
            return cached
        local = source.copy()
        for index in key:
            local[index] = 0
        local_context = dict(context)
        local_context["source_state"] = source
        local_context["dropped"] = list(key)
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
                repair_name="conditional_reroute",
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
        inactive_values = [raw[index] for index in inactive_candidates]
        normalized = normalize(inactive_values)
        scores = [0.0] * len(source)
        for index, value in zip(inactive_candidates, normalized):
            scores[index] = value
        conditioned_cache[key] = scores
        return scores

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
        stage_q = profile.get("stage_q_upper") or {}
        return min(
            candidates,
            key=lambda stage: (
                stage_conflict(local, index, stage),
                -float(stage_q.get(stage, 0.0)),
                abs(stage - best),
            ),
        )

    def coverage_ok(local: Sequence[int]) -> bool:
        hot_counts, cold_counts = coverage_counts(data, local, match_set.matches)
        return all(hot_counts.values()) and all(cold_counts.values())

    total_q = max(sum(actual_q), 1e-12)
    total_area = max(sum(actual_area), 1e-12)
    area_per_heat = [
        actual_area[index] / max(actual_q[index], 1e-12) if actual_area[index] > 0.0 else 0.0
        for index in range(len(source))
    ]
    area_scale = max((area_per_heat[index] for index in active), default=1.0)

    def physical_remove_priority(index: int) -> float:
        row = source_features[index]
        return (
            1.75 * remove_score.get(index, 0.0)
            + 0.75 * float(row[18])
            + 0.40 * float(row[21])
            + 0.30 * max(0.0, float(row[6]))
            + 0.35 * area_per_heat[index] / max(area_scale, 1e-12)
            + 0.20 * actual_area[index] / total_area
        )

    seed_removed = {
        int(index)
        for index in context.get("dropped", [])
        if isinstance(index, int) and int(index) in active
    }
    forced_removed = tuple(sorted(seed_removed)) if len(seed_removed) in {1, 2} else ()
    ranked_active = sorted(active, key=physical_remove_priority, reverse=True)
    low_duty_active = sorted(active, key=lambda index: source_features[index][12])
    low_lmtd_active = sorted(active, key=lambda index: source_features[index][17])
    redundant_active = sorted(active, key=lambda index: source_features[index][6], reverse=True)
    removal_candidates = list(
        dict.fromkeys(
            list(seed_removed)
            + ranked_active[:18]
            + low_duty_active[:6]
            + low_lmtd_active[:6]
            + redundant_active[:6]
        )
    )
    rows: list[dict[str, Any]] = []
    seen: set[tuple[int, ...]] = {state_key(source)}

    def add_row(
        removed: Sequence[int],
        added: Sequence[int],
        family: str,
        label: str,
        rank: float,
        stage_polish: bool = False,
    ) -> None:
        local = source.copy()
        for index in removed:
            local[index] = 0
        for index in added:
            local[index] = preferred_stage(local, index, removed)
        changed_stages: list[int] = []
        if stage_polish:
            affected_hot = {match_set.matches[index][0] for index in added if match_set.matches[index][0] != "HU"}
            affected_cold = {match_set.matches[index][1] for index in added if match_set.matches[index][1] != "CU"}
            stagnation = int((history.get("_reference") or {}).get("stagnation_steps", 0))
            stage_budget = 3 if stagnation >= 5 else 1
            affected = [
                index
                for index, value in enumerate(local)
                if int(value) > 0
                and index not in added
                and (
                    match_set.matches[index][0] in affected_hot
                    or match_set.matches[index][1] in affected_cold
                )
            ]
            affected.sort(key=lambda index: stage_conflict(local, index, int(local[index])), reverse=True)
            for index in affected[:stage_budget]:
                stage = preferred_stage(local, index, removed)
                if stage != int(local[index]):
                    local[index] = stage
                    changed_stages.append(index)
        key = state_key(local)
        if key in seen or not coverage_ok(local):
            return
        seen.add(key)
        counts = _structure_counts(data, local, match_set.matches)
        released_q = sum(actual_q[index] for index in removed)
        estimated_q = sum(
            min(float(profiles[index].get("best_q_upper", 0.0)), released_q / max(1, len(added)))
            for index in added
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
                "topology_distance": int(len(removed) + len(added)),
                "duty_risk": int(estimated_q < 0.45 * released_q),
                "duty_risk_rate": max(0.0, 1.0 - estimated_q / max(released_q, 1e-12)),
                "transition_score": float(rank),
                "physical_transition": {
                    "phase": "sequential_reroute",
                    "process_delta": int(counts.process - source_counts.process),
                    "utility_delta": int((counts.hu + counts.cu) - (source_counts.hu + source_counts.cu)),
                    "active_delta": int(counts.active - source_counts.active),
                    "removed_edges": [int(index) for index in removed],
                    "added_edges": [int(index) for index in added],
                    "stage_changed_edges": changed_stages,
                    "removed_actual_q": float(released_q),
                    "removed_area": float(sum(actual_area[index] for index in removed)),
                    "estimated_reroute_q": float(estimated_q),
                    "estimated_reroute_fraction": min(1.0, estimated_q / max(released_q, 1e-12)),
                },
            }
        )

    if forced_removed:
        candidate_scores = conditioned_scores(forced_removed)
        removed_hot = {
            match_set.matches[index][0]
            for index in forced_removed
            if match_set.matches[index][0] != "HU"
        }
        removed_cold = {
            match_set.matches[index][1]
            for index in forced_removed
            if match_set.matches[index][1] != "CU"
        }
        # A connected local transition can use a second-order residual edge
        # which does not directly share the removed stream. Keep every
        # thermally viable inactive edge and use stream affinity as a ranking
        # signal instead of an eligibility gate.
        eligible = list(inactive_candidates)
        released_q = sum(actual_q[index] for index in forced_removed)

        def add_edge_rank(index: int) -> float:
            capacity = float(profiles[index].get("best_q_upper", 0.0))
            capacity_fit = min(capacity, released_q) / max(released_q, 1e-12)
            shared = int(
                match_set.matches[index][0] != "HU"
                and match_set.matches[index][0] in removed_hot
            ) + int(
                match_set.matches[index][1] != "CU"
                and match_set.matches[index][1] in removed_cold
            )
            margin = max(0.0, float(profiles[index].get("best_margin", 0.0)))
            return (
                2.0 * candidate_scores[index]
                + 1.25 * capacity_fit
                + 0.35 * float(shared)
                + 0.05 * min(4.0, margin / max(10.0, abs(float(data[21]))))
            )

        ranked_additions = sorted(eligible, key=lambda index: (-add_edge_rank(index), index))
        width = min(80, len(ranked_additions))
        single_specs: list[tuple[float, tuple[int, ...]]] = []
        pair_specs: list[tuple[float, tuple[int, ...]]] = []
        for index in ranked_additions:
            shape_bonus = 0.35 if len(forced_removed) == 1 else 0.0
            single_specs.append((add_edge_rank(index) + shape_bonus, (int(index),)))
        for left_position, left in enumerate(ranked_additions[:width]):
            for right in ranked_additions[left_position + 1 : width]:
                capacity = sum(
                    float(profiles[index].get("best_q_upper", 0.0))
                    for index in (left, right)
                )
                capacity_fit = min(capacity, released_q) / max(released_q, 1e-12)
                shape_bonus = 0.35 if len(forced_removed) == 2 else 0.0
                pair_specs.append(
                    (
                        add_edge_rank(left)
                        + add_edge_rank(right)
                        + 0.70 * capacity_fit
                        + shape_bonus,
                        tuple(sorted((int(left), int(right)))),
                    )
                )
        single_specs.sort(key=lambda item: (-item[0], item[1]))
        pair_specs.sort(key=lambda item: (-item[0], item[1]))
        # Preserve exchanger count in the expensive top-12 lane. This is the
        # dominant local physical move: one released unit is rerouted through
        # one replacement, while a coupled two-edge release uses a pair.
        if len(forced_removed) == 1:
            topology_specs = single_specs[:12] + pair_specs[:12]
            topology_specs += single_specs[12:] + pair_specs[12:]
        else:
            topology_specs = pair_specs[:12] + single_specs[:12]
            topology_specs += pair_specs[12:] + single_specs[12:]
        for position, (rank, added) in enumerate(topology_specs):
            add_row(
                forced_removed,
                added,
                "sequential_conditioned",
                f"sequential_conditioned:{len(forced_removed)}x{len(added)}:o{position}",
                rank,
            )
            if len(rows) >= max(1, int(limit)):
                break
        return rows[: max(1, int(limit))]

    one_step_plans: list[tuple[float, int, int, float]] = []
    for remove_index in removal_candidates:
        remove_h, remove_c = match_set.matches[remove_index]
        candidate_scores = conditioned_scores((remove_index,))
        additions = [
            index
            for index in inactive_candidates
            if match_set.matches[index][0] == remove_h or match_set.matches[index][1] == remove_c
        ]
        score_ranked = sorted(additions, key=lambda index: candidate_scores[index], reverse=True)
        capacity_ranked = sorted(
            additions,
            key=lambda index: min(
                float(profiles[index].get("best_q_upper", 0.0)),
                actual_q[remove_index],
            )
            / max(actual_q[remove_index], 1e-12),
            reverse=True,
        )
        margin_ranked = sorted(
            additions,
            key=lambda index: float(profiles[index].get("best_margin", 0.0)),
            reverse=True,
        )
        selected_additions = list(
            dict.fromkeys(score_ranked[:8] + capacity_ranked[:4] + margin_ranked[:4])
        )
        for add_index in selected_additions:
            capacity = float(profiles[add_index].get("best_q_upper", 0.0))
            fit = min(capacity, actual_q[remove_index]) / max(actual_q[remove_index], 1e-12)
            if fit < 0.20:
                continue
            utility_shift = float(
                _edge_kind(match_set.matches[remove_index]) != "process"
                and _edge_kind(match_set.matches[add_index]) == "process"
            )
            rank = (
                physical_remove_priority(remove_index)
                + 1.65 * candidate_scores[add_index]
                + 1.50 * fit
                + 0.70 * utility_shift
                + 0.15 * actual_q[remove_index] / total_q
            )
            one_step_plans.append((rank, remove_index, add_index, fit))
    one_step_plans.sort(reverse=True)
    plans_by_remove: defaultdict[int, list[tuple[float, int, int, float]]] = defaultdict(list)
    for plan in one_step_plans:
        plans_by_remove[plan[1]].append(plan)
    selected_one_steps: list[tuple[float, int, int, float]] = []
    selected_one_keys: set[tuple[int, int]] = set()
    for position in range(3):
        for remove_index in removal_candidates:
            local_plans = plans_by_remove.get(remove_index, [])
            if position >= len(local_plans):
                continue
            plan = local_plans[position]
            selected_one_steps.append(plan)
            selected_one_keys.add((plan[1], plan[2]))
    for plan in one_step_plans:
        if len(selected_one_steps) >= 120:
            break
        if (plan[1], plan[2]) not in selected_one_keys:
            selected_one_steps.append(plan)
            selected_one_keys.add((plan[1], plan[2]))
    selected_one_steps.sort(reverse=True)
    for position, (rank, remove_index, add_index, capacity_fit) in enumerate(selected_one_steps):
        add_row(
            [remove_index],
            [add_index],
            "sequential_swap",
            f"sequential_swap:o{position}",
            rank,
        )
        add_row(
            [remove_index],
            [add_index],
            "sequential_stage",
            f"sequential_stage:o{position}",
            rank + 0.10,
            stage_polish=True,
        )

    pair_plans: list[tuple[float, int, int, int, int]] = []
    pair_seed = selected_one_steps[:24]
    for left_position, (left_rank, left_remove, left_add, left_fit) in enumerate(pair_seed):
        for right_rank, right_remove, right_add, right_fit in pair_seed[left_position + 1 :]:
            if left_remove == right_remove or left_add == right_add:
                continue
            removed = (left_remove, right_remove)
            pair_scores = conditioned_scores(removed)
            pair_rank = (
                0.55 * (left_rank + right_rank)
                + 0.85 * (pair_scores[left_add] + pair_scores[right_add])
                + 0.45 * (left_fit + right_fit)
            )
            pair_plans.append((pair_rank, left_remove, right_remove, left_add, right_add))
    pair_plans.sort(reverse=True)
    for position, (rank, left_remove, right_remove, left_add, right_add) in enumerate(pair_plans[:54]):
        add_row(
            [left_remove, right_remove],
            [left_add, right_add],
            "sequential_pair",
            f"sequential_pair:o{position}",
            rank,
            stage_polish=True,
        )

    rows.sort(
        key=lambda row: (
            -float(row.get("transition_score", 0.0)),
            float(row.get("duty_risk_rate", 1.0)),
        )
    )
    diverse: list[dict[str, Any]] = []
    diverse_keys: set[tuple[int, ...]] = set()
    grouped: defaultdict[tuple[int, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        signature = tuple(sorted(row["physical_transition"]["removed_edges"]))
        grouped[signature].append(row)
    for position in range(2):
        for signature in sorted(grouped, key=lambda key: -grouped[key][0]["transition_score"]):
            local_rows = grouped[signature]
            if position >= len(local_rows) or len(diverse) >= int(limit):
                continue
            row = local_rows[position]
            diverse.append(row)
            diverse_keys.add(tuple(row["state_key"]))
    for row in rows:
        if len(diverse) >= int(limit):
            break
        key = tuple(row["state_key"])
        if key not in diverse_keys:
            diverse.append(row)
            diverse_keys.add(key)
    return diverse[: max(1, int(limit))]


__all__ = (
    "_build_conditional_reroute_candidates",
)
