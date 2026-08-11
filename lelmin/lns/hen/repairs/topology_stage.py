"""Internal HEN repair component: topology_stage."""

from __future__ import annotations

import os
from collections import Counter
from typing import Any, Sequence

from ....profiles import HENMatchSet
from ...common import finite_scores, state_key

from ..types import HENStrategyProgram

from ..physics import (
    _thermal_edge_profiles,
    _valid_hen_solve_context,
)

from .ranked import (
    _build_score_ranked_action_candidates,
)
from ._topology_stage_polish import (
    build_fixed_q_stage_polish_candidates,
)


def _build_topology_stage_topology_candidates(
    case: str,
    data: tuple[Any, ...],
    state: list[int],
    match_set: HENMatchSet,
    strategy: HENStrategyProgram | None = None,
    destroy_context: dict[str, Any] | None = None,
    exploration_history: dict[str, Any] | None = None,
    restart_counter: dict[str, int] | None = None,
    limit: int = 900,
) -> list[dict[str, Any]]:
    """Expand score-ranked topology moves with global retained-edge relayouts."""
    context = destroy_context if isinstance(destroy_context, dict) else {}
    history = exploration_history if isinstance(exploration_history, dict) else {}
    max_stage = max(1, int(match_set.max_stage))
    source_raw = context.get("source_state")
    source = (
        [max(0, min(max_stage, int(value))) for value in source_raw]
        if isinstance(source_raw, list) and len(source_raw) == len(match_set.matches)
        else [max(0, min(max_stage, int(value))) for value in state]
    )
    try:
        topology_limit = int(os.environ.get("LELMIN_HEN_TOPOLOGY_STAGE_TOPOLOGIES", "30"))
    except ValueError:
        topology_limit = 72
    topology_limit = max(12, min(180, topology_limit))
    try:
        stage_edge_limit = int(os.environ.get("LELMIN_HEN_TOPOLOGY_STAGE_EDGES", "8"))
    except ValueError:
        stage_edge_limit = 14
    stage_edge_limit = max(4, min(32, stage_edge_limit))
    try:
        stage_options_limit = int(os.environ.get("LELMIN_HEN_TOPOLOGY_STAGE_OPTIONS", "2"))
    except ValueError:
        stage_options_limit = 3
    stage_options_limit = max(1, min(6, stage_options_limit))
    try:
        topology_stage_variants = int(
            os.environ.get("LELMIN_HEN_TOPOLOGY_STAGE_VARIANTS", "2")
        )
    except ValueError:
        topology_stage_variants = 4
    topology_stage_variants = max(1, min(8, topology_stage_variants))

    base_rows = _build_score_ranked_action_candidates(
        case,
        data,
        state,
        match_set,
        strategy=strategy,
        destroy_context=context,
        exploration_history=history,
        restart_counter=restart_counter,
        limit=max(240, topology_limit * 6),
    )
    if not base_rows:
        return []
    solved = _valid_hen_solve_context(
        history.get("_solver_context"), source, len(match_set.matches)
    )
    actual_q = finite_scores(
        solved.get("actual_q") if solved is not None else None,
        len(source),
        default=0.0,
    )
    actual_area = finite_scores(
        solved.get("actual_area") if solved is not None else None,
        len(source),
        default=0.0,
    )
    actual_lmtd = finite_scores(
        solved.get("actual_lmtd") if solved is not None else None,
        len(source),
        default=0.0,
    )
    profiles = _thermal_edge_profiles(data, match_set)
    predicted_stage = [
        int(profile.get("best_stage", 1)) for profile in profiles
    ]
    area_total = max(sum(actual_area), 1e-12)
    max_area_per_heat = max(
        (
            actual_area[index] / max(actual_q[index], 1e-12)
            for index, value in enumerate(source)
            if int(value) > 0 and actual_area[index] > 0.0
        ),
        default=1.0,
    )
    max_lmtd = max(actual_lmtd, default=1.0)

    def conflict(local: Sequence[int], index: int, stage: int) -> int:
        h, c = match_set.matches[index]
        return sum(
            int(h != "HU" and h == oh) + int(c != "CU" and c == oc)
            for other, value in enumerate(local)
            if other != index
            and int(value) == int(stage)
            for oh, oc in (match_set.matches[other],)
        )

    def stage_options(local: Sequence[int], index: int) -> list[int]:
        current = int(local[index])
        predicted = max(1, min(max_stage, int(predicted_stage[index])))
        profile = profiles[index]
        best = max(1, min(max_stage, int(profile.get("best_stage", predicted))))
        candidates = set(range(1, max_stage + 1))
        margin = profile.get("stage_margin") or {}
        capacity = profile.get("stage_q_upper") or {}
        ranked = sorted(
            (stage for stage in candidates if stage != current),
            key=lambda stage: (
                0 if stage == predicted else 1,
                conflict(local, index, stage),
                -float(capacity.get(stage, 0.0)),
                -float(margin.get(stage, 0.0)),
                abs(stage - best),
                stage,
            ),
        )
        return ranked[:stage_options_limit]

    def stage_edge_priority(local: Sequence[int], index: int) -> float:
        current = int(local[index])
        predicted = max(1, min(max_stage, int(predicted_stage[index])))
        area_share = actual_area[index] / area_total
        area_per_heat = actual_area[index] / max(actual_q[index], 1e-12)
        low_lmtd = 1.0 - actual_lmtd[index] / max(max_lmtd, 1e-12)
        current_conflict = conflict(local, index, current)
        return (
            1.50 * float(predicted != current)
            + 1.10 * area_share
            + 0.80 * area_per_heat / max(max_area_per_heat, 1e-12)
            + 0.45 * max(0.0, low_lmtd)
            + 0.30 * min(3, current_conflict)
            + 0.20 * abs(predicted - current) / float(max_stage)
        )

    topology_rows: list[dict[str, Any]] = []
    topology_counts: Counter[tuple[tuple[int, ...], tuple[int, ...]]] = Counter()
    for row in base_rows:
        transition = row.get("physical_transition", {})
        signature = (
            tuple(sorted(int(index) for index in transition.get("removed_edges", []))),
            tuple(sorted(int(index) for index in transition.get("added_edges", []))),
        )
        if (
            signature not in topology_counts
            and len(topology_counts) >= topology_limit
        ):
            continue
        if topology_counts[signature] >= topology_stage_variants:
            continue
        topology_counts[signature] += 1
        topology_rows.append(row)
        if (
            len(topology_counts) >= topology_limit
            and all(value >= topology_stage_variants for value in topology_counts.values())
        ):
            break

    ranked_rows: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
    seen: set[tuple[int, ...]] = {state_key(source)}

    def add_row(
        base_row: dict[str, Any],
        candidate: Sequence[int],
        changed: Sequence[int],
        stage_rank: int,
        stage_score: float,
    ) -> None:
        local = [max(0, min(max_stage, int(value))) for value in candidate]
        key = state_key(local)
        if key in seen:
            return
        seen.add(key)
        transition = dict(base_row.get("physical_transition", {}))
        transition["phase"] = "topology_stage"
        transition["stage_changed_edges"] = [int(index) for index in changed]
        row = dict(base_row)
        base_label = str(base_row.get("label", "score_cartesian"))
        row.update(
            {
                "state": local,
                "state_key": list(key),
                "label": f"topology_stage:s{stage_rank}:{base_label}",
                "family": "topology_stage",
                "transition_score": float(base_row.get("transition_score", 0.0))
                + 0.15 * float(stage_score),
                "score_stage_change_rank": int(stage_rank),
                "physical_transition": transition,
            }
        )
        topology_rank = int(base_row.get("score_rank_product", 1))
        rank_key = (
            topology_rank * max(1, int(stage_rank)),
            len(changed),
            -float(stage_score),
            key,
        )
        ranked_rows.append((rank_key, row))

    for base_row in topology_rows:
        base = [int(value) for value in base_row["state"]]
        transition = base_row.get("physical_transition", {})
        added = {int(index) for index in transition.get("added_edges", [])}
        retained = [
            index
            for index, value in enumerate(base)
            if int(value) > 0 and int(source[index]) > 0 and index not in added
        ]
        retained.sort(key=lambda index: stage_edge_priority(base, index), reverse=True)
        retained = retained[:stage_edge_limit]
        add_row(base_row, base, [], 1, 0.0)

        single_plans: list[tuple[float, int, int]] = []
        for edge_rank, index in enumerate(retained, 1):
            priority = stage_edge_priority(base, index)
            for option_rank, stage in enumerate(stage_options(base, index), 1):
                score = priority - 0.12 * float(edge_rank - 1) - 0.08 * float(option_rank - 1)
                single_plans.append((score, index, stage))
        single_plans.sort(reverse=True)
        for stage_rank, (score, index, stage) in enumerate(single_plans[:32], 2):
            candidate = base.copy()
            candidate[index] = stage
            add_row(base_row, candidate, [index], stage_rank, score)

        pair_seed = single_plans[: min(12, len(single_plans))]
        pair_plans: list[tuple[float, int, int, int, int]] = []
        for left_pos, (left_score, left, left_stage) in enumerate(pair_seed):
            for right_score, right, right_stage in pair_seed[left_pos + 1 :]:
                if left == right:
                    continue
                pair_plans.append(
                    (left_score + right_score, left, left_stage, right, right_stage)
                )
        pair_plans.sort(reverse=True)
        for stage_rank, (score, left, left_stage, right, right_stage) in enumerate(
            pair_plans[:24], 2
        ):
            candidate = base.copy()
            candidate[left] = left_stage
            candidate[right] = right_stage
            add_row(base_row, candidate, sorted((left, right)), stage_rank, score)

    ranked_rows.sort(key=lambda item: item[0])
    return [row for _rank, row in ranked_rows[: max(1, int(limit))]]


def _build_topology_stage_candidates(
    case: str,
    data: tuple[Any, ...],
    state: list[int],
    match_set: HENMatchSet,
    strategy: HENStrategyProgram | None = None,
    destroy_context: dict[str, Any] | None = None,
    exploration_history: dict[str, Any] | None = None,
    restart_counter: dict[str, int] | None = None,
    limit: int = 900,
) -> list[dict[str, Any]]:
    """Merge topology moves with a shallow fixed-duty stage-polish lane."""
    total_limit = max(24, int(limit))
    stage_limit = max(12, min(60, total_limit // 10))
    topology_limit = max(12, total_limit - stage_limit)
    topology_rows = _build_topology_stage_topology_candidates(
        case,
        data,
        state,
        match_set,
        strategy=strategy,
        destroy_context=destroy_context,
        exploration_history=exploration_history,
        restart_counter=restart_counter,
        limit=topology_limit,
    )
    stage_rows = build_fixed_q_stage_polish_candidates(
        case,
        data,
        state,
        match_set,
        strategy=strategy,
        destroy_context=destroy_context,
        exploration_history=exploration_history,
        restart_counter=restart_counter,
        limit=stage_limit,
    )

    output: list[dict[str, Any]] = []
    seen: set[tuple[int, ...]] = set()
    # Keep the topology frontier intact. Explicit stage slots in the joint
    # evaluator can select from the appended polish lane.
    for row in topology_rows + stage_rows:
        key = state_key(row["state"])
        if key in seen:
            continue
        seen.add(key)
        output.append(row)
        if len(output) >= total_limit:
            break
    return output


__all__ = (
    "_build_topology_stage_candidates",
)
