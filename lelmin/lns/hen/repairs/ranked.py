"""Internal HEN repair component: ranked."""

from __future__ import annotations

import os
from itertools import product
from typing import Any, Sequence

from ....profiles import HENMatchSet
from ...common import finite_scores, state_key

from ..types import (
    HENStrategyProgram,
    HEN_PUBLIC_EDGE_FEATURE_NAMES,
    coverage_counts,
)

from ..physics import (
    _thermal_edge_profiles,
    _valid_hen_solve_context,
    build_hen_public_edge_features,
    pack_hen_public_physical_feature,
    unpack_hen_public_edge_quantities,
)

from ..strategy import (
    _current_repair_name,
    default_compute_neighbor_score,
)


def _build_score_ranked_action_candidates(
    case: str,
    data: tuple[Any, ...],
    state: list[int],
    match_set: HENMatchSet,
    strategy: HENStrategyProgram | None = None,
    destroy_context: dict[str, Any] | None = None,
    exploration_history: dict[str, Any] | None = None,
    restart_counter: dict[str, int] | None = None,
    limit: int = 240,
) -> list[dict[str, Any]]:
    """Combine score-ranked remove and conditional-add sets.

    Historical local improvements contain all four small action shapes:
    1x1, 1x2, 2x1 and 2x2. Sequential reroute rules only materialize a
    subset of those combinations. This pool ranks each side independently,
    then spends its finite budget on the best rank products.
    """
    del case
    context = destroy_context if isinstance(destroy_context, dict) else {}
    history = exploration_history if isinstance(exploration_history, dict) else {}
    max_stage = max(1, int(match_set.max_stage))
    source_raw = context.get("source_state")
    source = (
        [max(0, min(max_stage, int(value))) for value in source_raw]
        if isinstance(source_raw, list) and len(source_raw) == len(match_set.matches)
        else [max(0, min(max_stage, int(value))) for value in state]
    )
    profiles = _thermal_edge_profiles(data, match_set)
    solved = _valid_hen_solve_context(
        history.get("_solver_context"), source, len(match_set.matches)
    )
    score_fn = strategy.score_fn if strategy is not None else default_compute_neighbor_score
    try:
        remove_set_limit = int(os.environ.get("LELMIN_HEN_ACTION_SCORE_REMOVE_SETS", "24"))
    except ValueError:
        remove_set_limit = 24
    remove_set_limit = max(4, min(60, remove_set_limit))
    try:
        add_single_limit = int(os.environ.get("LELMIN_HEN_ACTION_SCORE_ADD_SINGLES", "24"))
    except ValueError:
        add_single_limit = 24
    add_single_limit = max(4, min(80, add_single_limit))
    try:
        add_pair_limit = int(os.environ.get("LELMIN_HEN_ACTION_SCORE_ADD_PAIRS", "60"))
    except ValueError:
        add_pair_limit = 60
    add_pair_limit = max(4, min(180, add_pair_limit))
    try:
        add_pair_width = int(os.environ.get("LELMIN_HEN_ACTION_SCORE_ADD_PAIR_WIDTH", "32"))
    except ValueError:
        add_pair_width = 32
    add_pair_width = max(8, min(60, add_pair_width))
    try:
        stage_variant_limit = int(os.environ.get("LELMIN_HEN_ACTION_SCORE_STAGE_VARIANTS", "4"))
    except ValueError:
        stage_variant_limit = 4
    stage_variant_limit = max(1, min(12, stage_variant_limit))

    def score_state(
        local: Sequence[int],
        removed: Sequence[int],
        feature_removed: Sequence[int] | None = None,
    ) -> list[float]:
        local_context = dict(context)
        local_context["source_state"] = source
        local_context["dropped"] = [int(index) for index in removed]
        feature_context = dict(local_context)
        if feature_removed is not None:
            feature_context["dropped"] = [int(index) for index in feature_removed]
        features = build_hen_public_edge_features(
            data,
            local,
            match_set,
            destroy_context=feature_context,
            source_state=source,
            physical_profiles=profiles,
            solver_context=solved,
        )
        hot_counts, cold_counts = coverage_counts(data, local, match_set.matches)
        return finite_scores(
            score_fn(
                data,
                list(local),
                match_set.matches,
                base=1.0,
                hot_counts=hot_counts,
                cold_counts=cold_counts,
                qs=match_set.qs,
                exploration_history=history,
                restart_counter=restart_counter or {"count": 0},
                max_stage=max_stage,
                match_set=match_set,
                repair_name=_current_repair_name() or "topology_stage",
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
            len(match_set.matches),
            default=0.0,
        )

    active = [index for index, value in enumerate(source) if int(value) > 0]
    inactive = [index for index, value in enumerate(source) if int(value) <= 0]
    if not active or not inactive:
        return []
    active_hint = active[0]
    second_hint = active[1] if len(active) > 1 else active_hint
    try:
        source_scores_single = score_state(
            source,
            [active_hint],
            feature_removed=[],
        )
        source_scores_pair = score_state(
            source,
            [active_hint, second_hint],
            feature_removed=[],
        )
    except Exception:
        source_scores_single = finite_scores(
            context.get("destroy_raw_scores"), len(source), 0.0
        )
        source_scores_pair = source_scores_single
    active_ranked = sorted(
        active, key=lambda index: (-source_scores_single[index], index)
    )
    active_pair_ranked = sorted(
        active, key=lambda index: (-source_scores_pair[index], index)
    )

    remove_sets: list[tuple[int, tuple[int, ...], float]] = []
    for rank, index in enumerate(active_ranked[:remove_set_limit], 1):
        remove_sets.append(
            (rank, (int(index),), float(source_scores_single[index]))
        )
    pair_candidates: list[tuple[float, tuple[int, int]]] = []
    for left_position, left in enumerate(active_pair_ranked):
        for right in active_pair_ranked[left_position + 1 :]:
            pair_candidates.append(
                (
                    float(source_scores_pair[left]) + float(source_scores_pair[right]),
                    tuple(sorted((int(left), int(right)))),
                )
            )
    pair_candidates.sort(key=lambda item: (-item[0], item[1]))
    for rank, (pair_score, pair) in enumerate(pair_candidates[:remove_set_limit], 1):
        remove_sets.append((rank, pair, pair_score))

    dropped_hint = tuple(
        sorted(
            int(index)
            for index in context.get("dropped", [])
            if 0 <= int(index) < len(source) and int(source[int(index)]) > 0
        )
    )
    if len(dropped_hint) in {1, 2}:
        hint_scores = source_scores_single if len(dropped_hint) == 1 else source_scores_pair
        remove_sets = [
            (
                1,
                dropped_hint,
                sum(float(hint_scores[index]) for index in dropped_hint),
            )
        ]

    def stage_conflict(local: Sequence[int], index: int, stage: int) -> int:
        h, c = match_set.matches[index]
        return sum(
            int(h != "HU" and h == oh) + int(c != "CU" and c == oc)
            for other, value in enumerate(local)
            if other != index
            and int(value) == int(stage)
            for oh, oc in (match_set.matches[other],)
        )

    def preferred_stages(
        local: Sequence[int], index: int, removed: Sequence[int]
    ) -> list[int]:
        profile = profiles[index]
        best = max(1, min(max_stage, int(profile.get("best_stage", 1))))
        removed_stages = {
            int(source[item]) for item in removed if int(source[item]) > 0
        }
        stages = list(range(1, max_stage + 1))
        stages.sort(
            key=lambda stage: (
                stage_conflict(local, index, stage),
                -float((profile.get("stage_q_upper") or {}).get(stage, 0.0)),
                0 if stage in removed_stages else 1,
                abs(stage - best),
                stage,
            ),
        )
        return stages[: min(3, len(stages))]

    def coverage_ok(local: Sequence[int]) -> bool:
        hot_counts, cold_counts = coverage_counts(data, local, match_set.matches)
        return all(value > 0 for value in hot_counts.values()) and all(
            value > 0 for value in cold_counts.values()
        )

    ranked_rows: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
    seen: set[tuple[int, ...]] = {state_key(source)}
    for remove_rank, removed, remove_score in remove_sets:
        damaged = source.copy()
        for index in removed:
            damaged[index] = 0
        try:
            add_scores = score_state(damaged, removed)
        except Exception:
            continue
        eligible_add = [index for index in inactive if index not in removed]
        add_ranked = sorted(eligible_add, key=lambda index: (-add_scores[index], index))
        add_sets: list[tuple[int, tuple[int, ...], float]] = []
        for rank, index in enumerate(add_ranked[:add_single_limit], 1):
            add_sets.append((rank, (int(index),), float(add_scores[index])))
        add_pairs: list[tuple[int, float, tuple[int, int]]] = []
        pair_ranked = add_ranked[:add_pair_width]
        for left_position, left in enumerate(pair_ranked):
            for right_position, right in enumerate(
                pair_ranked[left_position + 1 :], left_position + 1
            ):
                add_pairs.append(
                    (
                        (left_position + 1) * (right_position + 1),
                        -(float(add_scores[left]) + float(add_scores[right])),
                        tuple(sorted((int(left), int(right)))),
                    )
                )
        add_pairs.sort(key=lambda item: (item[0], item[1], item[2]))
        for rank, (_rank_product, negative_score, pair) in enumerate(
            add_pairs[:add_pair_limit], 1
        ):
            add_sets.append((rank, pair, -negative_score))

        for add_rank, added, add_score in add_sets:
            stage_options = [preferred_stages(damaged, index, removed) for index in added]
            stage_assignments = list(product(*stage_options))
            stage_assignments.sort(
                key=lambda assignment: (
                    sum(
                        stage_options[position].index(stage)
                        for position, stage in enumerate(assignment)
                    ),
                    assignment,
                )
            )
            for stage_rank, assignment in enumerate(
                stage_assignments[:stage_variant_limit], 1
            ):
                candidate = damaged.copy()
                for index, stage in zip(added, assignment):
                    candidate[index] = int(stage)
                key = state_key(candidate)
                if key in seen or not coverage_ok(candidate):
                    continue
                seen.add(key)
                rank_product = int(remove_rank) * int(add_rank) * int(stage_rank)
                shape = f"{len(removed)}x{len(added)}"
                stage_text = ",".join(map(str, assignment))
                row = {
                    "state": candidate,
                    "state_key": list(key),
                    "label": (
                        f"score_cartesian:{shape}:r{remove_rank}:a{add_rank}:s{stage_rank}:"
                        f"drop{','.join(map(str, removed))}:"
                        f"add{','.join(map(str, added))}:stages{stage_text}"
                    ),
                    "family": "score_cartesian",
                    "coverage_ok": True,
                    "topology_distance": len(removed) + len(added),
                    "duty_risk": 0,
                    "duty_risk_rate": 0.0,
                    "transition_score": float(remove_score + add_score),
                    "score_remove_rank": int(remove_rank),
                    "score_add_rank": int(add_rank),
                    "score_stage_rank": int(stage_rank),
                    "score_rank_product": int(rank_product),
                    "physical_transition": {
                        "phase": "score_cartesian",
                        "shape": shape,
                        "removed_edges": list(removed),
                        "added_edges": list(added),
                        "added_stages": list(assignment),
                        "stage_changed_edges": [],
                        "active_delta": len(added) - len(removed),
                    },
                }
                rank_key = (
                    int(rank_product),
                    int(remove_rank + add_rank + stage_rank),
                    len(removed) + len(added),
                    -float(remove_score + add_score),
                    removed,
                    added,
                    assignment,
                )
                ranked_rows.append((rank_key, row))

    ranked_rows.sort(key=lambda item: item[0])
    return [row for _rank, row in ranked_rows[: max(1, int(limit))]]


__all__ = (
    "_build_score_ranked_action_candidates",
)
