"""Internal HEN repair component: portfolio."""

from __future__ import annotations

import math
import os
import time
from collections import Counter, defaultdict
from typing import Any, Callable, Optional, Sequence

from ....profiles import HENMatchSet
from ...common import state_key

from ..types import HENStrategyProgram

from ..physics import (
    _expand_hen_action_stage_rows,
    _rank_hen_action_rows,
    _search_objective_value,
    _structural_infeasibility_score,
    _structure_targets,
)

from ..evaluation import (
    _record_counter,
    evaluate_filtered_candidate_state,
)

from .split_merge import (
    _build_split_merge_candidates,
)

from .conditional import (
    _build_conditional_reroute_candidates,
)

from .topology_stage import (
    _build_topology_stage_candidates,
)

from .coupled import (
    _build_coupled_reroute_candidates,
)


def _select_chain_reroute_candidates(
    rows: Sequence[dict[str, Any]],
    budget: int,
    matches: Sequence[tuple[str, str]] | None = None,
) -> list[dict[str, Any]]:
    """Keep strong chain moves while covering distinct reroute structures.

    A chain pool contains many near-duplicates built from the same parent
    moves.  The NLP budget is more useful when it covers different removed
    edges, added edges, chain shapes, and affected process streams.
    """
    limit = max(0, int(budget))
    if limit <= 0:
        return []

    def transition_sets(
        row: dict[str, Any],
    ) -> tuple[frozenset[int], frozenset[int]]:
        transition = row.get("physical_transition") or {}
        return (
            frozenset(int(index) for index in transition.get("removed_edges", [])),
            frozenset(int(index) for index in transition.get("added_edges", [])),
        )

    def stream_tokens(indices: frozenset[int]) -> frozenset[tuple[str, str]]:
        if matches is None:
            return frozenset()
        tokens: set[tuple[str, str]] = set()
        for index in indices:
            if not 0 <= int(index) < len(matches):
                continue
            hot, cold = matches[int(index)]
            if hot != "HU":
                tokens.add(("hot", str(hot)))
            if cold != "CU":
                tokens.add(("cold", str(cold)))
        return frozenset(tokens)

    def jaccard_distance(left: frozenset[Any], right: frozenset[Any]) -> float:
        union = left | right
        if not union:
            return 0.0
        return 1.0 - float(len(left & right)) / float(len(union))

    ordered = sorted(
        (row for row in rows if str(row.get("family")) == "chain_reroute"),
        key=lambda row: (
            -float(row.get("physical_feasibility_score") or 0.0),
            -float(row.get("stream_balance_fit") or 0.0),
            -float(row.get("temperature_fit") or 0.0),
            float(row.get("stage_conflict") or 0.0),
            -float(
                row.get("transition_score_density")
                or float(row.get("transition_score") or 0.0)
                / float(max(1, int(row.get("topology_distance") or 0)))
            ),
            float(row.get("duty_risk_rate") or 0.0),
            -float(row.get("transition_score") or 0.0),
            int(row.get("topology_distance") or 0),
            tuple(row.get("state_key") or state_key(row["state"])),
        ),
    )
    unique: list[dict[str, Any]] = []
    seen_signatures: set[tuple[frozenset[int], frozenset[int]]] = set()
    for row in ordered:
        signature = transition_sets(row)
        if not all(signature) or signature in seen_signatures:
            continue
        seen_signatures.add(signature)
        unique.append(row)
    if len(unique) <= limit:
        selected = list(unique)
        selected_keys = {state_key(row["state"]) for row in selected}
        for row in ordered:
            key = state_key(row["state"])
            if key in selected_keys:
                continue
            selected.append(row)
            selected_keys.add(key)
            if len(selected) >= limit:
                break
        return selected

    rank = {id(row): position for position, row in enumerate(unique)}
    features = {
        id(row): {
            "removed": transition_sets(row)[0],
            "added": transition_sets(row)[1],
            "changed": transition_sets(row)[0] | transition_sets(row)[1],
            "streams": stream_tokens(transition_sets(row)[0] | transition_sets(row)[1]),
        }
        for row in unique
    }
    selected: list[dict[str, Any]] = []
    selected_ids: set[int] = set()

    def append(row: dict[str, Any]) -> None:
        if id(row) not in selected_ids and len(selected) < limit:
            selected.append(row)
            selected_ids.add(id(row))

    # Preserve a small exploitation lane for the strongest score-ranked moves.
    for row in unique[: min(2, limit)]:
        append(row)

    # Probe a small rank lattice so that the chain can use second-choice add
    # edges and medium-ranked removals instead of repeatedly composing only
    # the same rank-1 parents.  The lattice mirrors the small LNS rank bands.
    rank_targets = (
        ((2, 3), (1, 1)),
        ((4, 6), (1, 2)),
        ((6, 8), (1, 2)),
        ((2, 8), (1, 2)),
    )
    for remove_target, add_target in rank_targets:
        ranked_rows = []
        for row in unique:
            transition = row.get("physical_transition") or {}
            remove_ranks = sorted(
                int(value)
                for value in transition.get("parent_remove_ranks", [])
            )
            add_ranks = sorted(
                int(value) for value in transition.get("parent_add_ranks", [])
            )
            if len(remove_ranks) != 2 or len(add_ranks) != 2:
                continue
            distance = sum(
                abs(value - target)
                for value, target in zip(remove_ranks, remove_target)
            ) + sum(
                abs(value - target)
                for value, target in zip(add_ranks, add_target)
            )
            row_features = features[id(row)]
            ranked_rows.append(
                (
                    int(distance),
                    len(row_features["changed"]),
                    rank[id(row)],
                    row,
                )
            )
        if ranked_rows:
            append(min(ranked_rows, key=lambda item: item[:3])[3])
        if len(selected) >= limit:
            return selected

    # Ensure the solver sees several balanced and unbalanced chain sizes.
    represented_shapes = {
        (len(features[id(row)]["removed"]), len(features[id(row)]["added"]))
        for row in selected
    }
    shape_representatives: list[dict[str, Any]] = []
    for row in unique:
        row_features = features[id(row)]
        shape = (len(row_features["removed"]), len(row_features["added"]))
        if shape in represented_shapes:
            continue
        represented_shapes.add(shape)
        shape_representatives.append(row)
    for row in shape_representatives[: min(2, max(0, limit - len(selected)))]:
        append(row)

    # Fill the rest with a score-aware max-min coverage rule.  This remains
    # deterministic and only uses public topology/stream information.
    denominator = max(1, len(unique) - 1)
    while len(selected) < limit:
        best_row: dict[str, Any] | None = None
        best_key: tuple[float, float, int] | None = None
        selected_shapes = {
            (len(features[id(row)]["removed"]), len(features[id(row)]["added"]))
            for row in selected
        }
        for row in unique:
            if id(row) in selected_ids:
                continue
            row_features = features[id(row)]
            distances = []
            for chosen in selected:
                chosen_features = features[id(chosen)]
                distances.append(
                    0.34
                    * jaccard_distance(
                        row_features["changed"], chosen_features["changed"]
                    )
                    + 0.22
                    * jaccard_distance(
                        row_features["removed"], chosen_features["removed"]
                    )
                    + 0.22
                    * jaccard_distance(
                        row_features["added"], chosen_features["added"]
                    )
                    + 0.22
                    * jaccard_distance(
                        row_features["streams"], chosen_features["streams"]
                    )
                )
            diversity = min(distances, default=1.0)
            rank_quality = 1.0 - float(rank[id(row)]) / float(denominator)
            shape = (len(row_features["removed"]), len(row_features["added"]))
            shape_bonus = 0.08 if shape not in selected_shapes else 0.0
            risk = max(0.0, min(1.0, float(row.get("duty_risk_rate") or 0.0)))
            objective = (
                0.28 * rank_quality
                + 0.42 * diversity
                + 0.30 * max(
                    0.0,
                    min(1.0, float(row.get("physical_feasibility_score") or 0.0)),
                )
                + shape_bonus
                - 0.10 * risk
            )
            candidate_key = (objective, rank_quality, -rank[id(row)])
            if best_key is None or candidate_key > best_key:
                best_key = candidate_key
                best_row = row
        if best_row is None:
            break
        append(best_row)
    if len(selected) < limit:
        selected_keys = {state_key(row["state"]) for row in selected}
        for row in ordered:
            key = state_key(row["state"])
            if key in selected_keys:
                continue
            selected.append(row)
            selected_keys.add(key)
            if len(selected) >= limit:
                break
    return selected


def build_hen_repair_candidates(
    repair_name: str,
    case: str,
    data: tuple[Any, ...],
    state: list[int],
    match_set: HENMatchSet,
    *,
    strategy: HENStrategyProgram | None = None,
    destroy_context: dict[str, Any] | None = None,
    exploration_history: dict[str, Any] | None = None,
    restart_counter: dict[str, int] | None = None,
    limit: int = 180,
) -> list[dict[str, Any]]:
    """Build candidates for a public HEN repair or an optional backend variant."""
    if str(repair_name) == "topology_stage_baron":
        from .baron import build_baron_topology_stage_candidates

        return build_baron_topology_stage_candidates(
            case,
            data,
            state,
            match_set,
            strategy=strategy,
            destroy_context=destroy_context,
            exploration_history=exploration_history,
            restart_counter=restart_counter,
            limit=limit,
        )
    builders = {
        "conditional_reroute": _build_conditional_reroute_candidates,
        "split_merge": _build_split_merge_candidates,
        "coupled_reroute": _build_coupled_reroute_candidates,
        "topology_stage": _build_topology_stage_candidates,
    }
    try:
        builder = builders[str(repair_name)]
    except KeyError as exc:
        allowed = ", ".join((*builders, "topology_stage_baron"))
        raise ValueError(
            f"unknown HEN repair {repair_name!r}; choose one of: {allowed}"
        ) from exc
    return builder(
        case,
        data,
        state,
        match_set,
        strategy=strategy,
        destroy_context=destroy_context,
        exploration_history=exploration_history,
        restart_counter=restart_counter,
        limit=limit,
    )


def _evaluate_joint_candidate_pool(
    case: str,
    data: tuple[Any, ...],
    match_set: HENMatchSet,
    source: Sequence[int],
    rows: Sequence[dict[str, Any]],
    cache: dict[tuple[int, ...], Optional[float]],
    eval_counters: dict[str, int],
    state_time_limit_s: float | None,
    max_evals: int,
    deadline: float | None = None,
    solve_context_cache: dict[tuple[int, ...], dict[str, Any]] | None = None,
    repair_name: str | None = None,
    score_fn: Callable | None = None,
) -> tuple[list[int], dict[str, Any]]:
    """Evaluate a novel, family-diverse candidate subset through one cache."""
    source_state = [int(value) for value in source]
    source_key = state_key(source_state)
    source_tac = cache.get(source_key)
    _record_counter(eval_counters, "repair_pool_calls")
    _record_counter(eval_counters, "repair_candidates_generated", len(rows))

    novel: list[dict[str, Any]] = []
    local_seen: set[tuple[int, ...]] = set()
    duplicate_count = 0
    active_cap_rejected = 0
    active_cap_policy = os.environ.get("LELMIN_HEN_ACTIVE_CAP_POLICY", "0").strip().lower()
    active_cap_enabled = active_cap_policy in {
        "1",
        "true",
        "yes",
        "on",
        "physical",
        "portfolio",
    }
    source_active_count = sum(int(value) > 0 for value in source_state)
    active_cap = int(_structure_targets(data, match_set).upper_active)
    margin_setting = os.environ.get("LELMIN_HEN_ACTIVE_CAP_MARGIN", "0").strip().lower()
    if active_cap_policy == "portfolio":
        if str(repair_name) in {"conditional_reroute", "split_merge"}:
            active_cap_margin = 0
        elif str(repair_name) in {"coupled_reroute", "topology_stage"}:
            active_cap_margin = min(6, max(2, int(math.ceil(0.10 * active_cap))))
        else:
            active_cap_enabled = False
            active_cap_margin = 0
    elif margin_setting in {"adaptive", "physical"}:
        active_cap_margin = min(6, max(2, int(math.ceil(0.10 * active_cap))))
    else:
        try:
            active_cap_margin = max(0, min(8, int(margin_setting)))
        except ValueError:
            active_cap_margin = 0
    allowed_active = max(active_cap + active_cap_margin, source_active_count)
    for row in rows:
        candidate = row.get("state")
        if not isinstance(candidate, list) or len(candidate) != len(match_set.matches):
            continue
        if active_cap_enabled and sum(int(value) > 0 for value in candidate) > allowed_active:
            active_cap_rejected += 1
            continue
        key = state_key(candidate)
        if key == source_key or key in local_seen or key in cache:
            duplicate_count += 1
            continue
        local_seen.add(key)
        novel.append(row)
    source_context = (
        solve_context_cache.get(source_key)
        if isinstance(solve_context_cache, dict)
        else None
    )
    action_stage_beam_enabled = os.environ.get(
        "LELMIN_HEN_ACTION_STAGE_BEAM", "1"
    ).strip().lower() not in {"0", "false", "no", "off"}
    action_stage_rows = (
        _expand_hen_action_stage_rows(
            data,
            source_state,
            match_set,
            novel,
            source_context,
            score_fn=score_fn,
        )
        if action_stage_beam_enabled
        else []
    )
    action_stage_added = 0
    for row in action_stage_rows:
        candidate = row.get("state")
        if not isinstance(candidate, list) or len(candidate) != len(match_set.matches):
            continue
        if active_cap_enabled and sum(int(value) > 0 for value in candidate) > allowed_active:
            active_cap_rejected += 1
            continue
        key = state_key(candidate)
        if key == source_key or key in local_seen or key in cache:
            duplicate_count += 1
            continue
        local_seen.add(key)
        novel.append(row)
        action_stage_added += 1
    _record_counter(
        eval_counters,
        "unified_action_stage_candidates_generated",
        action_stage_added,
    )
    _record_counter(eval_counters, "repair_candidates_duplicate", duplicate_count)
    _record_counter(
        eval_counters,
        "repair_candidates_active_cap_rejected",
        active_cap_rejected,
    )
    _record_counter(eval_counters, "repair_candidates_unique", len(novel))

    # Keep a small family-diversity budget, then spend the remaining solver
    # calls on families with the best online feasibility posterior.
    selected: list[dict[str, Any]] = []
    selected_keys: set[tuple[int, ...]] = set()
    eval_budget = max(1, int(max_evals))

    unified_action_rows = _rank_hen_action_rows(
        data,
        source_state,
        match_set,
        novel,
        source_context,
        score_fn=score_fn,
    )
    try:
        configured_action_slots = int(
            os.environ.get(
                "LELMIN_HEN_UNIFIED_ACTION_SLOTS",
                str(max(1, (2 * eval_budget) // 3)),
            )
        )
    except ValueError:
        configured_action_slots = max(1, (2 * eval_budget) // 3)
    try:
        configured_stratified_slots = int(
            os.environ.get("LELMIN_HEN_ACTION_STRATIFIED_SLOTS", "0")
        )
    except ValueError:
        configured_stratified_slots = 0
    try:
        configured_stage_slots = int(
            os.environ.get("LELMIN_HEN_ACTION_STAGE_SLOTS", "0")
        )
    except ValueError:
        configured_stage_slots = 0
    try:
        configured_variant_slots = int(
            os.environ.get("LELMIN_HEN_ACTION_TOPOLOGY_VARIANT_SLOTS", "0")
        )
    except ValueError:
        configured_variant_slots = 0
    stratified_slots = min(eval_budget, max(0, configured_stratified_slots))
    stage_slots = min(eval_budget, max(0, configured_stage_slots))
    variant_slots = min(eval_budget, max(0, configured_variant_slots))
    action_slots = min(
        eval_budget,
        max(
            0,
            configured_action_slots
            - stratified_slots
            - stage_slots
            - variant_slots,
        ),
    )
    for row in unified_action_rows:
        row["unified_action_selected"] = False
        row["unified_action_stratified_selected"] = False
        row["unified_action_variant_selected"] = False
    for row in unified_action_rows[:action_slots]:
        key = state_key(row["state"])
        if key in selected_keys:
            continue
        row["unified_action_selected"] = True
        selected.append(row)
        selected_keys.add(key)
    unified_action_selected_count = len(selected)

    def topology_signature(row: dict[str, Any]) -> tuple[Any, ...]:
        transition = row.get("physical_transition") or {}
        removed = tuple(
            sorted(int(index) for index in transition.get("removed_edges", []))
        )
        added = tuple(
            sorted(int(index) for index in transition.get("added_edges", []))
        )
        if removed or added:
            return (removed, added)
        return (
            "stage",
            tuple(
                sorted(
                    int(index)
                    for index in transition.get("stage_changed_edges", [])
                )
            ),
        )

    # The unified action score can place many stage variants of one topology at the
    # head of the list. Reserve a few calls for distinct topologies sampled
    # across the ranked list so that lower-ranked reroutes remain observable.
    stratified_selected_count = 0
    if stratified_slots > 0 and len(selected) < eval_budget:
        selected_signatures = {topology_signature(row) for row in selected}
        topology_representatives: list[dict[str, Any]] = []
        representative_signatures: set[tuple[Any, ...]] = set()
        for row in unified_action_rows:
            key = state_key(row["state"])
            signature = topology_signature(row)
            if (
                key in selected_keys
                or signature in selected_signatures
                or signature in representative_signatures
            ):
                continue
            topology_representatives.append(row)
            representative_signatures.add(signature)
        count = min(
            stratified_slots,
            eval_budget - len(selected),
            len(topology_representatives),
        )
        if count > 0:
            repair_counter_name = "".join(
                char if char.isalnum() else "_"
                for char in str(repair_name or "other").lower()
            )
            round_counter = (
                f"unified_action_stratified_rounds_{repair_counter_name}"
            )
            round_index = max(
                0,
                int(eval_counters.get(round_counter, 0)),
            )
            shape_rows: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
            for row in topology_representatives:
                transition = row.get("physical_transition") or {}
                removed = transition.get("removed_edges", []) or []
                added = transition.get("added_edges", []) or []
                shape = (
                    "stage"
                    if not removed and not added
                    else f"{len(removed)}x{len(added)}"
                )
                shape_rows[shape].append(row)
            for shape, available in tuple(shape_rows.items()):
                strata: defaultdict[tuple[int, str], list[dict[str, Any]]] = defaultdict(list)
                for row in available:
                    strata[
                        (
                            int(row.get("anchor_rank", -1)),
                            str(row.get("family") or row.get("move_type") or "other"),
                        )
                    ].append(row)
                ordered_strata = sorted(
                    strata,
                    key=lambda key: (
                        -float(strata[key][0].get("unified_action_score") or 0.0),
                        key,
                    ),
                )
                interleaved: list[dict[str, Any]] = []
                depth = 0
                while any(depth < len(strata[key]) for key in ordered_strata):
                    for key in ordered_strata:
                        if depth < len(strata[key]):
                            interleaved.append(strata[key][depth])
                    depth += 1
                shape_rows[shape] = interleaved
            shape_cycle = (
                "1x1",
                "2x2",
                "1x1",
                "1x2",
                "1x1",
                "2x1",
                "1x1",
                "stage",
                "1x1",
                "2x2",
                "1x1",
                "1x2",
            )
            shape_offsets: Counter[str] = Counter()
            stratified_rows: list[dict[str, Any]] = []
            for shape in shape_cycle:
                if len(stratified_rows) >= count:
                    break
                available = shape_rows.get(shape, [])
                if not available:
                    continue
                quota = shape_cycle.count(shape)
                position = round_index * quota + shape_offsets[shape]
                shape_offsets[shape] += 1
                stratified_rows.append(available[position % len(available)])
            if len(stratified_rows) < count:
                chosen_ids = {id(row) for row in stratified_rows}
                tail = [
                    row for row in topology_representatives if id(row) not in chosen_ids
                ]
                needed = count - len(stratified_rows)
                for position in range(needed):
                    if not tail:
                        break
                    index = min(
                        len(tail) - 1,
                        int((position + 0.5) * len(tail) / max(1, needed)),
                    )
                    stratified_rows.append(tail[index])
            for row in stratified_rows:
                key = state_key(row["state"])
                if key in selected_keys:
                    continue
                row["unified_action_stratified_selected"] = True
                selected.append(row)
                selected_keys.add(key)
                stratified_selected_count += 1
                if stratified_selected_count >= count:
                    break
            _record_counter(eval_counters, "unified_action_stratified_rounds")
            _record_counter(eval_counters, round_counter)
            _record_counter(
                eval_counters,
                "unified_action_stratified_candidates_selected",
                stratified_selected_count,
            )
    variant_selected_count = 0
    if variant_slots > 0 and len(selected) < eval_budget:
        selected_signatures: list[tuple[Any, ...]] = []
        seen_signatures: set[tuple[Any, ...]] = set()
        for row in selected:
            signature = topology_signature(row)
            if not signature or signature[0] == "stage" or signature in seen_signatures:
                continue
            selected_signatures.append(signature)
            seen_signatures.add(signature)
        siblings: defaultdict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
        for row in unified_action_rows:
            key = state_key(row["state"])
            if key in selected_keys:
                continue
            signature = topology_signature(row)
            if signature in seen_signatures:
                siblings[signature].append(row)
        position = 0
        while (
            variant_selected_count < variant_slots
            and len(selected) < eval_budget
            and any(position < len(siblings[signature]) for signature in selected_signatures)
        ):
            for signature in selected_signatures:
                available = siblings[signature]
                if position >= len(available):
                    continue
                row = available[position]
                key = state_key(row["state"])
                if key in selected_keys:
                    continue
                row["unified_action_variant_selected"] = True
                selected.append(row)
                selected_keys.add(key)
                variant_selected_count += 1
                if variant_selected_count >= variant_slots or len(selected) >= eval_budget:
                    break
            position += 1
        _record_counter(
            eval_counters,
            "unified_action_topology_variants_selected",
            variant_selected_count,
        )
    stage_selected_count = 0
    if stage_slots > 0 and len(selected) < eval_budget:
        stage_rows = []
        for row in novel:
            transition = row.get("physical_transition") or {}
            if transition.get("removed_edges") or transition.get("added_edges"):
                continue
            if not transition.get("stage_changed_edges"):
                continue
            stage_rows.append(row)
        stage_rows.sort(
            key=lambda row: (
                -float(row.get("transition_score") or 0.0),
                len(
                    (row.get("physical_transition") or {}).get(
                        "stage_changed_edges", []
                    )
                ),
            )
        )
        for row in stage_rows:
            if stage_selected_count >= stage_slots or len(selected) >= eval_budget:
                break
            key = state_key(row["state"])
            if key in selected_keys:
                continue
            row["unified_action_stage_selected"] = True
            selected.append(row)
            selected_keys.add(key)
            stage_selected_count += 1
        _record_counter(
            eval_counters,
            "unified_action_stage_candidates_selected",
            stage_selected_count,
        )
    _record_counter(
        eval_counters,
        "unified_action_candidates_ranked",
        len(unified_action_rows),
    )
    _record_counter(
        eval_counters,
        "unified_action_candidates_selected",
        unified_action_selected_count,
    )

    def family_name(row: dict[str, Any]) -> str:
        return str(row.get("family") or row.get("move_type") or "other")

    def family_key(family: str) -> str:
        return "".join(char if char.isalnum() else "_" for char in family.lower())

    prior_rates = {
        "reroute_compression": 0.62,
        "utility_reroute": 0.70,
        "area_reroute": 0.68,
        "sequential_swap": 0.78,
        "sequential_pair": 0.42,
        "sequential_stage": 0.68,
        "chain_reroute": 0.58,
        "corridor_swap": 0.62,
        "corridor_swap_stage": 0.64,
        "corridor_swap_stage_linked": 0.52,
        "corridor_swap_stage_linked_pair": 0.48,
        "corridor_pair": 0.45,
        "corridor_pair_stage": 0.42,
        "corridor_pair_stage_linked": 0.38,
        "corridor_pair_stage_linked_pair": 0.34,
        "corridor_chain": 0.40,
        "corridor_chain_stage": 0.38,
        "corridor_stage": 0.88,
        "corridor_add": 0.30,
        "corridor_drop": 0.45,
        "actual_lowq_prune": 0.88,
        "actual_lowq_batch": 0.72,
        "actual_utility_compression": 0.80,
        "backbone_bridge": 0.68,
        "backbone_migration": 0.46,
        "utility_compression": 0.36,
        "stage": 0.90,
        "stage_polish": 0.92,
        "stage_block": 0.82,
        "pair_swap": 0.70,
        "stream_block": 0.60,
        "alternating_chain": 0.48,
        "process_split_merge": 0.42,
        "utility_to_process": 0.35,
        "residual_fill": 0.15,
        "residual_block": 0.28,
    }

    def family_rate(family: str) -> float:
        key = family_key(family)
        evaluated_count = max(0, int(eval_counters.get(f"repair_family_{key}_evaluated", 0)))
        feasible_count = max(0, int(eval_counters.get(f"repair_family_{key}_feasible", 0)))
        prior = float(prior_rates.get(family, 0.40))
        return (2.0 * prior + float(feasible_count)) / (2.0 + float(evaluated_count))

    family_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in novel:
        family_rows[family_name(row)].append(row)

    chain_rows = [row for row in novel if family_name(row) == "chain_reroute"]
    if (
        chain_rows
        and str(repair_name) == "coupled_reroute"
        and len(selected) < eval_budget
    ):
        for row in _select_chain_reroute_candidates(
            chain_rows,
            eval_budget - len(selected),
            matches=match_set.matches,
        ):
            key = state_key(row["state"])
            if key in selected_keys:
                continue
            selected.append(row)
            selected_keys.add(key)
    diversity_order = (
        "reroute_compression",
        "utility_reroute",
        "area_reroute",
        "sequential_swap",
        "sequential_pair",
        "sequential_stage",
        "chain_reroute",
        "corridor_swap",
        "corridor_swap_stage",
        "corridor_swap_stage_linked",
        "corridor_swap_stage_linked_pair",
        "corridor_pair",
        "corridor_pair_stage",
        "corridor_pair_stage_linked",
        "corridor_pair_stage_linked_pair",
        "corridor_chain",
        "corridor_chain_stage",
        "corridor_stage",
        "corridor_add",
        "corridor_drop",
        "actual_lowq_prune",
        "actual_utility_compression",
        "actual_lowq_batch",
        "backbone_bridge",
        "backbone_migration",
        "utility_compression",
        "stage",
        "stage_polish",
        "stage_block",
        "pair_swap",
        "utility_to_process",
        "stream_block",
        "alternating_chain",
        "process_split_merge",
        "residual_block",
    )
    joint_families = {
        "reroute_compression",
        "utility_reroute",
        "area_reroute",
        "sequential_swap",
        "sequential_pair",
        "sequential_stage",
    }
    if any(family_rows.get(family) for family in joint_families):
        # Reserve real solver calls for compression, utility displacement,
        # bridge construction and stage polish. This prevents a high historic
        # feasibility rate from consuming the whole budget with one family.
        quota_groups = (
            (("sequential_swap", "sequential_stage"), 4),
            (("sequential_pair",), 1),
            (("reroute_compression", "area_reroute", "actual_lowq_prune", "actual_lowq_batch"), 3),
            (("utility_reroute", "actual_utility_compression", "utility_compression"), 2),
            (("backbone_bridge", "backbone_migration"), 2),
            (("stage_polish", "stage", "stage_block"), 2),
        )
        for families, quota in quota_groups:
            ranked_by_family: dict[str, list[dict[str, Any]]] = {}
            for family in families:
                ranked_by_family[family] = sorted(
                    family_rows.get(family, []),
                    key=lambda row: (
                        -float(row.get("transition_score", 0.0)),
                        float(row.get("duty_risk_rate", 1.0)),
                    ),
                )
            candidates: list[dict[str, Any]] = []
            position = 0
            while any(position < len(ranked_by_family[family]) for family in families):
                for family in families:
                    family_candidates = ranked_by_family[family]
                    if position < len(family_candidates):
                        candidates.append(family_candidates[position])
                position += 1
            if "reroute_compression" in families:
                distinct: list[dict[str, Any]] = []
                deferred: list[dict[str, Any]] = []
                removal_sets: set[tuple[int, ...]] = set()
                for row in candidates:
                    if family_name(row) != "reroute_compression":
                        distinct.append(row)
                        continue
                    signature = tuple(
                        sorted(
                            int(index)
                            for index in row.get("physical_transition", {}).get("removed_edges", [])
                        )
                    )
                    if signature and signature in removal_sets:
                        deferred.append(row)
                    else:
                        removal_sets.add(signature)
                        distinct.append(row)
                candidates = distinct + deferred
            added_count = 0
            for row in candidates:
                if len(selected) >= eval_budget or added_count >= quota:
                    break
                key = state_key(row["state"])
                if key in selected_keys:
                    continue
                selected.append(row)
                selected_keys.add(key)
                added_count += 1
    else:
        diversity_budget = min(eval_budget, 4)
        for family in diversity_order:
            if len(selected) >= diversity_budget or not family_rows.get(family):
                continue
            family_counter = family_key(family)
            family_evaluated = max(0, int(eval_counters.get(f"repair_family_{family_counter}_evaluated", 0)))
            if family_evaluated >= 4 and family_rate(family) < 0.10:
                continue
            row = family_rows[family][0]
            key = state_key(row["state"])
            selected.append(row)
            selected_keys.add(key)
    if len(selected) < max(1, int(max_evals)):
        exploitation_rows = sorted(
            novel,
            key=lambda row: -family_rate(family_name(row)),
        )
        for row in exploitation_rows:
            key = state_key(row["state"])
            if key in selected_keys:
                continue
            selected.append(row)
            selected_keys.add(key)
            if len(selected) >= eval_budget:
                break

    if stratified_selected_count > 0:
        selected.sort(
            key=lambda row: (
                0
                if row.get("unified_action_stratified_selected")
                else 1
                if row.get("unified_action_variant_selected")
                else 2
                if row.get("unified_action_selected")
                else 3
            )
        )

    evaluated: list[dict[str, Any]] = []
    best_feasible: dict[str, Any] | None = None
    for row in selected:
        remaining = None if deadline is None else float(deadline) - time.time()
        if remaining is not None and remaining <= 1.0:
            break
        candidate = [int(value) for value in row["state"]]
        proposed_key = state_key(candidate)
        eval_limit = state_time_limit_s
        if remaining is not None:
            eval_limit = min(float(state_time_limit_s or remaining), max(1.0, remaining))
        counters_before = {
            name: int(eval_counters.get(name, 0))
            for name in ("solver_kernel_failures", "solver_model_infeasible", "state_timeouts")
        }
        tac, cache_hit, repeated, candidate = evaluate_filtered_candidate_state(
            case,
            match_set,
            candidate,
            cache,
            state_time_limit_s=eval_limit,
            eval_counters=eval_counters,
            solve_context_cache=solve_context_cache,
        )
        canonicalized = state_key(candidate) != proposed_key
        if state_key(candidate) == source_key:
            tac = None
        infeasibility = None if tac is not None else 1_000_000.0 + _structural_infeasibility_score(data, candidate, match_set)
        record = {
            "state": candidate,
            "state_key": list(state_key(candidate)),
            "label": row.get("label"),
            "family": row.get("family"),
            "tac": tac,
            "source_tac": source_tac,
            "tac_delta": (
                None if tac is None or source_tac is None else float(tac) - float(source_tac)
            ),
            "feasible": tac is not None,
            "kernel_failure": int(eval_counters.get("solver_kernel_failures", 0))
            > counters_before["solver_kernel_failures"],
            "model_infeasible": int(eval_counters.get("solver_model_infeasible", 0))
            > counters_before["solver_model_infeasible"],
            "timeout": int(eval_counters.get("state_timeouts", 0))
            > counters_before["state_timeouts"],
            "cache_hit": bool(cache_hit),
            "repeated": bool(repeated),
            "search_value": _search_objective_value(tac, infeasibility),
            "thermal_score": row.get("thermal_score"),
            "topology_distance": row.get("topology_distance"),
            "duty_risk": row.get("duty_risk"),
            "duty_risk_rate": row.get("duty_risk_rate"),
            "transition_score": row.get("transition_score"),
            "unified_action_score": row.get("unified_action_score"),
            "unified_action_selected": bool(row.get("unified_action_selected", False)),
            "unified_action_stratified_selected": bool(
                row.get("unified_action_stratified_selected", False)
            ),
            "unified_action_variant_selected": bool(
                row.get("unified_action_variant_selected", False)
            ),
            "unified_action_stage_selected": bool(
                row.get("unified_action_stage_selected", False)
            ),
            "anchor_rank": row.get("anchor_rank"),
            "anchor_tac": row.get("anchor_tac"),
            "anchor_distance_gain": row.get("anchor_distance_gain"),
            "physical_transition": row.get("physical_transition"),
            "canonicalized": bool(canonicalized),
        }
        evaluated.append(record)
        family = family_name(row)
        family_counter_key = family_key(family)
        _record_counter(eval_counters, f"repair_family_{family_counter_key}_evaluated")
        if record["feasible"]:
            _record_counter(eval_counters, f"repair_family_{family_counter_key}_feasible")
        if record["feasible"] and (
            best_feasible is None or float(record["tac"]) < float(best_feasible["tac"])
        ):
            best_feasible = record
    _record_counter(eval_counters, "repair_candidates_evaluated", len(evaluated))
    _record_counter(eval_counters, "repair_candidates_feasible", sum(row["feasible"] for row in evaluated))

    improving_feasible = [
        row
        for row in evaluated
        if row.get("tac") is not None
        and source_tac is not None
        and float(row["tac"]) < float(source_tac) - 1e-6
    ]
    if str(repair_name) == "coupled_reroute":
        best_feasible = min(
            improving_feasible,
            key=lambda row: float(row["tac"]),
            default=None,
        )

    if best_feasible is None:
        _record_counter(eval_counters, "repair_source_fallbacks")
        selected_state = source_state
        selected_tac = float(source_tac) if source_tac is not None else None
        selected_label = "source_fallback"
        selected_family = "fallback"
    else:
        selected_state = [int(value) for value in best_feasible["state"]]
        selected_tac = float(best_feasible["tac"])
        selected_label = str(best_feasible.get("label") or "joint_candidate")
        selected_family = str(best_feasible.get("family") or "other")

    meta = {
        "mode": "joint_candidate_pool_v23",
        "generated": int(len(rows)),
        "unique": int(len(novel)),
        "duplicates": int(duplicate_count),
        "active_cap_enabled": bool(active_cap_enabled),
        "active_cap_policy": active_cap_policy,
        "active_cap_repair": repair_name,
        "active_cap": int(active_cap),
        "active_cap_margin": int(active_cap_margin),
        "active_cap_allowed": int(allowed_active),
        "active_cap_rejected": int(active_cap_rejected),
        "generated_family_counts": dict(Counter(family_name(row) for row in rows)),
        "unique_family_counts": dict(Counter(family_name(row) for row in novel)),
        "selected_family_counts": dict(Counter(family_name(row) for row in selected)),
        "selected_anchor_counts": dict(
            Counter(
                str(row.get("anchor_rank"))
                for row in selected
                if row.get("anchor_rank") is not None
            )
        ),
        "unified_action_enabled": bool(
            callable(score_fn) and getattr(score_fn, "_lelmin_action_aware", False)
        ),
        "unified_action_score_enabled": bool(
            callable(score_fn) and getattr(score_fn, "_lelmin_action_aware", False)
        ),
        "unified_action_ranked": int(len(unified_action_rows)),
        "unified_action_selected": int(unified_action_selected_count),
        "unified_action_stratified_selected": int(stratified_selected_count),
        "unified_action_variant_selected": int(variant_selected_count),
        "unified_action_stage_selected": int(stage_selected_count),
        "unified_action_stage_generated": int(action_stage_added),
        "unified_action_stage_beam_enabled": bool(action_stage_beam_enabled),
        "selected_topology_signatures": len(
            {
                (
                    tuple(
                        sorted(
                            int(index)
                            for index in (row.get("physical_transition") or {}).get(
                                "removed_edges", []
                            )
                        )
                    ),
                    tuple(
                        sorted(
                            int(index)
                            for index in (row.get("physical_transition") or {}).get(
                                "added_edges", []
                            )
                        )
                    ),
                )
                for row in selected
            }
        ),
        "evaluated": int(len(evaluated)),
        "feasible": int(sum(row["feasible"] for row in evaluated)),
        "incumbent_improving": int(len(improving_feasible)),
        "batch_feasible_rate": float(sum(row["feasible"] for row in evaluated))
        / float(max(1, len(evaluated))),
        "source_fallback": best_feasible is None,
        "source_tac": source_tac,
        "selected_label": selected_label,
        "selected_family": selected_family,
        "selected_tac": selected_tac,
        "outcomes": [
            {
                "label": row.get("label"),
                "family": row.get("family"),
                "feasible": bool(row.get("feasible")),
                "tac": row.get("tac"),
                "source_tac": row.get("source_tac"),
                "tac_delta": row.get("tac_delta"),
                "kernel_failure": bool(row.get("kernel_failure")),
                "model_infeasible": bool(row.get("model_infeasible")),
                "timeout": bool(row.get("timeout")),
                "state_key": row.get("state_key"),
                "selected": state_key(row.get("state", [])) == state_key(selected_state),
                "incumbent_improving": bool(
                    row.get("tac") is not None
                    and source_tac is not None
                    and float(row["tac"]) < float(source_tac) - 1e-6
                ),
                "topology_distance": row.get("topology_distance"),
                "duty_risk": row.get("duty_risk"),
                "duty_risk_rate": row.get("duty_risk_rate"),
                "transition_score": row.get("transition_score"),
                "unified_action_score": row.get("unified_action_score"),
                "unified_action_selected": bool(row.get("unified_action_selected", False)),
                "unified_action_stratified_selected": bool(
                    row.get("unified_action_stratified_selected", False)
                ),
                "unified_action_variant_selected": bool(
                    row.get("unified_action_variant_selected", False)
                ),
                "unified_action_stage_selected": bool(
                    row.get("unified_action_stage_selected", False)
                ),
                "anchor_rank": row.get("anchor_rank"),
                "anchor_tac": row.get("anchor_tac"),
                "anchor_distance_gain": row.get("anchor_distance_gain"),
                "physical_transition": row.get("physical_transition"),
                "canonicalized": bool(row.get("canonicalized")),
            }
            for row in evaluated
        ],
    }
    repair_evaluated = {
        "state_key": list(state_key(selected_state)),
        "feasible": selected_tac is not None,
        "tac": selected_tac,
        "label": selected_label,
        "family": selected_family,
        "cache_hit": selected_label == "source_fallback",
        "repeated": selected_label == "source_fallback",
    }
    return selected_state, {"meta": meta, "repair_evaluated": repair_evaluated}


__all__ = (
    "_select_chain_reroute_candidates",
    "build_hen_repair_candidates",
    "_evaluate_joint_candidate_pool",
)
