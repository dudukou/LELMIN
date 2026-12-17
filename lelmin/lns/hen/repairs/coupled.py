"""Internal HEN repair component: coupled."""

from __future__ import annotations

import os
from itertools import zip_longest
from collections import defaultdict
from typing import Any, Sequence

from ....profiles import HENMatchSet
from ...common import finite_scores, state_key

from ..types import (
    HENStrategyProgram,
    coverage_counts,
)

from ..physics import (
    _edge_kind,
    _thermal_edge_profiles,
    _valid_hen_solve_context,
)

from .ranked import (
    _build_score_ranked_action_candidates,
)
from .general_mxn import _build_general_mxn_candidates


def _build_coupled_reroute_candidates(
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
    """Build bounded connected reroutes and optional general m×n exchanges.

    The chain subtype combines local moves sharing a process stream. The
    optional general subtype separately supports disconnected exchanges.
    Neither reads a reference topology or case-specific
    edge identifier. Repeated 2-4 edge chains can traverse a larger connected
    topology difference while keeping each NLP subproblem local.
    """
    context = destroy_context if isinstance(destroy_context, dict) else {}
    history = exploration_history if isinstance(exploration_history, dict) else {}
    debug = history.get("_coupled_reroute_debug")
    debug = debug if isinstance(debug, dict) else None

    def debug_count(name: str, amount: int = 1) -> None:
        if debug is not None:
            debug[name] = int(debug.get(name, 0)) + int(amount)

    def debug_max(name: str, value: float) -> None:
        if debug is not None:
            debug[name] = max(float(debug.get(name, 0.0)), float(value))

    max_stage = max(1, int(match_set.max_stage))
    source_raw = context.get("source_state")
    source = (
        [max(0, min(max_stage, int(value))) for value in source_raw]
        if isinstance(source_raw, list) and len(source_raw) == len(match_set.matches)
        else [max(0, min(max_stage, int(value))) for value in state]
    )
    base_context = dict(context)
    base_context["source_state"] = source
    base_context["dropped"] = []
    profiles = _thermal_edge_profiles(data, match_set)
    solved = _valid_hen_solve_context(
        history.get("_solver_context"), source, len(match_set.matches)
    )
    actual_q = finite_scores(
        solved.get("actual_q") if solved is not None else None,
        len(source),
        default=0.0,
    )
    for index, value in enumerate(source):
        if int(value) > 0 and actual_q[index] <= 0.0:
            actual_q[index] = max(0.0, float(match_set.qs[index]))
    actual_area = finite_scores(
        solved.get("actual_area") if solved is not None else None,
        len(source),
        default=0.0,
    )
    total_area = max(sum(actual_area), 1e-12)
    try:
        min_stream_fit = float(
            os.environ.get("LELMIN_HEN_COUPLED_REROUTE_MIN_STREAM_FIT", "0.05")
        )
        min_temperature_fit = float(
            os.environ.get("LELMIN_HEN_COUPLED_REROUTE_MIN_TEMPERATURE_FIT", "0.50")
        )
        min_capacity_fit = float(
            os.environ.get("LELMIN_HEN_COUPLED_REROUTE_MIN_CAPACITY_FIT", "0.10")
        )
    except ValueError:
        min_stream_fit, min_temperature_fit, min_capacity_fit = 0.05, 0.50, 0.10
    min_stream_fit = max(0.0, min(1.0, min_stream_fit))
    min_temperature_fit = max(0.0, min(1.0, min_temperature_fit))
    min_capacity_fit = max(0.0, min(1.0, min_capacity_fit))
    base_rows = _build_score_ranked_action_candidates(
        case,
        data,
        source,
        match_set,
        strategy=strategy,
        destroy_context=base_context,
        exploration_history=history,
        restart_counter=restart_counter,
        limit=max(900, min(3000, 3 * int(limit))),
    )

    def signature(row: dict[str, Any]) -> tuple[tuple[int, ...], tuple[int, ...]]:
        transition = row.get("physical_transition") or {}
        return (
            tuple(sorted(int(index) for index in transition.get("removed_edges", []))),
            tuple(sorted(int(index) for index in transition.get("added_edges", []))),
        )

    try:
        parent_limit = int(os.environ.get("LELMIN_HEN_COUPLED_REROUTE_PARENTS", "160"))
    except ValueError:
        parent_limit = 160
    parent_limit = max(64, min(320, parent_limit))

    unique_parents: list[dict[str, Any]] = []
    seen_signatures: set[tuple[tuple[int, ...], tuple[int, ...]]] = set()
    for row in base_rows:
        row_signature = signature(row)
        if row_signature in seen_signatures or not all(row_signature):
            continue
        seen_signatures.add(row_signature)
        unique_parents.append(row)
    if debug is not None:
        debug["base_rows"] = len(base_rows)
        debug["unique_parents"] = len(unique_parents)

    representatives: list[dict[str, Any]] = []
    representative_signatures: set[tuple[tuple[int, ...], tuple[int, ...]]] = set()

    def append_parent(row: dict[str, Any]) -> None:
        row_signature = signature(row)
        if row_signature in representative_signatures:
            return
        representative_signatures.add(row_signature)
        representatives.append(row)

    # Exploit the score ranking, but do not let a few high-scoring removed
    # edges consume every chain parent slot.
    for row in unique_parents[: min(48, parent_limit)]:
        append_parent(row)

    by_removed_edge: defaultdict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in unique_parents:
        removed, _added = signature(row)
        for index in removed:
            by_removed_edge[int(index)].append(row)
    for index in sorted(by_removed_edge):
        compact = sorted(
            by_removed_edge[index],
            key=lambda row: (
                sum(len(values) for values in signature(row)),
                float(row.get("duty_risk_rate") or 0.0),
                -float(row.get("transition_score") or 0.0),
                signature(row),
            ),
        )
        for row in compact[:3]:
            append_parent(row)
            if len(representatives) >= parent_limit:
                break
        if len(representatives) >= parent_limit:
            break

    by_added_edge: defaultdict[int, list[dict[str, Any]]] = defaultdict(list)
    added_first_position: dict[int, int] = {}
    for position, row in enumerate(unique_parents):
        _removed, added = signature(row)
        for index in added:
            by_added_edge[int(index)].append(row)
            added_first_position.setdefault(int(index), int(position))
    ranked_added_edges = sorted(
        by_added_edge,
        key=lambda index: (added_first_position[index], index),
    )[:40]
    for index in ranked_added_edges:
        compact = min(
            by_added_edge[index],
            key=lambda row: (
                sum(len(values) for values in signature(row)),
                float(row.get("duty_risk_rate") or 0.0),
                -float(row.get("transition_score") or 0.0),
                signature(row),
            ),
        )
        append_parent(compact)
        if len(representatives) >= parent_limit:
            break

    represented_shapes = {
        (len(signature(row)[0]), len(signature(row)[1])) for row in representatives
    }
    for row in unique_parents:
        row_shape = (len(signature(row)[0]), len(signature(row)[1]))
        if row_shape in represented_shapes:
            continue
        represented_shapes.add(row_shape)
        append_parent(row)
        if len(representatives) >= parent_limit:
            break

    for row in unique_parents:
        if len(representatives) >= parent_limit:
            break
        append_parent(row)
    if debug is not None:
        debug["representatives"] = len(representatives)

    def connected(indices: Sequence[int]) -> bool:
        nodes = set(int(index) for index in indices)
        if not nodes:
            return False
        reached = {min(nodes)}
        frontier = list(reached)
        while frontier:
            left = frontier.pop()
            left_hot, left_cold = match_set.matches[left]
            for right in nodes - reached:
                right_hot, right_cold = match_set.matches[right]
                if (
                    (left_hot != "HU" and left_hot == right_hot)
                    or (left_cold != "CU" and left_cold == right_cold)
                ):
                    reached.add(right)
                    frontier.append(right)
        return reached == nodes

    def coverage_ok(local: Sequence[int]) -> bool:
        hot_counts, cold_counts = coverage_counts(data, local, match_set.matches)
        return all(value > 0 for value in hot_counts.values()) and all(
            value > 0 for value in cold_counts.values()
        )

    def best_added_stage(index: int, local: Sequence[int], proposed: Sequence[int]) -> int:
        hot, cold = match_set.matches[index]
        profile = profiles[index]
        candidates = {
            max(1, min(max_stage, int(value)))
            for value in proposed
            if int(value) > 0
        }
        candidates.add(max(1, min(max_stage, int(profile.get("best_stage", 1)))))
        candidates.update(
            int(stage)
            for stage, capacity in (profile.get("stage_q_upper") or {}).items()
            if float(capacity) > 0.0
        )

        def stage_rank(stage: int) -> tuple[float, float, int]:
            conflict = sum(
                int(other_hot == hot and hot != "HU")
                + int(other_cold == cold and cold != "CU")
                for other_index, (value, (other_hot, other_cold)) in enumerate(
                    zip(local, match_set.matches)
                )
                if other_index != index and int(value) == int(stage)
            )
            capacity = float((profile.get("stage_q_upper") or {}).get(stage, 0.0))
            margin = float((profile.get("stage_margin") or {}).get(stage, 0.0))
            return (capacity + 0.25 * max(0.0, margin), -float(conflict), -int(stage))

        return max(candidates, key=stage_rank) if candidates else 1

    def chain_physics(
        removed: Sequence[int],
        added: Sequence[int],
        candidate: Sequence[int],
    ) -> dict[str, float]:
        released_hot: defaultdict[str, float] = defaultdict(float)
        released_cold: defaultdict[str, float] = defaultdict(float)
        replacement_hot: defaultdict[str, float] = defaultdict(float)
        replacement_cold: defaultdict[str, float] = defaultdict(float)
        retained_hot_spare: defaultdict[str, float] = defaultdict(float)
        retained_cold_spare: defaultdict[str, float] = defaultdict(float)
        released_q = 0.0
        released_area = 0.0
        removed_set = {int(index) for index in removed}
        for index in removed:
            hot, cold = match_set.matches[index]
            duty = max(0.0, float(actual_q[index]))
            released_q += duty
            released_area += max(0.0, float(actual_area[index]))
            if hot != "HU":
                released_hot[str(hot)] += duty
            if cold != "CU":
                released_cold[str(cold)] += duty
        # A reroute can absorb released duty on retained exchangers as well as
        # on newly added matches.  Using only added-edge capacity rejects valid
        # local redistributions whenever a stream already has spare capacity.
        for index, value in enumerate(source):
            if int(value) <= 0 or index in removed_set:
                continue
            hot, cold = match_set.matches[index]
            stage = max(1, min(max_stage, int(value)))
            capacity = max(
                0.0,
                float((profiles[index].get("stage_q_upper") or {}).get(stage, 0.0)),
            )
            spare = max(0.0, capacity - max(0.0, float(actual_q[index])))
            if hot != "HU":
                retained_hot_spare[str(hot)] += spare
            if cold != "CU":
                retained_cold_spare[str(cold)] += spare
        replacement_capacity = 0.0
        temperature_ok = 0
        stage_conflict = 0
        for index in added:
            hot, cold = match_set.matches[index]
            profile = profiles[index]
            stage = max(1, min(max_stage, int(candidate[index])))
            capacity = max(
                0.0,
                float((profile.get("stage_q_upper") or {}).get(stage, 0.0)),
            )
            replacement_capacity += capacity
            if hot != "HU":
                replacement_hot[str(hot)] += capacity
            if cold != "CU":
                replacement_cold[str(cold)] += capacity
            margin = float((profile.get("stage_margin") or {}).get(stage, 0.0))
            temperature_ok += int(capacity > 0.0 and margin > 0.0)
            stage_conflict += sum(
                int(other_hot == hot and hot != "HU")
                + int(other_cold == cold and cold != "CU")
                for other_index, (value, (other_hot, other_cold)) in enumerate(
                    zip(candidate, match_set.matches)
                )
                if other_index != index and int(value) == stage
            )
        direct_stream_fits = [
            min(1.0, replacement_hot.get(stream, 0.0) / max(duty, 1e-12))
            for stream, duty in released_hot.items()
            if duty > 0.0
        ] + [
            min(1.0, replacement_cold.get(stream, 0.0) / max(duty, 1e-12))
            for stream, duty in released_cold.items()
            if duty > 0.0
        ]
        stream_fits = [
            min(
                1.0,
                (
                    replacement_hot.get(stream, 0.0)
                    + retained_hot_spare.get(stream, 0.0)
                )
                / max(duty, 1e-12),
            )
            for stream, duty in released_hot.items()
            if duty > 0.0
        ] + [
            min(
                1.0,
                (
                    replacement_cold.get(stream, 0.0)
                    + retained_cold_spare.get(stream, 0.0)
                )
                / max(duty, 1e-12),
            )
            for stream, duty in released_cold.items()
            if duty > 0.0
        ]
        direct_stream_balance_fit = min(direct_stream_fits, default=1.0)
        stream_balance_fit = min(stream_fits, default=1.0)
        retained_spare_q = 0.5 * (
            sum(retained_hot_spare.values()) + sum(retained_cold_spare.values())
        )
        effective_replacement_capacity = replacement_capacity + retained_spare_q
        total_capacity_fit = min(
            1.0,
            effective_replacement_capacity / max(released_q, 1e-12),
        )
        temperature_fit = float(temperature_ok) / float(max(1, len(added)))
        conflict_fit = 1.0 / (1.0 + 0.25 * float(stage_conflict))
        utility_delta = sum(
            _edge_kind(match_set.matches[index]) in {"hu", "cu"} for index in added
        ) - sum(
            _edge_kind(match_set.matches[index]) in {"hu", "cu"} for index in removed
        )
        feasibility = (
            0.40 * stream_balance_fit
            + 0.25 * total_capacity_fit
            + 0.20 * temperature_fit
            + 0.15 * conflict_fit
            - 0.04 * max(0, utility_delta)
        )
        return {
            "released_q": float(released_q),
            "replacement_capacity": float(replacement_capacity),
            "retained_spare_q": float(retained_spare_q),
            "direct_stream_balance_fit": float(direct_stream_balance_fit),
            "stream_balance_fit": float(stream_balance_fit),
            "total_capacity_fit": float(total_capacity_fit),
            "temperature_fit": float(temperature_fit),
            "stage_conflict": float(stage_conflict),
            "utility_delta": float(utility_delta),
            "released_area_share": float(released_area / total_area),
            "physical_feasibility_score": float(feasibility),
        }

    chain_rows: list[dict[str, Any]] = []
    chain_seen: set[tuple[int, ...]] = {state_key(source)}
    for left_position, left in enumerate(representatives):
        left_removed, left_added = signature(left)
        for right in representatives[left_position + 1 :]:
            debug_count("pairs")
            right_removed, right_added = signature(right)
            removed = tuple(sorted(set(left_removed) | set(right_removed)))
            added = tuple(sorted(set(left_added) | set(right_added)))
            if set(removed) & set(added):
                debug_count("rejected_overlap")
                continue
            if not (2 <= len(removed) <= 4 and 2 <= len(added) <= 4):
                debug_count("rejected_shape")
                continue
            changed = tuple(sorted(set(removed) | set(added)))
            if not connected(changed):
                debug_count("rejected_disconnected")
                continue
            candidate = source.copy()
            for index in removed:
                candidate[index] = 0
            for index in added:
                stages = [
                    int(row["state"][index])
                    for row in (left, right)
                    if int(row["state"][index]) > 0
                ]
                candidate[index] = best_added_stage(index, candidate, stages)
            key = state_key(candidate)
            if key in chain_seen:
                debug_count("rejected_duplicate")
                continue
            if not coverage_ok(candidate):
                debug_count("rejected_coverage")
                continue
            physics = chain_physics(removed, added, candidate)
            debug_count("physics_evaluated")
            debug_max("max_stream_balance_fit", physics["stream_balance_fit"])
            debug_max("max_direct_stream_balance_fit", physics["direct_stream_balance_fit"])
            debug_max("max_total_capacity_fit", physics["total_capacity_fit"])
            debug_max("max_temperature_fit", physics["temperature_fit"])
            if solved is not None and (
                physics["stream_balance_fit"] < min_stream_fit
                or physics["temperature_fit"] < min_temperature_fit
                or physics["total_capacity_fit"] < min_capacity_fit
            ):
                if physics["stream_balance_fit"] < min_stream_fit:
                    debug_count("rejected_stream_balance")
                if physics["temperature_fit"] < min_temperature_fit:
                    debug_count("rejected_temperature")
                if physics["total_capacity_fit"] < min_capacity_fit:
                    debug_count("rejected_total_capacity")
                continue
            chain_seen.add(key)
            left_transition = left.get("physical_transition") or {}
            right_transition = right.get("physical_transition") or {}
            score = (
                float(left.get("transition_score") or 0.0)
                + float(right.get("transition_score") or 0.0)
                - 0.10 * float(len(changed))
                - 0.50
                * (
                    float(left.get("duty_risk_rate") or 0.0)
                    + float(right.get("duty_risk_rate") or 0.0)
                )
                + 1.25 * physics["physical_feasibility_score"]
                + 0.35 * min(1.0, physics["released_area_share"])
                - 0.12 * max(0.0, physics["utility_delta"])
            )
            score_density = float(score) / float(max(1, len(changed)))
            chain_rows.append(
                {
                    "state": candidate,
                    "state_key": list(key),
                    "label": (
                        f"chain_reroute:{len(removed)}x{len(added)}:"
                        f"l{left_position}:r{len(chain_rows)}"
                    ),
                    "family": "chain_reroute",
                    "coverage_ok": True,
                    "topology_distance": len(changed),
                    "duty_risk": int(
                        bool(left.get("duty_risk")) or bool(right.get("duty_risk"))
                    ),
                    "duty_risk_rate": max(
                        float(left.get("duty_risk_rate") or 0.0),
                        float(right.get("duty_risk_rate") or 0.0),
                    ),
                    "transition_score": float(score),
                    "transition_score_density": float(score_density),
                    **physics,
                    "physical_transition": {
                        "phase": "connected_chain_reroute",
                        "removed_edges": list(removed),
                        "added_edges": list(added),
                        "stage_changed_edges": [],
                        "active_delta": len(added) - len(removed),
                        "parent_removed_edges": [
                            list(left_removed),
                            list(right_removed),
                        ],
                        "parent_added_edges": [
                            list(left_added),
                            list(right_added),
                        ],
                        "parent_phases": [
                            left_transition.get("phase"),
                            right_transition.get("phase"),
                        ],
                        "parent_remove_ranks": [
                            int(left.get("score_remove_rank") or 1_000_000),
                            int(right.get("score_remove_rank") or 1_000_000),
                        ],
                        "parent_add_ranks": [
                            int(left.get("score_add_rank") or 1_000_000),
                            int(right.get("score_add_rank") or 1_000_000),
                        ],
                        "parent_rank_products": [
                            int(left.get("score_rank_product") or 1_000_000),
                            int(right.get("score_rank_product") or 1_000_000),
                        ],
                        "released_q": physics["released_q"],
                        "replacement_capacity": physics["replacement_capacity"],
                        "retained_spare_q": physics["retained_spare_q"],
                        "direct_stream_balance_fit": physics[
                            "direct_stream_balance_fit"
                        ],
                        "stream_balance_fit": physics["stream_balance_fit"],
                        "temperature_fit": physics["temperature_fit"],
                        "released_area_share": physics["released_area_share"],
                    },
                }
            )
            debug_count("accepted_chains")
    chain_rows.sort(
        key=lambda row: (
            -float(row.get("physical_feasibility_score") or 0.0),
            -float(row.get("stream_balance_fit") or 0.0),
            -float(row.get("transition_score_density") or 0.0),
            float(row.get("duty_risk_rate") or 0.0),
            -float(row.get("transition_score") or 0.0),
            int(row.get("topology_distance") or 0),
            tuple(row["state_key"]),
        )
    )
    if os.environ.get("LELMIN_HEN_GENERAL_MXN", "0") == "1":
        general_rows = _build_general_mxn_candidates(
            case, data, source, match_set, strategy=strategy,
            destroy_context=base_context, exploration_history=history,
            restart_counter=restart_counter, limit=limit,
        )
        # Shared finite-budget interleaving prevents either family from
        # unconditionally hiding the other behind a full candidate list.
        combined = [row for pair in zip_longest(general_rows, chain_rows + base_rows)
                    for row in pair if row is not None]
    else:
        combined = chain_rows + base_rows
    output: list[dict[str, Any]] = []
    seen: set[tuple[int, ...]] = set()
    for row in combined:
        key = state_key(row["state"])
        if key in seen:
            continue
        seen.add(key)
        output.append(row)
        if len(output) >= max(1, int(limit)):
            break
    return output


__all__ = (
    "_build_coupled_reroute_candidates",
)
