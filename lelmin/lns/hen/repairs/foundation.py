"""Internal HEN repair component: foundation."""

from __future__ import annotations

import os
from typing import Any, Sequence

from ....profiles import HENMatchSet
from ...common import finite_scores, state_key

from ..types import (
    HENStrategyProgram,
    coverage_counts,
)

from ..physics import (
    _candidate_move_info,
    _cheap_feasibility_score,
    _coverage_safe_without,
    _edge_kind,
    _legacy_gap,
    _stream_duties,
    _structure_counts,
    _thermal_edge_profiles,
    _thermal_state_proxy,
    _valid_hen_solve_context,
    build_hen_public_edge_features,
)

from ..strategy import (
    _structure_stage,
)


def _build_macro_motif_candidates(
    case: str,
    data: tuple[Any, ...],
    state: list[int],
    match_set: HENMatchSet,
    strategy: HENStrategyProgram | None = None,
    destroy_context: dict[str, Any] | None = None,
    exploration_history: dict[str, Any] | None = None,
    restart_counter: dict[str, int] | None = None,
    limit: int = 120,
) -> list[dict[str, Any]]:
    """Generate connected 2-10 edge topology and stage repair candidates.

    Candidate construction uses only the incumbent, the current score vector,
    stream residuals, temperature windows, and the macro destroy context. The
    outer evaluator remains the sole owner of TAC solves and caching.
    """
    _ = case, restart_counter
    context = destroy_context if isinstance(destroy_context, dict) else {}
    history = exploration_history if isinstance(exploration_history, dict) else {}
    max_stage = max(1, int(match_set.max_stage))
    source_raw = context.get("source_state")
    source = (
        [max(0, min(max_stage, int(value))) for value in source_raw]
        if isinstance(source_raw, list) and len(source_raw) == len(match_set.matches)
        else [max(0, min(max_stage, int(value))) for value in state]
    )
    destroyed = [max(0, min(max_stage, int(value))) for value in state]
    source_key = state_key(source)
    source_active = {index for index, value in enumerate(source) if int(value) > 0}
    target_active = len(source_active)
    dropped = {
        int(index)
        for index in context.get("dropped", [])
        if isinstance(index, int) and 0 <= int(index) < len(match_set.matches)
    }
    raw_scores = context.get("destroy_raw_scores")
    if not isinstance(raw_scores, list) or len(raw_scores) != len(match_set.matches):
        raw_scores = context.get("destroy_scores")
    edge_scores = finite_scores(raw_scores, len(match_set.matches), default=1.0)
    profiles = _thermal_edge_profiles(data, match_set)
    source_proxy = _thermal_state_proxy(data, source, match_set, profiles=profiles)
    add_proxy = finite_scores(source_proxy.get("add_scores"), len(source), default=0.0)
    delete_proxy = finite_scores(source_proxy.get("delete_scores"), len(source), default=0.0)
    physical_features = build_hen_public_edge_features(
        data,
        source,
        match_set,
        destroy_context=context,
        source_state=source,
        physical_profiles=profiles,
        solver_context=_valid_hen_solve_context(
            history.get("_solver_context"), source, len(match_set.matches)
        ),
    )
    coupling = context.get("destroy_repair_coupling", {})
    if not isinstance(coupling, dict):
        coupling = {}
    affected_hot = {str(value) for value in coupling.get("affected_hot", []) or []}
    affected_cold = {str(value) for value in coupling.get("affected_cold", []) or []}
    if not affected_hot and not affected_cold:
        affected_hot = {
            str(match_set.matches[index][0])
            for index in dropped
            if match_set.matches[index][0] != "HU"
        }
        affected_cold = {
            str(match_set.matches[index][1])
            for index in dropped
            if match_set.matches[index][1] != "CU"
        }
    seen: set[tuple[int, ...]] = {source_key}
    rows: list[dict[str, Any]] = []

    def coverage_ok(local: Sequence[int]) -> bool:
        hot_counts, cold_counts = coverage_counts(data, local, match_set.matches)
        return all(value > 0 for value in hot_counts.values()) and all(value > 0 for value in cold_counts.values())

    def stage_conflict(local: Sequence[int], index: int, stage: int) -> int:
        h, c = match_set.matches[index]
        return sum(
            int(h != "HU" and h == match_set.matches[other][0])
            + int(c != "CU" and c == match_set.matches[other][1])
            for other, value in enumerate(local)
            if other != index and int(value) == int(stage)
        )

    def preferred_stages(local: Sequence[int], index: int) -> list[int]:
        kind = _edge_kind(match_set.matches[index])
        if kind == "hu":
            return [1]
        if kind == "cu":
            return [max_stage]
        physical = int(profiles[index].get("best_stage", 1))
        strategy_stage = _structure_stage(
            strategy,
            index,
            data,
            local,
            match_set,
            sum(int(value) > 0 for value in local),
        )
        candidates = {
            max(1, min(max_stage, physical)),
            max(1, min(max_stage, int(strategy_stage))),
            max(1, min(max_stage, physical - 1)),
            max(1, min(max_stage, physical + 1)),
        }
        if int(source[index]) > 0:
            current = int(source[index])
            candidates.update(
                {
                    current,
                    max(1, current - 1),
                    min(max_stage, current + 1),
                }
            )
        return sorted(
            candidates,
            key=lambda stage: (
                stage_conflict(local, index, stage),
                -float((profiles[index].get("stage_q_upper") or {}).get(stage, 0.0)),
            ),
        )[:3]

    def add_rank(index: int, selected: Sequence[int] = ()) -> float:
        h, c = match_set.matches[index]
        feature = physical_features[index]
        affinity = float(str(h) in affected_hot) + float(str(c) in affected_cold)
        chain = 0.0
        for other in selected:
            oh, oc = match_set.matches[other]
            chain += float(h != "HU" and h == oh) + float(c != "CU" and c == oc)
        return (
            float(edge_scores[index])
            + 0.80 * float(add_proxy[index])
            + 0.60 * max(0.0, float(feature[1]))
            + 0.70 * max(-1.0, float(feature[2]))
            + 0.35 * max(0.0, float(feature[3]))
            + 0.55 * float(feature[8])
            + 0.80 * affinity
            + 0.45 * min(2.0, chain)
        )

    def remove_rank(index: int) -> float:
        feature = physical_features[index]
        return (
            float(edge_scores[index])
            + 0.75 * float(delete_proxy[index])
            + 0.40 * max(0.0, float(feature[6]))
            + 0.55 * float(feature[8])
            + 0.25 * max(0.0, float(feature[10]))
        )

    def restore_coverage(local: list[int], variant: int) -> list[int]:
        repaired = local.copy()
        for _ in range(len(match_set.matches) + 1):
            hot_counts, cold_counts = coverage_counts(data, repaired, match_set.matches)
            missing_hot = {str(key) for key, value in hot_counts.items() if value <= 0}
            missing_cold = {str(key) for key, value in cold_counts.items() if value <= 0}
            if not missing_hot and not missing_cold:
                break
            candidates = [
                index
                for index, value in enumerate(repaired)
                if int(value) <= 0
                and (
                    (match_set.matches[index][0] != "HU" and str(match_set.matches[index][0]) in missing_hot)
                    or (match_set.matches[index][1] != "CU" and str(match_set.matches[index][1]) in missing_cold)
                )
                and (
                    _edge_kind(match_set.matches[index]) != "process"
                    or _legacy_gap(data, match_set.matches[index]) > 0.0
                )
            ]
            if not candidates:
                break
            ranked = sorted(candidates, key=lambda index: add_rank(index), reverse=True)
            pick = ranked[min(variant % min(3, len(ranked)), len(ranked) - 1)]
            repaired[pick] = preferred_stages(repaired, pick)[0]
        return repaired

    def add_candidate(local: Sequence[int], label: str, family: str) -> None:
        if len(rows) >= max(1, int(limit)) * 5:
            return
        candidate = [max(0, min(max_stage, int(value))) for value in local]
        if len(candidate) != len(match_set.matches) or not coverage_ok(candidate):
            return
        key = state_key(candidate)
        if key in seen or key == source_key:
            return
        move = _candidate_move_info(source, candidate, match_set.matches, label)
        topology_distance = len(move["added"]) + len(move["removed"])
        if topology_distance > 12:
            return
        seen.add(key)
        counts = _structure_counts(data, candidate, match_set.matches)
        proxy = _thermal_state_proxy(data, candidate, match_set, profiles=profiles)
        cheap_score = float(_cheap_feasibility_score(data, candidate, match_set))
        q_alloc = proxy.get("q_alloc", {}) or {}
        process_active = [
            index
            for index, value in enumerate(candidate)
            if int(value) > 0 and _edge_kind(match_set.matches[index]) == "process"
        ]
        duty_risk = sum(
            float(q_alloc.get(index, 0.0))
            < max(1e-6, 1e-4 * max(float(match_set.qs[index]), 0.0))
            for index in process_active
        )
        recent_keys = {
            tuple(int(value) for value in event.get("state_key", []))
            for event in history.get("_recent_events", [])
            if isinstance(event, dict) and event.get("state_key")
        }
        move.update(
            {
                "state": candidate,
                "state_key": list(key),
                "family": family,
                "active": int(counts.active),
                "process": int(counts.process),
                "hu": int(counts.hu),
                "cu": int(counts.cu),
                "coverage_ok": True,
                "cheap_score": cheap_score,
                "thermal_score": float(proxy.get("thermal_score", cheap_score)),
                "duty_risk": int(duty_risk),
                "duty_risk_rate": float(duty_risk) / max(1.0, float(len(process_active))),
                "active_distance": abs(int(counts.active) - target_active),
                "topology_distance": int(topology_distance),
                "recent": key in recent_keys,
            }
        )
        rows.append(move)

    inactive_process = [
        index
        for index, value in enumerate(source)
        if int(value) <= 0
        and _edge_kind(match_set.matches[index]) == "process"
        and _legacy_gap(data, match_set.matches[index]) > 0.0
    ]
    inactive_process.sort(key=lambda index: add_rank(index), reverse=True)
    affected_active = [
        index
        for index in source_active
        if index in dropped
        or (match_set.matches[index][0] != "HU" and str(match_set.matches[index][0]) in affected_hot)
        or (match_set.matches[index][1] != "CU" and str(match_set.matches[index][1]) in affected_cold)
    ]
    affected_active.sort(key=remove_rank, reverse=True)
    if not affected_active:
        affected_active = sorted(source_active, key=remove_rank, reverse=True)

    def replacement_candidate(
        remove_indices: Sequence[int],
        add_count: int,
        variant: int,
        label: str,
        family: str,
    ) -> None:
        local = source.copy()
        removed = {int(index) for index in remove_indices if int(index) in source_active}
        for index in removed:
            local[index] = 0
        selected_adds: list[int] = []
        pool = list(inactive_process)
        for position in range(max(0, int(add_count))):
            if not pool:
                break
            ranked = sorted(pool, key=lambda index: add_rank(index, selected_adds), reverse=True)
            width = min(len(ranked), 3 + variant + position)
            pick_pos = (variant + position) % max(1, width)
            pick = ranked[pick_pos]
            selected_adds.append(pick)
            pool.remove(pick)
            stages = preferred_stages(local, pick)
            local[pick] = stages[(variant + position) % len(stages)]
        local = restore_coverage(local, variant)
        add_candidate(local, f"{label}:v{variant}", family)

    # Coordinated stage polish on the entire affected stream block.
    stage_block = affected_active[: min(10, len(affected_active))]
    polish_edges = list(stage_block)
    polish_edges.extend(
        index
        for index in sorted(source_active, key=remove_rank, reverse=True)
        if index not in polish_edges
    )
    for offset, index in enumerate(polish_edges[:16]):
        current = int(source[index])
        polish_stages = {
            max(1, current - 1),
            min(max_stage, current + 1),
            *preferred_stages(source, index),
        }
        for stage in sorted(polish_stages):
            if stage == int(source[index]):
                continue
            local = source.copy()
            local[index] = stage
            add_candidate(local, f"stage_polish:o{offset}:s{stage}", "stage_polish")
    for variant in range(4):
        local = source.copy()
        for position, index in enumerate(stage_block):
            stages = preferred_stages(local, index)
            local[index] = stages[(variant + position) % len(stages)]
        add_candidate(local, f"stage_block:v{variant}", "stage_block")

    # Same-size stream relayouts and connected chain replacements.
    for offset, remove_index in enumerate(affected_active[:12]):
        for variant in range(4):
            replacement_candidate(
                [remove_index],
                1,
                variant + offset,
                f"pair_swap:o{offset}",
                "pair_swap",
            )

    for width in (2, 3, 4, 5):
        if len(affected_active) < width:
            continue
        for offset in range(min(4, len(affected_active) - width + 1)):
            remove_indices = affected_active[offset : offset + width]
            for variant in range(3):
                replacement_candidate(
                    remove_indices,
                    width,
                    variant + offset,
                    f"stream_block:w{width}:o{offset}",
                    "stream_block",
                )
                replacement_candidate(
                    remove_indices,
                    width,
                    variant + offset + 2,
                    f"alternating_chain:w{width}:o{offset}",
                    "alternating_chain",
                )

    # Replace utility service by one or more process matches on the same streams.
    utility_remove = [
        index
        for index in affected_active
        if _edge_kind(match_set.matches[index]) in {"hu", "cu"}
    ]
    utility_remove.extend(
        index
        for index in source_proxy.get("replaceable_utility", []) or []
        if isinstance(index, int) and index not in utility_remove
    )
    for width in (1, 2):
        if len(utility_remove) < width:
            continue
        for offset in range(min(5, len(utility_remove) - width + 1)):
            remove_indices = utility_remove[offset : offset + width]
            for variant in range(4):
                replacement_candidate(
                    remove_indices,
                    width + (variant % 2),
                    variant + offset,
                    f"utility_to_process:w{width}:o{offset}",
                    "utility_to_process",
                )

    # Split and merge alter unit count by one while preserving stream affinity.
    process_remove = [
        index for index in affected_active if _edge_kind(match_set.matches[index]) == "process"
    ]
    for index in process_remove[:8]:
        for variant in range(3):
            replacement_candidate([index], 2, variant, f"process_split:{index}", "process_split_merge")
    for offset in range(min(8, max(0, len(process_remove) - 1))):
        pair = process_remove[offset : offset + 2]
        h0, c0 = match_set.matches[pair[0]]
        h1, c1 = match_set.matches[pair[1]]
        if h0 == h1 or c0 == c1:
            for variant in range(3):
                replacement_candidate(pair, 1, variant, f"process_merge:o{offset}", "process_split_merge")

    # A residual-focused rebuild starts from the actual macro-destroyed state.
    residual_base = destroyed.copy()
    missing_count = max(1, target_active - sum(int(value) > 0 for value in residual_base))
    for variant in range(8):
        local = residual_base.copy()
        selected: list[int] = []
        pool = [index for index in inactive_process if int(local[index]) <= 0]
        for position in range(missing_count + (variant % 2)):
            if not pool:
                break
            ranked = sorted(pool, key=lambda index: add_rank(index, selected), reverse=True)
            width = min(len(ranked), 4 + variant)
            pick = ranked[(variant + position) % width]
            selected.append(pick)
            pool.remove(pick)
            stages = preferred_stages(local, pick)
            local[pick] = stages[(variant + position) % len(stages)]
        local = restore_coverage(local, variant)
        add_candidate(local, f"residual_block:v{variant}", "residual_block")

    family_order = {
        "stage_polish": 0,
        "stage_block": 1,
        "utility_to_process": 2,
        "stream_block": 3,
        "alternating_chain": 4,
        "process_split_merge": 5,
        "residual_block": 6,
    }
    rows.sort(
        key=lambda row: (
            1 if row.get("recent") else 0,
            int(row.get("active_distance", 999)),
            int(row.get("duty_risk", 999)),
            0 if 2 <= int(row.get("topology_distance", 0)) <= 10 else 1,
            float(row.get("thermal_score", 1e99)),
            float(row.get("cheap_score", 1e99)),
            family_order.get(str(row.get("family")), 99),
        )
    )
    return rows[: max(1, int(limit))]


def _build_backbone_migration_candidates(
    case: str,
    data: tuple[Any, ...],
    state: list[int],
    match_set: HENMatchSet,
    strategy: HENStrategyProgram | None = None,
    destroy_context: dict[str, Any] | None = None,
    exploration_history: dict[str, Any] | None = None,
    restart_counter: dict[str, int] | None = None,
    limit: int = 160,
) -> list[dict[str, Any]]:
    """Build a process-heat backbone before compressing utility service.

    The operator implements a generic migration policy rather than an endpoint
    topology lookup. It first adds a connected set of thermally reachable
    process matches, then emits conservative and balanced variants that remove
    utility matches only on streams served by that set. The local pool is
    retained as the final polish neighborhood.
    """
    _ = case, restart_counter
    context = destroy_context if isinstance(destroy_context, dict) else {}
    history = exploration_history if isinstance(exploration_history, dict) else {}
    max_stage = max(1, int(match_set.max_stage))
    source_raw = context.get("source_state")
    source = (
        [max(0, min(max_stage, int(value))) for value in source_raw]
        if isinstance(source_raw, list) and len(source_raw) == len(match_set.matches)
        else [max(0, min(max_stage, int(value))) for value in state]
    )
    source_key = state_key(source)
    source_active = {index for index, value in enumerate(source) if int(value) > 0}
    source_counts = _structure_counts(data, source, match_set.matches)
    profiles = _thermal_edge_profiles(data, match_set)
    source_proxy = _thermal_state_proxy(data, source, match_set, profiles=profiles)
    hot_loads, cold_loads = _stream_duties(data)
    total_process_load = max(
        1e-12,
        min(sum(float(value) for value in hot_loads.values()), sum(float(value) for value in cold_loads.values())),
    )
    raw_scores = context.get("destroy_raw_scores")
    if not isinstance(raw_scores, list) or len(raw_scores) != len(match_set.matches):
        raw_scores = context.get("destroy_scores")
    edge_scores = finite_scores(raw_scores, len(match_set.matches), default=1.0)
    public_features = build_hen_public_edge_features(
        data,
        source,
        match_set,
        destroy_context=context,
        source_state=source,
        physical_profiles=profiles,
        solver_context=_valid_hen_solve_context(
            history.get("_solver_context"), source, len(match_set.matches)
        ),
    )
    coupling = context.get("destroy_repair_coupling", {})
    if not isinstance(coupling, dict):
        coupling = {}
    affected_hot = {str(value) for value in coupling.get("affected_hot", []) or []}
    affected_cold = {str(value) for value in coupling.get("affected_cold", []) or []}
    reference = history.get("_reference", {}) if isinstance(history, dict) else {}
    try:
        stagnation = int(reference.get("stagnation_steps", 0) or 0) if isinstance(reference, dict) else 0
    except Exception:
        stagnation = 0
    try:
        max_topology_distance = int(os.environ.get("LELMIN_HEN_BACKBONE_MIGRATION_MAX_TOPOLOGY_DISTANCE", "24"))
    except Exception:
        max_topology_distance = 24
    max_topology_distance = max(8, min(40, max_topology_distance))

    def coverage_ok(local: Sequence[int]) -> bool:
        hot_counts, cold_counts = coverage_counts(data, local, match_set.matches)
        return all(value > 0 for value in hot_counts.values()) and all(value > 0 for value in cold_counts.values())

    def preferred_stage(local: Sequence[int], index: int, variant: int) -> int:
        profile = profiles[index]
        candidates = [
            int(profile.get("best_stage", 1)),
            max(1, int(profile.get("best_stage", 1)) - 1),
            min(max_stage, int(profile.get("best_stage", 1)) + 1),
        ]
        strategy_stage = _structure_stage(
            strategy,
            index,
            data,
            local,
            match_set,
            sum(int(value) > 0 for value in local),
        )
        candidates.append(max(1, min(max_stage, int(strategy_stage))))
        candidates = list(dict.fromkeys(max(1, min(max_stage, stage)) for stage in candidates))

        def conflict(stage: int) -> int:
            h, c = match_set.matches[index]
            return sum(
                int(h != "HU" and h == match_set.matches[other][0])
                + int(c != "CU" and c == match_set.matches[other][1])
                for other, value in enumerate(local)
                if other != index and int(value) == int(stage)
            )

        candidates.sort(
            key=lambda stage: (
                conflict(stage),
                -float((profile.get("stage_q_upper") or {}).get(stage, 0.0)),
                -float((profile.get("stage_margin") or {}).get(stage, -1e9)),
            )
        )
        width = min(3, len(candidates))
        return int(candidates[int(variant) % max(1, width)])

    inactive_process = [
        index
        for index, value in enumerate(source)
        if int(value) <= 0
        and _edge_kind(match_set.matches[index]) == "process"
        and float(profiles[index].get("best_q_upper", 0.0)) > 1e-9
        and _legacy_gap(data, match_set.matches[index]) > 0.0
    ]
    utility_indices = [
        index
        for index in source_active
        if _edge_kind(match_set.matches[index]) in {"hu", "cu"}
    ]
    replaceable_utility = {
        int(index)
        for index in source_proxy.get("replaceable_utility", []) or []
        if isinstance(index, int)
    }
    source_hot_residual = {
        str(stream): max(0.0, float(value))
        for stream, value in (source_proxy.get("process_hot_residual", {}) or {}).items()
    }
    source_cold_residual = {
        str(stream): max(0.0, float(value))
        for stream, value in (source_proxy.get("process_cold_residual", {}) or {}).items()
    }

    def edge_capacity(index: int, hot_remaining: dict[str, float], cold_remaining: dict[str, float]) -> float:
        h, c = match_set.matches[index]
        return max(
            0.0,
            min(
                float(profiles[index].get("best_q_upper", 0.0)),
                float(hot_remaining.get(str(h), 0.0)),
                float(cold_remaining.get(str(c), 0.0)),
            ),
        )

    def migration_rank(
        index: int,
        hot_remaining: dict[str, float],
        cold_remaining: dict[str, float],
        selected: Sequence[int],
    ) -> float:
        h, c = match_set.matches[index]
        capacity = edge_capacity(index, hot_remaining, cold_remaining)
        stream_scale = max(
            1e-12,
            min(float(hot_loads.get(str(h), 0.0)), float(cold_loads.get(str(c), 0.0))),
        )
        feature = public_features[index]
        connected = sum(
            int(h == match_set.matches[other][0]) + int(c == match_set.matches[other][1])
            for other in selected
        )
        destroy_affinity = float(str(h) in affected_hot) + float(str(c) in affected_cold)
        utility_affinity = float(
            (source_proxy.get("utility_hot", {}) or {}).get(str(h), 0.0) > 0.0
        ) + float((source_proxy.get("utility_cold", {}) or {}).get(str(c), 0.0) > 0.0)
        return (
            4.5 * capacity / stream_scale
            + 0.55 * max(-1.0, float(feature[2]))
            + 0.45 * max(0.0, float(feature[3]))
            + 0.35 * max(0.0, float(feature[4]))
            + 0.22 * float(edge_scores[index])
            + 0.80 * min(2, connected)
            + 0.55 * destroy_affinity
            + 0.70 * utility_affinity
        )

    def build_plan(width: int, variant: int) -> tuple[list[int], dict[str, float], dict[str, float], float]:
        hot_remaining = dict(source_hot_residual)
        cold_remaining = dict(source_cold_residual)
        selected: list[int] = []
        pool = list(inactive_process)
        allocated = 0.0
        while pool and len(selected) < max(1, int(width)):
            ranked = sorted(
                pool,
                key=lambda index: migration_rank(index, hot_remaining, cold_remaining, selected),
                reverse=True,
            )
            if selected:
                connected = [
                    index
                    for index in ranked
                    if any(
                        match_set.matches[index][0] == match_set.matches[other][0]
                        or match_set.matches[index][1] == match_set.matches[other][1]
                        for other in selected
                    )
                ]
                # Prefer a connected chain, but permit a second component when
                # the first component has exhausted its residual heat.
                if connected and len(selected) < max(2, int(width) - 1):
                    ranked = connected
            elif affected_hot or affected_cold:
                affected = [
                    index
                    for index in ranked
                    if str(match_set.matches[index][0]) in affected_hot
                    or str(match_set.matches[index][1]) in affected_cold
                ]
                if affected:
                    ranked = affected
            shortlist = ranked[: min(len(ranked), 2 + (variant % 4))]
            pick = shortlist[(variant + len(selected)) % len(shortlist)]
            capacity = edge_capacity(pick, hot_remaining, cold_remaining)
            if capacity <= 1e-9:
                pool.remove(pick)
                continue
            h, c = match_set.matches[pick]
            selected.append(pick)
            pool.remove(pick)
            hot_remaining[str(h)] = max(0.0, hot_remaining.get(str(h), 0.0) - capacity)
            cold_remaining[str(c)] = max(0.0, cold_remaining.get(str(c), 0.0) - capacity)
            allocated += capacity
        return selected, hot_remaining, cold_remaining, allocated

    def estimate_allocation(selected: Sequence[int]) -> float:
        hot_remaining = dict(source_hot_residual)
        cold_remaining = dict(source_cold_residual)
        allocated = 0.0
        for index in selected:
            capacity = edge_capacity(index, hot_remaining, cold_remaining)
            h, c = match_set.matches[index]
            hot_remaining[str(h)] = max(0.0, hot_remaining.get(str(h), 0.0) - capacity)
            cold_remaining[str(c)] = max(0.0, cold_remaining.get(str(c), 0.0) - capacity)
            allocated += capacity
        return allocated

    def utility_removal_rank(
        index: int,
        selected: Sequence[int],
        hot_remaining: dict[str, float],
        cold_remaining: dict[str, float],
    ) -> float:
        h, c = match_set.matches[index]
        if h == "HU":
            load = max(float(cold_loads.get(str(c), 0.0)), 1e-12)
            residual_fraction = float(cold_remaining.get(str(c), load)) / load
            served = any(match_set.matches[edge][1] == c for edge in selected)
        else:
            load = max(float(hot_loads.get(str(h), 0.0)), 1e-12)
            residual_fraction = float(hot_remaining.get(str(h), load)) / load
            served = any(match_set.matches[edge][0] == h for edge in selected)
        return (
            3.0 * float(served)
            + 2.0 * max(0.0, 1.0 - residual_fraction)
            + 1.5 * float(index in replaceable_utility)
            + 0.20 * float(edge_scores[index])
        )

    recent_keys = {
        tuple(int(value) for value in event.get("state_key", []))
        for event in history.get("_recent_events", [])
        if isinstance(event, dict) and event.get("state_key")
    }
    rows: list[dict[str, Any]] = []
    seen: set[tuple[int, ...]] = {source_key}

    def add_row(
        local: Sequence[int],
        label: str,
        family: str,
        selected: Sequence[int],
        removed_utility: Sequence[int],
        allocated: float,
        phase: str,
    ) -> None:
        candidate = [max(0, min(max_stage, int(value))) for value in local]
        if len(candidate) != len(match_set.matches) or not coverage_ok(candidate):
            return
        key = state_key(candidate)
        if key in seen or key in recent_keys:
            return
        move = _candidate_move_info(source, candidate, match_set.matches, label)
        topology_distance = len(move["added"]) + len(move["removed"])
        if topology_distance <= 0 or topology_distance > max_topology_distance:
            return
        seen.add(key)
        counts = _structure_counts(data, candidate, match_set.matches)
        proxy = _thermal_state_proxy(data, candidate, match_set, profiles=profiles)
        affected_streams = {
            str(value)
            for edge in selected
            for value in match_set.matches[edge]
            if value not in {"HU", "CU"}
        }
        process_delta = int(counts.process - source_counts.process)
        utility_delta = int((counts.hu + counts.cu) - (source_counts.hu + source_counts.cu))
        active_delta = int(counts.active - source_counts.active)
        transition_score = (
            4.0 * float(allocated) / total_process_load
            + 0.45 * max(0, process_delta)
            + 0.75 * max(0, -utility_delta)
            - 0.18 * max(0, active_delta - 3)
            - 0.10 * int(proxy.get("bad_process") is not None and len(proxy.get("bad_process", [])))
        )
        move.update(
            {
                "state": candidate,
                "state_key": list(key),
                "family": family,
                "coverage_ok": True,
                "active": int(counts.active),
                "process": int(counts.process),
                "hu": int(counts.hu),
                "cu": int(counts.cu),
                "active_distance": abs(active_delta),
                "topology_distance": int(topology_distance),
                "thermal_score": float(proxy.get("thermal_score", 1e99)),
                "cheap_score": float(_cheap_feasibility_score(data, candidate, match_set)),
                "duty_risk": int(len(proxy.get("bad_process", []) or [])),
                "duty_risk_rate": float(len(proxy.get("bad_process", []) or []))
                / max(1.0, float(counts.process)),
                "recent": False,
                "transition_score": float(transition_score),
                "physical_transition": {
                    "phase": phase,
                    "process_delta": process_delta,
                    "utility_delta": utility_delta,
                    "active_delta": active_delta,
                    "planned_process_edges": [int(index) for index in selected],
                    "planned_utility_removals": [int(index) for index in removed_utility],
                    "estimated_recovered_heat": float(allocated),
                    "estimated_recovered_fraction": float(allocated) / total_process_load,
                    "affected_streams": sorted(affected_streams),
                },
            }
        )
        rows.append(move)

    widths = (2, 3, 4, 6) if stagnation < 20 else (3, 5, 8, 10, 12)
    for width in widths:
        for variant in range(4):
            selected, hot_remaining, cold_remaining, allocated = build_plan(width, variant)
            if not selected:
                continue
            bridge = source.copy()
            bridge_edges = selected[:3]
            for position, index in enumerate(bridge_edges):
                bridge[index] = preferred_stage(bridge, index, variant + position)
            add_row(
                bridge,
                f"backbone_bridge:w{len(bridge_edges)}:v{variant}",
                "backbone_bridge",
                bridge_edges,
                [],
                estimate_allocation(bridge_edges),
                "bridge",
            )

            local = source.copy()
            for position, index in enumerate(selected):
                local[index] = preferred_stage(local, index, variant + position)
            ranked_utility = sorted(
                utility_indices,
                key=lambda index: utility_removal_rank(index, selected, hot_remaining, cold_remaining),
                reverse=True,
            )
            served_utility = [
                index
                for index in ranked_utility
                if utility_removal_rank(index, selected, hot_remaining, cold_remaining) >= 3.0
            ]
            for mode, remove_count in (
                ("conservative", max(1, len(selected) - 2)),
                ("balanced", max(1, len(selected) - 1)),
                ("compression", len(selected)),
            ):
                removals = served_utility[: min(len(served_utility), remove_count)]
                migrated = local.copy()
                for index in removals:
                    migrated[index] = 0
                add_row(
                    migrated,
                    f"backbone_migration:{mode}:w{len(selected)}:v{variant}",
                    "backbone_migration" if mode != "compression" else "utility_compression",
                    selected,
                    removals,
                    allocated,
                    mode,
                )

    # Keep smaller macro moves as the polish part of the same operator.
    local_limit = max(24, min(int(limit), int(limit) // 2 + 16))
    local_rows = _build_macro_motif_candidates(
        case,
        data,
        state,
        match_set,
        strategy=strategy,
        destroy_context=context,
        exploration_history=history,
        restart_counter=restart_counter,
        limit=local_limit,
    )
    for row in local_rows:
        candidate = row.get("state")
        if not isinstance(candidate, list):
            continue
        key = state_key(candidate)
        if key in seen:
            continue
        seen.add(key)
        row = dict(row)
        row.setdefault("transition_score", 0.0)
        candidate_counts = _structure_counts(data, candidate, match_set.matches)
        local_move = _candidate_move_info(source, candidate, match_set.matches, str(row.get("label", "polish")))
        affected_streams = {
            str(value)
            for edge in local_move["added"] + local_move["removed"]
            for value in match_set.matches[edge]
            if value not in {"HU", "CU"}
        }
        row.setdefault(
            "physical_transition",
            {
                "phase": "polish",
                "process_delta": int(candidate_counts.process - source_counts.process),
                "utility_delta": int(
                    (candidate_counts.hu + candidate_counts.cu) - (source_counts.hu + source_counts.cu)
                ),
                "active_delta": int(candidate_counts.active - source_counts.active),
                "estimated_recovered_heat": 0.0,
                "estimated_recovered_fraction": 0.0,
                "affected_streams": sorted(affected_streams),
            },
        )
        rows.append(row)

    family_order = {
        "backbone_bridge": 0,
        "backbone_migration": 1,
        "utility_compression": 2,
        "stage_polish": 3,
        "stage_block": 4,
        "utility_to_process": 5,
        "stream_block": 6,
        "alternating_chain": 7,
        "process_split_merge": 8,
        "residual_block": 9,
    }
    rows.sort(
        key=lambda row: (
            family_order.get(str(row.get("family")), 99),
            -float(row.get("transition_score", 0.0)),
            float(row.get("duty_risk_rate", 1.0)),
            float(row.get("thermal_score", 1e99)),
            float(row.get("cheap_score", 1e99)),
        )
    )
    return rows[: max(1, int(limit))]


def _build_physical_context_candidates(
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
    """Add solver-Q pruning neighborhoods ahead of backbone migration."""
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
    actual_rows: list[dict[str, Any]] = []
    seen: set[tuple[int, ...]] = {state_key(source)}
    if solved is not None and int(solved.get("detail_edge_count", 0)) > 0:
        actual_q = finite_scores(solved.get("actual_q"), len(source), default=0.0)
        actual_area = finite_scores(solved.get("actual_area"), len(source), default=0.0)
        hot_loads, cold_loads = _stream_duties(data)
        source_counts = _structure_counts(data, source, match_set.matches)
        coverage_floor = max(1, len(data[0]), len(data[4]))
        active = [index for index, value in enumerate(source) if int(value) > 0]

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

        area_ratios = [
            actual_area[index] / max(actual_q[index], 1e-12)
            for index in active
            if actual_area[index] > 0.0
        ]
        area_scale = max(area_ratios, default=1.0)

        def prune_priority(index: int) -> float:
            q_fraction = actual_q[index] / stream_scale(index)
            area_burden = actual_area[index] / max(actual_q[index], 1e-12) / max(area_scale, 1e-12)
            kind = _edge_kind(match_set.matches[index])
            return (
                5.0 * float(q_fraction <= 1e-6)
                + 2.5 * max(0.0, 1.0 - q_fraction / 0.04)
                + 0.8 * area_burden
                + 0.35 * float(kind in {"hu", "cu"})
            )

        ranked = sorted(active, key=prune_priority, reverse=True)
        removable = [
            index
            for index in ranked
            if len(active) > coverage_floor
            and actual_q[index] / stream_scale(index) <= 0.05
            and _coverage_safe_without(data, source, match_set.matches, index)
        ]

        def add_prune_row(local: list[int], removed: Sequence[int], family: str, label: str) -> None:
            key = state_key(local)
            if key in seen or sum(int(value) > 0 for value in local) < coverage_floor:
                return
            hot_counts, cold_counts = coverage_counts(data, local, match_set.matches)
            if not all(value > 0 for value in hot_counts.values()) or not all(value > 0 for value in cold_counts.values()):
                return
            seen.add(key)
            counts = _structure_counts(data, local, match_set.matches)
            removed_q = sum(actual_q[index] for index in removed)
            removed_area = sum(actual_area[index] for index in removed)
            actual_rows.append(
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
                    "active_distance": abs(int(counts.active) - int(source_counts.active)),
                    "topology_distance": len(removed),
                    "duty_risk": 0,
                    "duty_risk_rate": float(removed_q)
                    / max(1e-12, sum(float(value) for value in actual_q)),
                    "transition_score": sum(prune_priority(index) for index in removed),
                    "physical_transition": {
                        "phase": "actual_q_compression",
                        "process_delta": int(counts.process - source_counts.process),
                        "utility_delta": int(
                            (counts.hu + counts.cu) - (source_counts.hu + source_counts.cu)
                        ),
                        "active_delta": int(counts.active - source_counts.active),
                        "removed_edges": [int(index) for index in removed],
                        "removed_actual_q": float(removed_q),
                        "removed_area": float(removed_area),
                    },
                }
            )

        for position, index in enumerate(removable[:12]):
            local = source.copy()
            local[index] = 0
            kind = _edge_kind(match_set.matches[index])
            family = "actual_utility_compression" if kind in {"hu", "cu"} else "actual_lowq_prune"
            add_prune_row(local, [index], family, f"{family}:o{position}")

        for width in (2, 3, 4):
            local = source.copy()
            removed: list[int] = []
            for index in removable:
                if len(removed) >= width or sum(int(value) > 0 for value in local) <= coverage_floor:
                    break
                if not _coverage_safe_without(data, local, match_set.matches, index):
                    continue
                local[index] = 0
                removed.append(index)
            if len(removed) >= 2:
                add_prune_row(local, removed, "actual_lowq_batch", f"actual_lowq_batch:w{len(removed)}")

    migration_rows = _build_backbone_migration_candidates(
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
    for row in migration_rows:
        candidate = row.get("state")
        if not isinstance(candidate, list):
            continue
        key = state_key(candidate)
        if key not in seen:
            seen.add(key)
            actual_rows.append(row)
    return actual_rows[: max(1, int(limit))]


__all__ = (
    "_build_macro_motif_candidates",
    "_build_backbone_migration_candidates",
    "_build_physical_context_candidates",
)
