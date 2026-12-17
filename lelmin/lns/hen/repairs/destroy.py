"""Internal HEN repair component: destroy."""

from __future__ import annotations

import random
import os
from collections import Counter, defaultdict
from typing import Any, Callable, Sequence

from ....profiles import HENMatchSet
from ...common import finite_scores

from ..physics import (
    _stream_duties,
    _thermal_edge_profiles,
    _thermal_state_proxy,
)

from ..strategy import (
    _compute_destroy_scores,
    _dynamic_adjust_destroy_scores,
    _dynamic_destroy_stats,
    _select_diverse_destroy_set,
)


def _destroy_macro_motif_v24_with_context(
    score_fn: Callable,
    data: tuple[Any, ...],
    state: list[int],
    match_set: HENMatchSet,
    k: int,
    exploration_history: dict[str, Any],
    restart_counter: dict[str, int],
) -> tuple[list[int], dict[str, Any]]:
    """Destroy a connected physical block while retaining score guidance.

    The edge score chooses promising seeds. The remainder of the block is grown
    through shared streams, utility replacement, residual load, or stage
    conflicts. No historical state or case-specific edge identifier is read.
    """
    raw_scores = _compute_destroy_scores(
        score_fn,
        data,
        state,
        match_set,
        exploration_history,
        restart_counter,
    )
    scores, dynamic_meta = _dynamic_adjust_destroy_scores(
        data,
        state,
        match_set,
        raw_scores,
        exploration_history,
    )
    active = [index for index, value in enumerate(state) if int(value) > 0]
    if not active:
        return state.copy(), {
            "source_state": state.copy(),
            "destroyed_state": state.copy(),
            "dropped": [],
            "destroy_scores": scores,
            "destroy_raw_scores": raw_scores,
            "destroy_k": int(k),
            "destroy_dynamic": {**dynamic_meta, "macro_motif": "empty"},
            "destroy_repair_coupling": {"enabled": True, "mode": "macro_motif_v24"},
        }

    reference = exploration_history.get("_reference", {}) if isinstance(exploration_history, dict) else {}
    try:
        stagnation = int(reference.get("stagnation_steps", 0) or 0) if isinstance(reference, dict) else 0
    except Exception:
        stagnation = 0
    target = max(2, min(8, int(k)))
    if stagnation >= 20:
        target = min(10, target + 2)
    target = min(len(active), target)
    profiles = _thermal_edge_profiles(data, match_set)
    proxy = _thermal_state_proxy(data, state, match_set, profiles=profiles)
    delete_scores = finite_scores(proxy.get("delete_scores"), len(state), default=0.0)
    hot_loads, cold_loads = _stream_duties(data)
    hot_residual = proxy.get("process_hot_residual", {}) or {}
    cold_residual = proxy.get("process_cold_residual", {}) or {}
    replaceable = {
        int(index)
        for index in proxy.get("replaceable_utility", []) or []
        if isinstance(index, int)
    }
    stats = _dynamic_destroy_stats(exploration_history)
    drop_counter: Counter[tuple[int, ...]] = stats["drop_counter"]
    if os.environ.get("LELMIN_HEN_SCORE_OWNS_HISTORY") == "1":
        drop_counter = Counter()  # Shared exclusion of nonseparable set-history penalty.

    incident_hot: defaultdict[str, list[int]] = defaultdict(list)
    incident_cold: defaultdict[str, list[int]] = defaultdict(list)
    for index in active:
        h, c = match_set.matches[index]
        if h != "HU":
            incident_hot[str(h)].append(index)
        if c != "CU":
            incident_cold[str(c)].append(index)

    ownership = os.environ.get("LELMIN_HEN_SCORE_OWNERSHIP", "legacy").strip().lower()
    default_auxiliary = "0.0" if ownership in {"flat", "top3", "si_g_destroy_repair", "si_g_owns_physics", "random"} else "0.75"
    auxiliary_weight = max(0.0, float(os.environ.get("LELMIN_HEN_MACRO_AUX_WEIGHT", default_auxiliary)))

    def physical_rank(index: int) -> float:
        return float(scores[index]) + auxiliary_weight * float(delete_scores[index])

    def fill_connected(seed: Sequence[int], preferred: Sequence[int]) -> tuple[int, ...]:
        selected: list[int] = []
        selected_set: set[int] = set()
        for index in seed:
            if index in active and index not in selected_set:
                selected.append(index)
                selected_set.add(index)
            if len(selected) >= target:
                return tuple(sorted(selected))
        pool = [index for index in preferred if index in active and index not in selected_set]
        while len(selected) < target:
            selected_hot = {
                str(match_set.matches[index][0])
                for index in selected
                if match_set.matches[index][0] != "HU"
            }
            selected_cold = {
                str(match_set.matches[index][1])
                for index in selected
                if match_set.matches[index][1] != "CU"
            }
            candidates = pool or [index for index in active if index not in selected_set]
            if not candidates:
                break
            connected_candidates = [
                index
                for index in candidates
                if (
                    match_set.matches[index][0] != "HU"
                    and str(match_set.matches[index][0]) in selected_hot
                )
                or (
                    match_set.matches[index][1] != "CU"
                    and str(match_set.matches[index][1]) in selected_cold
                )
            ]
            if selected and not connected_candidates:
                break
            candidates = connected_candidates or candidates
            pick = max(
                candidates,
                key=lambda index: (
                    1.6
                    * float(
                        (match_set.matches[index][0] != "HU" and str(match_set.matches[index][0]) in selected_hot)
                        or (match_set.matches[index][1] != "CU" and str(match_set.matches[index][1]) in selected_cold)
                    )
                    + physical_rank(index)
                    + random.random() * 0.08
                ),
            )
            selected.append(pick)
            selected_set.add(pick)
            pool = [index for index in pool if index != pick]
        return tuple(sorted(selected))

    blocks: list[tuple[str, tuple[int, ...], dict[str, Any]]] = []

    for stream, incident in incident_hot.items():
        ranked = sorted(incident, key=physical_rank, reverse=True)
        blocks.append(("stream_block", fill_connected(ranked[:1], ranked), {"hot_streams": [stream]}))
    for stream, incident in incident_cold.items():
        ranked = sorted(incident, key=physical_rank, reverse=True)
        blocks.append(("stream_block", fill_connected(ranked[:1], ranked), {"cold_streams": [stream]}))

    for index in sorted(replaceable, key=physical_rank, reverse=True)[:8]:
        h, c = match_set.matches[index]
        related = []
        if h != "HU":
            related.extend(incident_hot.get(str(h), []))
        if c != "CU":
            related.extend(incident_cold.get(str(c), []))
        blocks.append(
            (
                "utility_replacement",
                fill_connected([index], sorted(set(related), key=physical_rank, reverse=True)),
                {},
            )
        )

    residual_streams: list[tuple[float, str, str]] = []
    for stream, load in hot_loads.items():
        residual_streams.append(
            (float(hot_residual.get(str(stream), 0.0)) / max(float(load), 1e-12), "hot", str(stream))
        )
    for stream, load in cold_loads.items():
        residual_streams.append(
            (float(cold_residual.get(str(stream), 0.0)) / max(float(load), 1e-12), "cold", str(stream))
        )
    for _, stream_kind, stream in sorted(residual_streams, reverse=True)[:8]:
        incident = incident_hot.get(stream, []) if stream_kind == "hot" else incident_cold.get(stream, [])
        if incident:
            blocks.append(
                (
                    "residual_block",
                    fill_connected(sorted(incident, key=physical_rank, reverse=True)[:1], incident),
                    {f"{stream_kind}_streams": [stream]},
                )
            )

    stage_seeds = sorted(
        active,
        key=lambda index: (
            sum(
                1
                for other in active
                if other != index
                and int(state[other]) == int(state[index])
                and (
                    (match_set.matches[index][0] != "HU" and match_set.matches[index][0] == match_set.matches[other][0])
                    or (match_set.matches[index][1] != "CU" and match_set.matches[index][1] == match_set.matches[other][1])
                )
            ),
            physical_rank(index),
        ),
        reverse=True,
    )
    for seed in stage_seeds[:6]:
        h, c = match_set.matches[seed]
        related = [
            index
            for index in active
            if int(state[index]) == int(state[seed])
            and (
                (h != "HU" and match_set.matches[index][0] == h)
                or (c != "CU" and match_set.matches[index][1] == c)
            )
        ]
        blocks.append(("stage_block", fill_connected([seed], related), {"stage": int(state[seed])}))

    seed_pool = sorted(active, key=physical_rank, reverse=True)[: min(12, len(active))]
    for seed in seed_pool:
        selected = [seed]
        frontier = [seed]
        while frontier and len(selected) < target:
            current = frontier.pop(0)
            h, c = match_set.matches[current]
            neighbors = []
            if h != "HU":
                neighbors.extend(incident_hot.get(str(h), []))
            if c != "CU":
                neighbors.extend(incident_cold.get(str(c), []))
            for neighbor in sorted(set(neighbors), key=physical_rank, reverse=True):
                if neighbor not in selected:
                    selected.append(neighbor)
                    frontier.append(neighbor)
                if len(selected) >= target:
                    break
        blocks.append(("alternating_chain", fill_connected(selected, active), {}))

    unique: dict[tuple[int, ...], tuple[str, tuple[int, ...], dict[str, Any]]] = {}
    for motif, block, meta in blocks:
        if len(block) >= min(2, target):
            unique.setdefault(block, (motif, block, meta))
    if not unique:
        ranked = sorted(active, key=physical_rank, reverse=True)
        fallback = fill_connected(ranked[:1], ranked)
        unique[fallback] = ("score_block", fallback, {})

    ranked_blocks: list[tuple[float, str, tuple[int, ...], dict[str, Any]]] = []
    for motif, block, meta in unique.values():
        raw_value = sum(physical_rank(index) for index in block)
        stream_links = 0
        for left_pos, left in enumerate(block):
            lh, lc = match_set.matches[left]
            for right in block[left_pos + 1 :]:
                rh, rc = match_set.matches[right]
                stream_links += int(lh != "HU" and lh == rh) + int(lc != "CU" and lc == rc)
        repeat_penalty = 2.0 * float(drop_counter.get(tuple(sorted(block)), 0))
        value = raw_value + 0.30 * float(stream_links) - repeat_penalty + random.random() * 0.20
        ranked_blocks.append((value, motif, block, meta))
    ranked_blocks.sort(reverse=True, key=lambda item: item[0])
    if os.environ.get("LELMIN_HEN_RANK_SAMPLING", "0") == "1":
        from ..rank_sampling import sample_ranked_subset
        shortlist = ranked_blocks
        selected_pos = sample_ranked_subset(
            list(range(len(shortlist))), [row[0] for row in shortlist], 1
        )[0]
    else:
        shortlist = ranked_blocks[: min(5, len(ranked_blocks))]
        weights = [max(1e-6, value - shortlist[-1][0] + 0.25) for value, _, _, _ in shortlist]
        selected_pos = random.choices(range(len(shortlist)), weights=weights, k=1)[0]
    _, motif, drop, motif_meta = shortlist[selected_pos]

    destroyed = state.copy()
    for index in drop:
        destroyed[index] = 0
    affected_hot = sorted(
        {str(match_set.matches[index][0]) for index in drop if match_set.matches[index][0] != "HU"}
    )
    affected_cold = sorted(
        {str(match_set.matches[index][1]) for index in drop if match_set.matches[index][1] != "CU"}
    )
    context = {
        "source_state": state.copy(),
        "destroyed_state": destroyed.copy(),
        "dropped": list(drop),
        "destroy_scores": scores,
        "destroy_raw_scores": raw_scores,
        "destroy_k": int(k),
        "destroy_dynamic": {
            **dynamic_meta,
            "macro_motif": motif,
            "target_count": int(target),
            "candidate_blocks": len(ranked_blocks),
            "selected_repeat_count": int(drop_counter.get(tuple(sorted(drop)), 0)),
        },
        "destroy_repair_coupling": {
            "enabled": True,
            "mode": "macro_motif_v24",
            "motif": motif,
            "affected_hot": affected_hot,
            "affected_cold": affected_cold,
            **motif_meta,
        },
    }
    return destroyed, context


def _destroy_by_score_with_context(
    score_fn: Callable,
    data: tuple[Any, ...],
    state: list[int],
    match_set: HENMatchSet,
    k: int,
    exploration_history: dict[str, Any],
    restart_counter: dict[str, int],
) -> tuple[list[int], dict[str, Any]]:
    raw_scores = _compute_destroy_scores(score_fn, data, state, match_set, exploration_history, restart_counter)
    scores, dynamic_meta = _dynamic_adjust_destroy_scores(data, state, match_set, raw_scores, exploration_history)
    repair_coupling_meta: dict[str, Any] = {"enabled": False}
    active = [i for i, v in enumerate(state) if int(v) > 0]
    drop, selection_meta = _select_diverse_destroy_set(
        active,
        scores,
        max(1, min(k, len(active))),
        exploration_history,
    )
    drop = sorted(drop)
    nxt = state.copy()
    for i in drop:
        nxt[i] = 0
    context = {
        "source_state": state.copy(),
        "destroyed_state": nxt.copy(),
        "dropped": drop,
        "destroy_scores": scores,
        "destroy_raw_scores": raw_scores,
        "destroy_k": int(k),
        "destroy_dynamic": {**dynamic_meta, **selection_meta},
        "destroy_repair_coupling": repair_coupling_meta,
    }
    return nxt, context


def _destroy_local_score_block_with_context(
    score_fn: Callable,
    data: tuple[Any, ...],
    state: list[int],
    match_set: HENMatchSet,
    k: int,
    exploration_history: dict[str, Any],
    restart_counter: dict[str, int],
) -> tuple[list[int], dict[str, Any]]:
    """Remove exactly one or two score-ranked edges for conditional repair."""
    destroyed, context = _destroy_by_score_with_context(
        score_fn,
        data,
        state,
        match_set,
        max(1, min(2, int(k))),
        exploration_history,
        restart_counter,
    )
    coupling = dict(context.get("destroy_repair_coupling", {}))
    coupling.update({"enabled": True, "mode": "local_score_block"})
    context["destroy_repair_coupling"] = coupling
    return destroyed, context


__all__ = (
    "_destroy_macro_motif_v24_with_context",
    "_destroy_by_score_with_context",
    "_destroy_local_score_block_with_context",
)
