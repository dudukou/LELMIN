"""Internal HEN repair component: support."""

from __future__ import annotations

import os
from collections import Counter, defaultdict
from typing import Any, Sequence

from ....profiles import HENMatchSet, Match

from ..physics import _edge_kind


def _repair_label_bucket(label: Any) -> str:
    text = str(label or "")
    if not text:
        return "unknown"
    for token in (
        "pair_keep_chain",
        "staged_pair_keep",
        "utility_pair_compression",
        "utility_to_process",
        "destroyed_residual_add",
        "structured_from_destroyed",
        "feasible_from_destroyed",
        "threshold_pair",
        "threshold_utility",
        "threshold_process",
        "post_stage_predict",
        "post_stage_local_mean",
        "post_stage_shift",
    ):
        if token in text:
            return token
    return text.split("_post_", 1)[0][:80]


def _repair_move_pattern(
    match_set: HENMatchSet,
    added: Sequence[int],
    removed: Sequence[int],
) -> tuple[str, ...]:
    parts: list[str] = []
    for prefix, values in (("+", added), ("-", removed)):
        for i in values:
            if 0 <= int(i) < len(match_set.matches):
                parts.append(f"{prefix}{_edge_kind(match_set.matches[int(i)])}")
    return tuple(sorted(parts))


def _repair_backbone_signature(
    state: Sequence[int],
    match_set: HENMatchSet,
) -> tuple[int, ...]:
    return tuple(
        i
        for i, value in enumerate(state)
        if int(value) > 0 and _edge_kind(match_set.matches[i]) == "process"
    )


def _parse_int_env_list(name: str, default: Sequence[int]) -> tuple[int, ...]:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return tuple(int(v) for v in default)
    values: list[int] = []
    for item in raw.replace(";", ",").split(","):
        item = item.strip()
        if not item:
            continue
        try:
            values.append(int(item))
        except Exception:
            pass
    return tuple(values or [int(v) for v in default])


def _parse_float_env_list(name: str, default: Sequence[float]) -> tuple[float, ...]:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return tuple(float(v) for v in default)
    values: list[float] = []
    for item in raw.replace(";", ",").split(","):
        item = item.strip()
        if not item:
            continue
        try:
            values.append(float(item))
        except Exception:
            pass
    return tuple(values or [float(v) for v in default])


def _parse_name_env_list(name: str, default: Sequence[str]) -> tuple[str, ...]:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return tuple(str(v) for v in default)
    values = [item.strip() for item in raw.replace(";", ",").split(",") if item.strip()]
    return tuple(values or [str(v) for v in default])


def _graph_cycle_metrics_for_state(state: Sequence[int], matches: Sequence[Match], process_only: bool = False) -> tuple[int, int]:
    adjacency: dict[str, set[str]] = defaultdict(set)
    edge_count = 0
    for i, value in enumerate(state):
        if int(value) <= 0:
            continue
        h, c = matches[i]
        if process_only and (h == "HU" or c == "CU"):
            continue
        adjacency[str(h)].add(str(c))
        adjacency[str(c)].add(str(h))
        edge_count += 1
    if not adjacency:
        return 0, 0
    seen: set[str] = set()
    components = 0
    for node in adjacency:
        if node in seen:
            continue
        components += 1
        stack = [node]
        seen.add(node)
        while stack:
            cur = stack.pop()
            for nxt in adjacency[cur]:
                if nxt not in seen:
                    seen.add(nxt)
                    stack.append(nxt)
    cycles = max(0, edge_count - len(adjacency) + components)
    max_degree = max((len(values) for values in adjacency.values()), default=0)
    return int(cycles), int(max_degree)


def _repair_memory_stats(
    exploration_history: dict[str, Any] | None,
    match_set: HENMatchSet,
) -> dict[str, Any]:
    history = exploration_history if isinstance(exploration_history, dict) else {}
    events = history.get("_recent_events", [])
    if not isinstance(events, list):
        events = []
    recent_keys: set[tuple[int, ...]] = set()
    label_good: Counter[str] = Counter()
    label_bad: Counter[str] = Counter()
    added_good: Counter[int] = Counter()
    added_bad: Counter[int] = Counter()
    removed_good: Counter[int] = Counter()
    removed_bad: Counter[int] = Counter()
    pattern_good: Counter[tuple[str, ...]] = Counter()
    pattern_bad: Counter[tuple[str, ...]] = Counter()
    backbone_good: Counter[tuple[int, ...]] = Counter()
    backbone_bad: Counter[tuple[int, ...]] = Counter()
    backbone_seen: Counter[tuple[int, ...]] = Counter()
    feasible_labels: Counter[str] = Counter()
    infeasible_labels: Counter[str] = Counter()

    for event in events[-120:]:
        if not isinstance(event, dict):
            continue
        key_raw = event.get("state_key")
        key: tuple[int, ...] | None = None
        if isinstance(key_raw, (list, tuple)):
            key = tuple(int(v) for v in key_raw)
            recent_keys.add(key)
        label = _repair_label_bucket(event.get("repair_candidate_label"))
        added = [int(i) for i in event.get("added", []) if isinstance(i, int)]
        removed = [int(i) for i in event.get("removed", []) if isinstance(i, int)]
        pattern = _repair_move_pattern(match_set, added, removed)
        try:
            improvement = float(event.get("improvement", 0.0) or 0.0)
        except Exception:
            improvement = 0.0
        repeated = bool(event.get("repeated")) or bool(event.get("cache_hit"))
        feasible = event.get("candidate_tac") is not None
        non_improving = improvement <= 1e-9
        try:
            source_value = event.get("source_search_value")
            candidate_value = event.get("candidate_search_value")
            if source_value is not None and candidate_value is not None:
                non_improving = non_improving and float(candidate_value) >= float(source_value) - 1e-9
        except Exception:
            pass
        good = improvement > 1e-9
        bad = repeated or not feasible or non_improving
        if feasible:
            feasible_labels[label] += 1
        else:
            infeasible_labels[label] += 1
        if key is not None and len(key) == len(match_set.matches):
            backbone = _repair_backbone_signature(key, match_set)
            backbone_seen[backbone] += 1
            if good:
                backbone_good[backbone] += 1
            if bad:
                backbone_bad[backbone] += 1
        if good:
            label_good[label] += 1
            pattern_good[pattern] += 1
            for i in added:
                added_good[i] += 1
            for i in removed:
                removed_good[i] += 1
        if bad:
            label_bad[label] += 1
            pattern_bad[pattern] += 1
            for i in added:
                added_bad[i] += 1
            for i in removed:
                removed_bad[i] += 1

    reference = history.get("_reference", {})
    try:
        stagnation = int(reference.get("stagnation_steps", 0) or 0) if isinstance(reference, dict) else 0
    except Exception:
        stagnation = 0
    return {
        "recent_keys": recent_keys,
        "label_good": label_good,
        "label_bad": label_bad,
        "added_good": added_good,
        "added_bad": added_bad,
        "removed_good": removed_good,
        "removed_bad": removed_bad,
        "pattern_good": pattern_good,
        "pattern_bad": pattern_bad,
        "backbone_good": backbone_good,
        "backbone_bad": backbone_bad,
        "backbone_seen": backbone_seen,
        "feasible_labels": feasible_labels,
        "infeasible_labels": infeasible_labels,
        "stagnation_steps": stagnation,
        "event_count": len(events),
    }


def _select_repair_memory_eval_rows(
    rows: Sequence[dict[str, Any]],
    memory: dict[str, Any] | None,
    match_set: HENMatchSet,
    limit: int,
) -> list[dict[str, Any]]:
    if not memory:
        return list(rows)[: max(1, int(limit))]
    target = max(1, int(limit))
    selected: list[dict[str, Any]] = []
    skipped_recent: list[dict[str, Any]] = []
    skipped_backbone: list[dict[str, Any]] = []
    backbone_counts: Counter[tuple[int, ...]] = Counter()
    label_counts: Counter[str] = Counter()
    backbone_cap = max(1, int(os.environ.get("LELMIN_HEN_REPAIR_MEMORY_BACKBONE_CAP", "2")))
    label_cap = max(2, int(os.environ.get("LELMIN_HEN_REPAIR_MEMORY_LABEL_CAP", "10")))

    for row in rows:
        key_raw = row.get("state_key")
        key = tuple(int(v) for v in key_raw) if isinstance(key_raw, (list, tuple)) else ()
        state_raw = row.get("state")
        state = [int(v) for v in state_raw] if isinstance(state_raw, list) else []
        backbone = _repair_backbone_signature(state, match_set) if state else ()
        label = _repair_label_bucket(row.get("label"))
        if key in memory["recent_keys"] and len(selected) >= max(2, target // 4):
            skipped_recent.append(row)
            continue
        if backbone_counts[backbone] >= backbone_cap and len(selected) >= max(2, target // 3):
            skipped_backbone.append(row)
            continue
        if label_counts[label] >= label_cap and len(selected) >= max(2, target // 3):
            skipped_backbone.append(row)
            continue
        selected.append(row)
        backbone_counts[backbone] += 1
        label_counts[label] += 1
        if len(selected) >= target:
            break

    for row in list(skipped_backbone) + list(skipped_recent) + list(rows):
        if len(selected) >= target:
            break
        if row not in selected:
            selected.append(row)
    return selected[:target]


__all__ = (
    "_repair_label_bucket",
    "_repair_move_pattern",
    "_repair_backbone_signature",
    "_parse_int_env_list",
    "_parse_float_env_list",
    "_parse_name_env_list",
    "_graph_cycle_metrics_for_state",
    "_repair_memory_stats",
    "_select_repair_memory_eval_rows",
)
