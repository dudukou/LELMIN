"""Experimental complete neighborhood-score bundle.

This module is isolated from the published search path.  It provides the
candidate-bundle contract needed by the one-call architecture while preserving
the existing physical scorer adapters.  The bundle contains all destroy
alternatives and the repair alternatives generated for each destroy action.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Mapping, Sequence


def score_neighbor_bundle(
    score_fn: Callable,
    data: tuple[Any, ...],
    state: Sequence[int],
    candidate_bundle: Mapping[str, Any],
    *,
    base: float = 0.0,
    physical_feature: Mapping[str, Any] | None = None,
    solver_context: Mapping[str, Any] | None = None,
    source_state: Sequence[int] | None = None,
    exploration_history: Mapping[str, Any] | None = None,
    restart_counter: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Return destroy, repair, and paired scores for one complete bundle.

    ``candidate_bundle`` must contain ``destroy_actions`` and ``repair_actions``.
    Every repair action carries ``destroy_id`` and ``state``.  The function
    does not run an NLP solver and does not mutate the supplied state.
    """
    destroy_actions = list(candidate_bundle.get("destroy_actions", ()))
    repair_actions = list(candidate_bundle.get("repair_actions", ()))
    matches = candidate_bundle.get("matches", ())
    qs = candidate_bundle.get("qs")
    raw_unified = getattr(score_fn, "_lelmin_unified_raw", None)
    if callable(raw_unified):
        states = [
            list(row.get("state", ())) for row in repair_actions
            if isinstance(row, dict)
        ]
        features = [
            dict(row.get("features", {})) for row in repair_actions
            if isinstance(row, dict)
        ]
        result = raw_unified(
            data,
            list(state),
            list(matches),
            base=base,
            qs=qs,
            exploration_history=exploration_history,
            restart_counter=restart_counter,
            physical_feature=physical_feature,
            solver_context=solver_context,
            source_state=source_state,
            action_features=features,
            action_feature_names=list(candidate_bundle.get("action_feature_names", ())),
            action_states=states,
            candidate_bundle=candidate_bundle,
        )
        if isinstance(result, dict):
            checked_joint_scores(
                result.get("joint_scores", []), [r["destroy_id"] for r in repair_actions]
            )
            return result

    edge_raw = score_fn(
            data,
            list(state),
            list(matches),
            base=base,
            qs=qs,
            exploration_history=exploration_history,
            restart_counter=restart_counter,
            physical_feature=physical_feature,
            solver_context=solver_context,
            source_state=source_state,
        )
    if isinstance(edge_raw, Mapping):
        edge_raw = edge_raw.get("neighbor_scores", ())
    edge_scores = list(edge_raw or ())
    destroy_scores = []
    for row in destroy_actions:
        dropped = row.get("dropped", ()) if isinstance(row, dict) else ()
        indices = [int(i) for i in dropped if 0 <= int(i) < len(edge_scores)]
        values = [float(edge_scores[i]) for i in indices]
        destroy_scores.append(sum(values) / len(values) if values else float(base))

    repair_fn = getattr(score_fn, "_lelmin_repair_action_score", None)
    if not callable(repair_fn):
        repair_fn = score_fn
    repair_states = [
        list(row.get("state", ())) for row in repair_actions
        if isinstance(row, dict)
    ]
    repair_features = [
        dict(row.get("features", {})) for row in repair_actions
        if isinstance(row, dict)
    ]
    repair_scores = []
    if repair_states:
        repair_raw = repair_fn(
                data,
                list(state),
                list(matches),
                base=base,
                qs=qs,
                physical_feature=physical_feature,
                action_features=repair_features,
                action_feature_names=list(
                    candidate_bundle.get("action_feature_names", ())
                ),
                action_states=repair_states,
                solver_context=solver_context,
            )
        if isinstance(repair_raw, Mapping):
            repair_raw = repair_raw.get("repair_scores", ())
        repair_scores = list(repair_raw or ())

    paired = []
    for index, row in enumerate(repair_actions):
        if not isinstance(row, dict):
            continue
        destroy_id = int(row.get("destroy_id", 0))
        if not (0 <= destroy_id < len(destroy_scores)):
            continue
        repair_value = float(repair_scores[index]) if index < len(repair_scores) else 0.0
        destroy_value = float(destroy_scores[destroy_id])
        paired.append(
            {
                "destroy_id": destroy_id,
                "repair_index": index,
                "score": destroy_value + repair_value,
                "destroy_score": destroy_value,
                "repair_score": repair_value,
            }
        )
    paired.sort(key=lambda row: (-float(row["score"]), row["destroy_id"], row["repair_index"]))
    return {
        "destroy_scores": [float(value) if math.isfinite(float(value)) else base
                           for value in destroy_scores],
        "repair_scores": [float(value) if math.isfinite(float(value)) else base
                          for value in repair_scores],
        "joint_scores": paired,
    }


def checked_joint_scores(
    records: list[Mapping[str, Any]], destroy_ids: Sequence[int]
) -> dict[int, tuple[float, float, float]]:
    """Index complete pairs by repair position. An empty list means repair-only."""
    if not isinstance(records, list):
        raise ValueError("unified joint_scores must be a list")
    pairs = {}
    for row in records:
        if not isinstance(row, Mapping):
            raise ValueError("joint_scores entries must be mappings")
        index = row.get("repair_index")
        if type(index) is not int or not 0 <= index < len(destroy_ids) or index in pairs:
            raise ValueError("joint_scores contains an invalid or duplicate repair_index")
        if type(row.get("destroy_id")) is not int or row["destroy_id"] != destroy_ids[index]:
            raise ValueError("joint_scores destroy_id does not match the repair action")
        values = []
        for key in ("destroy_score", "repair_score", "score"):
            try:
                value = float(row[key])
            except (KeyError, TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f"joint_scores entry lacks numeric {key}") from exc
            if not math.isfinite(value):
                raise ValueError("non-finite joint score")
            values.append(value)
        pairs[index] = tuple(values)
    if pairs and len(pairs) != len(destroy_ids):
        raise ValueError("joint_scores must cover every repair action or be empty")
    return pairs
