"""Fixed-duty stage-polish lane used by the HEN topology-stage repair."""

from __future__ import annotations

import math
import os
from collections import defaultdict
from typing import Any, Sequence

from ...common import finite_scores, state_key
from ..physics import (
    _thermal_edge_profiles,
    _valid_hen_solve_context,
)
from ..strategy import (
    _compute_destroy_scores,
    canonical_hen_score_fn,
)
from ..types import HENStrategyProgram
from ....problems.hen.standalone_verify import verify_fixed_solution
from ....profiles import HENMatchSet


def _source_state(
    state: Sequence[int],
    match_set: HENMatchSet,
    destroy_context: dict[str, Any] | None,
) -> list[int]:
    context = destroy_context if isinstance(destroy_context, dict) else {}
    raw = context.get("source_state")
    max_stage = max(1, int(match_set.max_stage))
    if isinstance(raw, list) and len(raw) == len(match_set.matches):
        return [max(0, min(max_stage, int(value))) for value in raw]
    return [max(0, min(max_stage, int(value))) for value in state]


def _fixed_q_rows(
    state: Sequence[int],
    actual_q: Sequence[float],
    matches: Sequence[tuple[str, str]],
    tolerance: float = 1e-7,
) -> list[dict[str, Any]]:
    return [
        {"hot": hot, "cold": cold, "q": float(actual_q[index])}
        for index, (value, (hot, cold)) in enumerate(zip(state, matches))
        if int(value) > 0 and float(actual_q[index]) > tolerance
    ]


def _shared_process_stream(
    left: int,
    right: int,
    matches: Sequence[tuple[str, str]],
) -> bool:
    left_hot, left_cold = matches[left]
    right_hot, right_cold = matches[right]
    return bool(
        (left_hot != "HU" and left_hot == right_hot)
        or (left_cold != "CU" and left_cold == right_cold)
    )


def _strict_fixed_q_tac(
    case: str,
    state: Sequence[int],
    q_rows: Sequence[dict[str, Any]],
) -> tuple[float | None, dict[str, Any]]:
    result = verify_fixed_solution(
        case,
        state=[int(value) for value in state],
        q=q_rows, allocate_branches=True, emat_tol=1e-7,
    )
    tac = result.get("tac")
    if not result.get("feasible") or tac is None or not math.isfinite(float(tac)):
        return None, result
    return float(tac), result


def physical_stage_signature(
    state: Sequence[int],
    matches: Sequence[tuple[str, str]],
) -> tuple[tuple[int, int, int], ...]:
    """Return the stream-local stage order used by the HEN physics kernel."""
    stream_edges: defaultdict[tuple[str, str], list[int]] = defaultdict(list)
    active_process: list[int] = []
    for index, (value, (hot, cold)) in enumerate(zip(state, matches)):
        if int(value) <= 0 or hot == "HU" or cold == "CU":
            continue
        active_process.append(index)
        stream_edges[("hot", hot)].append(index)
        stream_edges[("cold", cold)].append(index)

    local_ranks: dict[tuple[tuple[str, str], int], int] = {}
    for stream, indices in stream_edges.items():
        stages = sorted({int(state[index]) for index in indices})
        rank = {stage: position for position, stage in enumerate(stages, 1)}
        for index in indices:
            local_ranks[(stream, index)] = int(rank[int(state[index])])

    return tuple(
        (
            index,
            local_ranks[(("hot", matches[index][0]), index)],
            local_ranks[(("cold", matches[index][1]), index)],
        )
        for index in active_process
    )


def _stage_conflict(
    state: Sequence[int],
    index: int,
    matches: Sequence[tuple[str, str]],
) -> int:
    hot, cold = matches[index]
    stage = int(state[index])
    return sum(
        int(hot != "HU" and hot == other_hot)
        + int(cold != "CU" and cold == other_cold)
        for other, value in enumerate(state)
        if other != index and int(value) > 0 and int(value) == stage
        for other_hot, other_cold in (matches[other],)
    )


def _rank_map(indices: Sequence[int], key: Any) -> dict[int, int]:
    return {
        index: rank
        for rank, index in enumerate(sorted(indices, key=key), 1)
    }


def build_fixed_q_stage_polish_candidates(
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
    pair_edge_limit: int | None = None,
) -> list[dict[str, Any]]:
    """Enumerate stage moves and screen them against the source heat duties."""
    history = exploration_history if isinstance(exploration_history, dict) else {}
    restarts = restart_counter if isinstance(restart_counter, dict) else {}
    source = _source_state(state, match_set, destroy_context)
    solved = _valid_hen_solve_context(
        history.get("_solver_context"),
        source,
        len(match_set.matches),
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
    active = [
        index
        for index, value in enumerate(source)
        if int(value) > 0
        and (solved is None or actual_q[index] > 1e-7)
    ]
    if not active:
        return []

    q_rows = (
        _fixed_q_rows(source, actual_q, match_set.matches)
        if solved is not None
        else []
    )
    source_tac: float | None = None
    source_result: dict[str, Any] = {}
    if q_rows:
        source_result = solved or {}
        source_tac = source_result.get("tac")

    score_fn = (
        strategy.score_fn
        if strategy is not None and callable(strategy.score_fn)
        else canonical_hen_score_fn()
    )
    edge_scores = _compute_destroy_scores(
        score_fn,
        data,
        source,
        match_set,
        history,
        restarts,
    )
    score_rank = _rank_map(
        active,
        key=lambda index: (-float(edge_scores[index]), index),
    )
    low_lmtd_rank = _rank_map(
        active,
        key=lambda index: (
            float(actual_lmtd[index])
            if actual_lmtd[index] > 1e-9
            else math.inf,
            index,
        ),
    )
    area_per_q_rank = _rank_map(
        active,
        key=lambda index: (
            -float(actual_area[index]) / max(float(actual_q[index]), 1e-9),
            index,
        ),
    )
    profiles = _thermal_edge_profiles(data, match_set)
    max_stage = max(1, int(match_set.max_stage))
    source_signature = physical_stage_signature(source, match_set.matches)

    def screen(candidate: Sequence[int]) -> tuple[float | None, dict[str, Any]]:
        if source_tac is None:
            return None, {}
        return _strict_fixed_q_tac(case, match_set.expand_state(candidate), q_rows)

    def min_lmtd(result: dict[str, Any]) -> float:
        return min(
            (
                float(row["lmtd"])
                for row in result.get("exchangers", [])
                if float(row.get("q", 0.0)) > 1e-7
            ),
            default=0.0,
        )

    def estimated_stage_value(
        candidate: Sequence[int],
        changed: Sequence[int],
    ) -> float:
        value = 0.0
        for index in changed:
            current = int(source[index])
            stage = int(candidate[index])
            profile = profiles[index]
            margin = profile.get("stage_margin") or {}
            capacity = profile.get("stage_q_upper") or {}
            margin_values = [float(item) for item in margin.values()]
            capacity_values = [float(item) for item in capacity.values()]
            margin_scale = max(
                max(margin_values, default=0.0)
                - min(margin_values, default=0.0),
                1.0,
            )
            capacity_scale = max(max(capacity_values, default=0.0), 1.0)
            value += 1.0 / max(1, score_rank[index])
            value += 0.35 * float(margin.get(stage, 0.0)) / margin_scale
            value += 0.35 * float(capacity.get(stage, 0.0)) / capacity_scale
            value -= 0.08 * _stage_conflict(
                candidate,
                index,
                match_set.matches,
            )
            value -= 0.015 * abs(stage - current)
        return float(value)

    def make_row(
        candidate: list[int],
        changed: Sequence[int],
        *,
        family: str,
        label: str,
        fixed_q_tac: float | None,
        result: dict[str, Any],
        pair_linked: bool = False,
    ) -> dict[str, Any]:
        improvement = (
            float(source_tac - fixed_q_tac)
            if source_tac is not None and fixed_q_tac is not None
            else None
        )
        estimated = estimated_stage_value(candidate, changed)
        transition_score = (
            float(improvement)
            if improvement is not None
            else -1000.0 + estimated
        )
        return {
            "state": candidate,
            "state_key": list(state_key(candidate)),
            "physical_stage_signature": [
                list(item)
                for item in physical_stage_signature(
                    candidate,
                    match_set.matches,
                )
            ],
            "label": label,
            "family": "topology_stage",
            "move_type": family,
            "stage_subfamily": family,
            "coverage_ok": True,
            "topology_distance": 0,
            "duty_risk": 0,
            "duty_risk_rate": 0.0,
            "transition_score": float(transition_score),
            "fixed_q_tac": (
                float(fixed_q_tac) if fixed_q_tac is not None else None
            ),
            "fixed_q_improvement": (
                float(improvement) if improvement is not None else None
            ),
            "fixed_q_feasible": bool(fixed_q_tac is not None),
            "strict_record": result if fixed_q_tac is not None else None,
            "fixed_q_screen_status": (
                "feasible"
                if fixed_q_tac is not None
                else "source_invalid"
                if source_tac is None
                else "candidate_infeasible"
            ),
            "fixed_q_min_lmtd": min_lmtd(result),
            "stage_estimated_value": float(estimated),
            "physical_transition": {
                "phase": (
                    "fixed_q_stage_block"
                    if len(changed) > 1
                    else "fixed_q_stage_polish"
                ),
                "removed_edges": [],
                "added_edges": [],
                "stage_changed_edges": [int(index) for index in changed],
                "before_stages": [int(source[index]) for index in changed],
                "after_stages": [int(candidate[index]) for index in changed],
                "shared_process_stream": bool(pair_linked),
                "active_delta": 0,
            },
        }

    single_rows: list[dict[str, Any]] = []
    infeasible_singles = 0
    for index in active:
        current_stage = int(source[index])
        for stage in range(1, max_stage + 1):
            if stage == current_stage:
                continue
            candidate = source.copy()
            candidate[index] = int(stage)
            fixed_q_tac, result = screen(candidate)
            if fixed_q_tac is None:
                infeasible_singles += 1
            single_rows.append(
                make_row(
                    candidate,
                    [index],
                    family="stage_polish",
                    label=f"fixed_q_stage:e{index}:s{stage}",
                    fixed_q_tac=fixed_q_tac,
                    result=result,
                )
            )

    single_rows.sort(
        key=lambda row: (
            not bool(row["fixed_q_feasible"]),
            (
                float(row["fixed_q_tac"])
                if row["fixed_q_tac"] is not None
                else math.inf
            ),
            -float(row["stage_estimated_value"]),
            -float(row["fixed_q_min_lmtd"]),
            tuple(row["state_key"]),
        )
    )
    single_rank = {
        state_key(row["state"]): rank
        for rank, row in enumerate(single_rows, 1)
    }
    for row in single_rows:
        row["fixed_q_rank"] = int(single_rank[state_key(row["state"])])
        row["fixed_q_infeasible_single_count"] = int(infeasible_singles)

    feasible_best_by_edge: dict[int, float] = {}
    for row in single_rows:
        index = int(row["physical_transition"]["stage_changed_edges"][0])
        improvement = row.get("fixed_q_improvement")
        if improvement is not None:
            feasible_best_by_edge[index] = max(
                feasible_best_by_edge.get(index, -math.inf),
                float(improvement),
            )
    fixed_rank = _rank_map(
        list(feasible_best_by_edge),
        key=lambda index: (
            -float(feasible_best_by_edge[index]),
            score_rank.get(index, len(active) + 1),
            index,
        ),
    )

    shared_pairs = [
        (left, right)
        for left_position, left in enumerate(active)
        for right in active[left_position + 1 :]
        if _shared_process_stream(left, right, match_set.matches)
    ]
    shared_pairs.sort(
        key=lambda pair: (
            min(score_rank[pair[0]], score_rank[pair[1]]),
            score_rank[pair[0]] + score_rank[pair[1]],
            min(
                fixed_rank.get(pair[0], len(active) + 1),
                fixed_rank.get(pair[1], len(active) + 1),
            ),
            -(
                _stage_conflict(source, pair[0], match_set.matches)
                + _stage_conflict(source, pair[1], match_set.matches)
            ),
            pair,
        )
    )
    if pair_edge_limit is None:
        try:
            pair_edge_limit = int(
                os.environ.get("LELMIN_HEN_FIXED_Q_PAIR_EDGES", "24")
            )
        except ValueError:
            pair_edge_limit = 24
    pair_edge_limit = max(4, min(64, int(pair_edge_limit)))
    selected_pairs = shared_pairs[:pair_edge_limit]

    pair_rows: list[dict[str, Any]] = []
    for pair_rank, (left, right) in enumerate(selected_pairs, 1):
        for left_stage in range(1, max_stage + 1):
            for right_stage in range(1, max_stage + 1):
                if (
                    left_stage == int(source[left])
                    and right_stage == int(source[right])
                ):
                    continue
                candidate = source.copy()
                candidate[left] = int(left_stage)
                candidate[right] = int(right_stage)
                fixed_q_tac, result = screen(candidate)
                row = make_row(
                    candidate,
                    sorted((left, right)),
                    family="stage_block",
                    label=(
                        f"fixed_q_stage_pair:e{left}s{left_stage}:"
                        f"e{right}s{right_stage}"
                    ),
                    fixed_q_tac=fixed_q_tac,
                    result=result,
                    pair_linked=True,
                )
                row["stage_pair_edge_rank"] = int(pair_rank)
                pair_rows.append(row)

    pair_rows.sort(
        key=lambda row: (
            int(row.get("stage_pair_edge_rank", len(selected_pairs) + 1)),
            not bool(row["fixed_q_feasible"]),
            (
                float(row["fixed_q_tac"])
                if row["fixed_q_tac"] is not None
                else math.inf
            ),
            -float(row["stage_estimated_value"]),
            tuple(row["state_key"]),
        )
    )
    for rank, row in enumerate(pair_rows, 1):
        row["fixed_q_pair_rank"] = int(rank)

    rows_by_edge: defaultdict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in single_rows:
        index = int(row["physical_transition"]["stage_changed_edges"][0])
        rows_by_edge[index].append(row)
    for rows in rows_by_edge.values():
        rows.sort(
            key=lambda row: (
                not bool(row["fixed_q_feasible"]),
                (
                    float(row["fixed_q_tac"])
                    if row["fixed_q_tac"] is not None
                    else math.inf
                ),
                -float(row["stage_estimated_value"]),
                tuple(row["state_key"]),
            )
        )

    thermal_order = sorted(
        active,
        key=lambda index: (
            low_lmtd_rank[index] + area_per_q_rank[index],
            low_lmtd_rank[index],
            score_rank[index],
            index,
        ),
    )

    thermal_rank = {
        index: rank
        for rank, index in enumerate(thermal_order, 1)
    }
    missing_rank = len(active) + 1
    edge_order = sorted(
        active,
        key=lambda index: (
            min(
                score_rank[index] / 9.0,
                fixed_rank.get(index, missing_rank) / 3.0,
            ),
            score_rank[index] / 20.0
            + fixed_rank.get(index, missing_rank) / 8.0
            + thermal_rank[index] / 24.0,
            index,
        ),
    )

    pair_representatives: list[dict[str, Any]] = []
    pair_groups: defaultdict[tuple[int, int], list[dict[str, Any]]] = defaultdict(list)
    for row in pair_rows:
        changed = tuple(row["physical_transition"]["stage_changed_edges"])
        if len(changed) == 2:
            pair_groups[(int(changed[0]), int(changed[1]))].append(row)
    for pair in selected_pairs:
        key = tuple(sorted(pair))
        rows = pair_groups.get(key, [])
        if not rows:
            continue
        best_by_signature: dict[tuple[tuple[int, int, int], ...], dict[str, Any]] = {}
        for row in rows:
            signature = tuple(
                tuple(int(value) for value in item)
                for item in row["physical_stage_signature"]
            )
            previous = best_by_signature.get(signature)
            if previous is None:
                best_by_signature[signature] = row
                continue
            candidate_key = (
                not bool(row["fixed_q_feasible"]),
                (
                    float(row["fixed_q_tac"])
                    if row["fixed_q_tac"] is not None
                    else math.inf
                ),
                -float(row["stage_estimated_value"]),
                tuple(row["state_key"]),
            )
            previous_key = (
                not bool(previous["fixed_q_feasible"]),
                (
                    float(previous["fixed_q_tac"])
                    if previous["fixed_q_tac"] is not None
                    else math.inf
                ),
                -float(previous["stage_estimated_value"]),
                tuple(previous["state_key"]),
            )
            if candidate_key < previous_key:
                best_by_signature[signature] = row
        representatives = sorted(
            best_by_signature.values(),
            key=lambda row: (
                not bool(row["fixed_q_feasible"]),
                (
                    float(row["fixed_q_tac"])
                    if row["fixed_q_tac"] is not None
                    else math.inf
                ),
                -float(row["stage_estimated_value"]),
                tuple(row["state_key"]),
            ),
        )
        if representatives:
            pair_representatives.append(representatives[0])

    selected: list[dict[str, Any]] = []
    selected_keys: set[tuple[int, ...]] = set()

    def append_row(row: dict[str, Any]) -> None:
        key = state_key(row["state"])
        if key in selected_keys or key == state_key(source):
            return
        selected_keys.add(key)
        selected.append(row)

    # Reserve eleven first-page positions for distinct stage edges and one for
    # the paired stage-block lane. Joint moves remain enumerated in the tail.
    for index in edge_order[:11]:
        rows = rows_by_edge.get(index, [])
        if not rows:
            continue
        source_equivalent = [
            row
            for row in rows
            if tuple(
                tuple(int(value) for value in item)
                for item in row["physical_stage_signature"]
            )
            == source_signature
        ]
        nontrivial = [row for row in rows if row not in source_equivalent]
        append_row((nontrivial or rows)[0])
    for row in pair_representatives[:1]:
        append_row(row)

    remainder = sorted(
        single_rows + pair_rows,
        key=lambda row: (
            not bool(row["fixed_q_feasible"]),
            (
                float(row["fixed_q_tac"])
                if row["fixed_q_tac"] is not None
                else math.inf
            ),
            -float(row["stage_estimated_value"]),
            len(row["physical_transition"]["stage_changed_edges"]),
            tuple(row["state_key"]),
        ),
    )
    for row in remainder:
        append_row(row)
        if len(selected) >= max(1, int(limit)):
            break

    source_min_lmtd = min(
        (
            float(edge["lmtd"])
            for edge in source_result.get("exchangers", [])
            if float(edge.get("q", 0.0)) > 1e-7
        ),
        default=0.0,
    )
    for rank, row in enumerate(selected, 1):
        row["fixed_q_selected_rank"] = int(rank)
        row["fixed_q_source_tac"] = (
            float(source_tac) if source_tac is not None else None
        )
        row["fixed_q_source_min_lmtd"] = float(source_min_lmtd)
        changed = row["physical_transition"]["stage_changed_edges"]
        row["stage_edge_score_ranks"] = [
            int(score_rank.get(int(index), len(active) + 1))
            for index in changed
        ]
        row["stage_edge_fixed_q_ranks"] = [
            int(fixed_rank.get(int(index), len(active) + 1))
            for index in changed
        ]
    return selected


__all__ = (
    "build_fixed_q_stage_polish_candidates",
    "physical_stage_signature",
)
