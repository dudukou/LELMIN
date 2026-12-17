"""Internal HEN initial component."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any, Sequence

from ...profiles import HENMatchSet

from .types import (
    HENStrategyProgram,
)

from .physics import (
    HENStructureCounts,
    HENStructureTargets,
    _edge_kind,
    _kind_count,
    _kind_target,
    _legacy_gap,
    _structure_counts,
    _structure_safe_without,
    _structure_targets,
)

from .strategy import (
    _physical_ranked_indices,
    _strategy_active_target,
    _strategy_rank_score,
    _strategy_stage,
    _structure_stage,
)

from .evaluation import (
    _evaluate_full_state,
    _record_counter,
)


def _default_destroy_sizes(case: str, match_set: HENMatchSet) -> tuple[int, ...]:
    """Use wider destroy neighborhoods for paper-scale HEN cases."""
    base = (1, 2, 3, 5)
    try:
        case_id = int(str(case).replace("example", ""))
    except Exception:
        case_id = 0
    if case_id >= 6 or len(match_set.matches) >= 60:
        return (1, 2, 3, 5, 8, 13, 21, 34)
    return base


def _legacy_enforce_active_count(
    data: tuple[Any, ...],
    state: Sequence[int],
    match_set: HENMatchSet,
) -> list[int]:
    nmin = max(1, int(data[-2]))
    max_stage = max(1, int(match_set.max_stage))
    nxt = [max(0, min(max_stage, int(v))) for v in state]
    active = [i for i, value in enumerate(nxt) if value > 0]
    if len(active) <= nmin:
        return nxt

    # Historical EOH protected one utility of each type and one active link per
    # covered stream, then trimmed low-stage surplus links first.
    protected: set[int] = set()
    hu_links = [i for i in active if match_set.matches[i][0] == "HU"]
    cu_links = [i for i in active if match_set.matches[i][1] == "CU"]
    if hu_links:
        protected.add(hu_links[0])
    if cu_links:
        protected.add(cu_links[0])

    seen_hot: set[str] = set()
    seen_cold: set[str] = set()
    for i in active:
        h, c = match_set.matches[i]
        if h != "HU" and h not in seen_hot:
            protected.add(i)
            seen_hot.add(h)
        if c != "CU" and c not in seen_cold:
            protected.add(i)
            seen_cold.add(c)

    droppable = [i for i in active if i not in protected]
    ranked = sorted(droppable, key=lambda i: (nxt[i], random.random()))
    for i in ranked[: max(0, len(active) - nmin)]:
        nxt[i] = 0
    return nxt


def _legacy_eoh_seed_initial_state(data: tuple[Any, ...], match_set: HENMatchSet) -> list[int]:
    max_stage = max(1, int(match_set.max_stage))
    order = sorted(
        range(len(match_set.matches)),
        key=lambda i: _legacy_gap(data, match_set.matches[i]),
        reverse=True,
    )
    state = [0 for _ in match_set.matches]
    hot_needed = set(data[0].keys())
    cold_needed = set(data[4].keys())
    span = max(1, max_stage - 1)

    for rank, idx in enumerate(order):
        h, c = match_set.matches[idx]
        if state[idx] > 0:
            continue
        if h in hot_needed or c in cold_needed:
            stage = 1 + int((float(rank) / float(max(1, len(order) - 1))) * span)
            state[idx] = max(1, min(max_stage, stage))
            hot_needed.discard(h)
            cold_needed.discard(c)
        if not hot_needed and not cold_needed:
            break

    return _legacy_enforce_active_count(data, state, match_set)


def _utility_only_initial_state(match_set: HENMatchSet) -> list[int]:
    """Deterministic utility-only start, useful as a poor feasible baseline."""
    state = [0 for _ in match_set.matches]
    for i, (h, c) in enumerate(match_set.matches):
        if h == "HU" or c == "CU":
            state[i] = 1
    if any(value > 0 for value in state):
        return state
    if state:
        state[0] = 1
    return state


def _fixed_feasible_initial_record(case: str) -> dict[str, Any]:
    from ...tools.paths import initial_states_path

    path = initial_states_path(case)
    payload = json.loads(path.read_text(encoding="utf-8"))
    record = payload.get(str(case))
    if not record:
        raise ValueError(f"no fixed feasible initial state for {case}")
    return {**record, "objective": record["tac"]}


def _fixed_feasible_initial_state(case: str, match_set: HENMatchSet) -> list[int]:
    record = _fixed_feasible_initial_record(case)
    state = [int(value) for value in record.get("state", [])]
    if len(state) != len(match_set.matches):
        raise ValueError(
            f"fixed feasible initial state for {case} has length {len(state)}, "
            f"expected {len(match_set.matches)}"
        )
    return state


def _fixed_feasible_initial_tac(case: str) -> float | None:
    try:
        record = _fixed_feasible_initial_record(case)
        value = record.get("objective")
        numeric = float(value)
        return numeric if math.isfinite(numeric) else None
    except Exception:
        return None


def _external_initial_record(path: str | Path, case: str) -> Any:
    """Select the case-level record from an external initial-state file."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    candidate: Any = payload
    if isinstance(payload, dict):
        if isinstance(payload.get("states"), dict):
            candidate = payload["states"].get(case)
        elif isinstance(payload.get("cases"), list):
            candidate = next(
                (row for row in payload["cases"] if str(row.get("case")) == str(case)),
                None,
            )
        elif case in payload:
            candidate = payload[case]
    if isinstance(candidate, dict) and "dataset" in candidate:
        from ...problems.hen.instances import case_dataset
        if candidate["dataset"] != case_dataset(case):
            raise ValueError(f"Initial data version mismatch for {case}")
    return candidate


def _external_initial_state(
    path: str | Path,
    case: str,
    match_set: HENMatchSet,
) -> list[int]:
    """Load a state from a checkpoint, result file, case map, or bare list."""
    record = _external_initial_record(path, case)
    candidate: Any = record
    if isinstance(record, dict):
        candidate = record.get(
            "best_state",
            record.get("state", record.get("state_vector")),
        )
    if not isinstance(candidate, list):
        raise ValueError(f"no state for {case} in external initial-state file: {path}")
    state = [int(value) for value in candidate]
    if len(state) != len(match_set.matches):
        raise ValueError(
            f"external initial state for {case} has length {len(state)}, "
            f"expected {len(match_set.matches)}"
        )
    max_stage = int(match_set.max_stage)
    if any(value < 0 or value > max_stage for value in state):
        raise ValueError(f"external initial state for {case} contains an invalid stage")
    return state


def _external_initial_physical_snapshot(
    path: str | Path,
    case: str,
    state: Sequence[int],
) -> dict[str, Any] | None:
    """Return a matching complete physical snapshot, if one was supplied.

    Accepts result.json payloads that store the strict verification under a
    nested ``strict_verification`` block (with ``q``/``q_rows``/``exchangers``)
    and the state under ``best_state``; the snapshot is only returned when the
    recorded state matches the requested one and a physical (q or exchanger)
    record is present.
    """
    record = _external_initial_record(path, case)
    if not isinstance(record, dict):
        return None
    recorded_state = record.get(
        "best_state",
        record.get("state", record.get("state_vector")),
    )
    if not isinstance(recorded_state, list):
        return None
    try:
        if [int(value) for value in recorded_state] != [int(value) for value in state]:
            return None
    except (TypeError, ValueError):
        return None
    strict = record.get("best_strict_verification") or record.get("strict_verification")
    snapshot_q = record.get("q")
    if snapshot_q is None and isinstance(strict, dict):
        snapshot_q = strict.get("q")
        if snapshot_q is None:
            snapshot_q = strict.get("q_rows")
    exchangers = record.get("exchangers")
    if exchangers is None and isinstance(strict, dict):
        exchangers = strict.get("exchangers")
    if not isinstance(snapshot_q, (list, dict)) and not isinstance(
        exchangers, list
    ):
        return None
    merged = dict(record)
    if snapshot_q is not None:
        merged["q"] = snapshot_q
    if exchangers is not None:
        merged["exchangers"] = exchangers
    if isinstance(strict, dict):
        for key in ("stream_temp", "stream_temperatures"):
            if key not in merged and strict.get(key) is not None:
                merged[key] = strict[key]
    return merged


def _fixed_bad_initial_state(data: tuple[Any, ...], match_set: HENMatchSet) -> list[int]:
    """Deterministic sparse bad start used for stress-testing HEN LNS.

    This intentionally avoids solving or repairing the initial topology. It
    activates a small, low-load utility-biased subset so repair rounds must
    recover feasibility before improving the incumbent.
    """
    nmin = max(1, int(data[-2]))
    target = max(1, min(len(match_set.matches), int(math.ceil(0.30 * nmin))))
    utility = []
    process = []
    for i, (h, c) in enumerate(match_set.matches):
        row = (float(match_set.qs[i]) if i < len(match_set.qs) else 1.0, str(h), str(c), i)
        if h == "HU" or c == "CU":
            utility.append(row)
        else:
            process.append(row)
    ranked = sorted(utility) + sorted(process)
    state = [0 for _ in match_set.matches]
    for _, _, _, i in ranked[:target]:
        state[i] = 1
    if not any(value > 0 for value in state) and state:
        state[0] = 1
    return state


def _build_structured_initial_state(
    data: tuple[Any, ...],
    state: list[int],
    match_set: HENMatchSet,
    strategy: HENStrategyProgram | None = None,
    enforce_kind_quotas: bool | None = None,
) -> list[int]:
    nxt = state.copy()
    targets = _structure_targets(data, match_set)
    if enforce_kind_quotas is None:
        enforce_kind_quotas = len(match_set.matches) >= 65
    if enforce_kind_quotas:
        selection_targets = targets
    else:
        selection_targets = HENStructureTargets(
            target_active=targets.target_active,
            lower_active=targets.lower_active,
            upper_active=targets.upper_active,
            process_target=max(targets.process_target, int(round(0.78 * targets.target_active))),
            hu_target=0,
            cu_target=0,
            hot_max_degree=targets.hot_max_degree,
            cold_max_degree=targets.cold_max_degree,
        )
    add_index = sum(1 for v in nxt if int(v) > 0)

    def add_edge(i: int | None) -> bool:
        nonlocal add_index
        if i is None or nxt[i] > 0:
            return False
        nxt[i] = _structure_stage(strategy, i, data, nxt, match_set, add_index)
        add_index += 1
        return True

    # First make stream coverage explicit. Feasible HEN topologies generally
    # do not leave a hot or cold stream uncovered, even when active count is low.
    # Use one set-cover style add at a time so process links can cover a missing
    # hot and a missing cold together instead of overfilling coverage in two
    # separate passes.
    for _ in range(len(match_set.matches) + 1):
        counts = _structure_counts(data, nxt, match_set.matches)
        missing_hot = {h for h, cnt in counts.hot_counts.items() if cnt <= 0}
        missing_cold = {c for c, cnt in counts.cold_counts.items() if cnt <= 0}
        if not missing_hot and not missing_cold:
            break
        candidates = []
        for i, value in enumerate(nxt):
            if int(value) > 0:
                continue
            h, c = match_set.matches[i]
            covers_hot = h != "HU" and h in missing_hot
            covers_cold = c != "CU" and c in missing_cold
            if not covers_hot and not covers_cold:
                continue
            if h != "HU" and counts.hot_counts.get(h, 0) >= selection_targets.hot_max_degree and not covers_hot:
                continue
            if c != "CU" and counts.cold_counts.get(c, 0) >= selection_targets.cold_max_degree and not covers_cold:
                continue
            candidates.append((i, covers_hot, covers_cold))
        if not candidates:
            break

        def coverage_priority(item: tuple[int, bool, bool]) -> float:
            i, covers_hot, covers_cold = item
            h, c = match_set.matches[i]
            priority = _candidate_structure_score(data, nxt, match_set, i, counts, selection_targets, strategy)
            if covers_hot and covers_cold:
                priority += 3.0
            elif covers_hot or covers_cold:
                priority += 1.0
            if _edge_kind((h, c)) == "process":
                priority += 0.8
            return priority

        if not add_edge(max(candidates, key=coverage_priority)[0]):
            break

    # Then meet the structural quotas. Edge score chooses among candidates,
    # but the quotas decide what kind of candidate is needed next.
    for _ in range(len(match_set.matches) + 1):
        counts = _structure_counts(data, nxt, match_set.matches)
        deficits = [
            ("process", targets.process_target - counts.process),
            ("hu", targets.hu_target - counts.hu),
            ("cu", targets.cu_target - counts.cu),
        ]
        positive_deficits = [item for item in deficits if item[1] > 0] if enforce_kind_quotas else []
        if counts.active >= targets.target_active and (not enforce_kind_quotas or not positive_deficits):
            break
        if counts.active >= targets.upper_active:
            break
        preferred_kind = (
            max(positive_deficits, key=lambda item: item[1] / max(1, _kind_target(selection_targets, item[0])))[0]
            if positive_deficits
            else None
        )
        i = _select_structure_add(data, nxt, match_set, counts, selection_targets, strategy, preferred_kind=preferred_kind)
        if i is None and preferred_kind is not None:
            i = _select_structure_add(data, nxt, match_set, counts, selection_targets, strategy)
        if i is None:
            i = _select_structure_add(
                data,
                nxt,
                match_set,
                counts,
                selection_targets,
                strategy,
                allow_degree_overflow=True,
            )
        if not add_edge(i):
            break

    # Remove surplus links only when stream coverage and lower structural count
    # remain intact. Utility surplus and low-retain edges are easiest to
    # remove; high-degree hubs get trimmed before balanced streams.
    for _ in range(len(match_set.matches) + 1):
        counts = _structure_counts(data, nxt, match_set.matches)
        over_active = counts.active > targets.upper_active
        over_kind = enforce_kind_quotas and (
            counts.process > targets.process_target + 1
            or counts.hu > targets.hu_target + 1
            or counts.cu > targets.cu_target + 1
        )
        over_degree = (
            any(v > targets.hot_max_degree for v in counts.hot_counts.values())
            or any(v > targets.cold_max_degree for v in counts.cold_counts.values())
        )
        if not (over_active or over_kind or over_degree):
            break
        removable = [
            i
            for i, v in enumerate(nxt)
            if int(v) > 0
            and _structure_safe_without(data, nxt, match_set.matches, i, targets.lower_active)
        ]
        if not removable:
            break

        def removal_priority(i: int) -> float:
            h, c = match_set.matches[i]
            kind = _edge_kind((h, c))
            priority = -_strategy_rank_score(strategy, data, nxt, match_set, i, jitter=False)
            if _kind_count(counts, kind) > _kind_target(targets, kind):
                priority += 2.0
            if h != "HU" and counts.hot_counts.get(h, 0) > targets.hot_max_degree:
                priority += 1.5
            if c != "CU" and counts.cold_counts.get(c, 0) > targets.cold_max_degree:
                priority += 1.5
            if kind != "process":
                priority += 0.3
            qmax = max(match_set.qs) if match_set.qs else 1.0
            priority -= 0.15 * (float(match_set.qs[i]) / max(qmax, 1e-12))
            return priority

        remove_i = max(removable, key=removal_priority)
        nxt[remove_i] = 0

    if enforce_kind_quotas:
        for _ in range(len(match_set.matches) + 1):
            counts = _structure_counts(data, nxt, match_set.matches)
            deficits = [
                ("process", targets.process_target - counts.process),
                ("hu", targets.hu_target - counts.hu),
                ("cu", targets.cu_target - counts.cu),
            ]
            positive_deficits = [item for item in deficits if item[1] > 0]
            if not positive_deficits:
                break
            if counts.active >= targets.upper_active:
                break
            preferred_kind = max(
                positive_deficits,
                key=lambda item: item[1] / max(1, _kind_target(targets, item[0])),
            )[0]
            i = _select_structure_add(data, nxt, match_set, counts, targets, strategy, preferred_kind=preferred_kind)
            if i is None:
                i = _select_structure_add(
                    data,
                    nxt,
                    match_set,
                    counts,
                    targets,
                    strategy,
                    preferred_kind=preferred_kind,
                    allow_degree_overflow=True,
                )
            if i is None:
                break
            if not add_edge(i):
                break

    active = [i for i, v in enumerate(nxt) if int(v) > 0]
    max_stage = max(1, match_set.max_stage)
    if max_stage > 1 and active:
        active_stages = {int(nxt[i]) for i in active}
        if len(active_stages) == 1 and len(active) >= 2:
            ranked_active = sorted(
                active,
                key=lambda i: _strategy_rank_score(strategy, data, nxt, match_set, i, jitter=False),
                reverse=True,
            )
            nxt[ranked_active[0]] = 1
            nxt[ranked_active[-1]] = max_stage
    return nxt


def _seed_initial_state(
    case: str,
    data: tuple[Any, ...],
    match_set: HENMatchSet,
    max_eval_trials: int = 200,
    state_time_limit_s: float | None = None,
    eval_counters: dict[str, int] | None = None,
    strategy: HENStrategyProgram | None = None,
    initial_state_method: str = "constructive",
) -> list[int]:
    from .shared_cache import enabled, initial_cached
    arguments = (case, data, match_set, max_eval_trials, state_time_limit_s,
                 eval_counters, strategy, initial_state_method)
    if not enabled() or strategy is not None or max_eval_trials <= 0:
        return _seed_initial_state_uncached(*arguments)
    return initial_cached(case, match_set, initial_state_method, max_eval_trials,
        state_time_limit_s, None, lambda: _seed_initial_state_uncached(*arguments),
        eval_counters if eval_counters is not None else {})


def _seed_initial_state_uncached(
    case: str,
    data: tuple[Any, ...],
    match_set: HENMatchSet,
    max_eval_trials: int = 200,
    state_time_limit_s: float | None = None,
    eval_counters: dict[str, int] | None = None,
    strategy: HENStrategyProgram | None = None,
    initial_state_method: str = "constructive",
) -> list[int]:
    method = initial_state_method.replace("-", "_").lower()
    if method in {
        "legacy_if_feasible",
        "legacy_feasible",
        "legacy_then_constructive",
    }:
        legacy_state = _legacy_eoh_seed_initial_state(data, match_set)
        result = _evaluate_full_state(
            case,
            match_set.expand_state(legacy_state),
            state_time_limit_s=state_time_limit_s,
            counters=eval_counters,
        )
        if result.get("feasible"):
            return legacy_state
        max_eval_trials = max(0, int(max_eval_trials) - 1)
        method = "constructive"

    structure_targets = _structure_targets(data, match_set)
    if strategy is not None and callable(strategy.target_active_count):
        expected_active = int(round(_strategy_active_target(strategy, data, match_set)))
        base_target = min(len(match_set.matches), max(structure_targets.lower_active, expected_active))
    else:
        base_target = structure_targets.target_active

    def constructive() -> list[int]:
        if method in {"fixed_feasible", "feasible_fixed"}:
            return _fixed_feasible_initial_state(case, match_set)
        if method in {"fixed_bad", "bad_fixed", "sparse_bad"}:
            return _fixed_bad_initial_state(data, match_set)
        if method in {"utility_only", "utility_bad", "bad_utility"}:
            return _utility_only_initial_state(match_set)
        if method in {"legacy", "legacy_eoh"}:
            return _legacy_eoh_seed_initial_state(data, match_set)
        if method in {"legacy_repaired", "legacy_eoh_repaired"}:
            return _build_structured_initial_state(
                data,
                _legacy_eoh_seed_initial_state(data, match_set),
                match_set,
                strategy=strategy,
            )
        state = [0 for _ in match_set.matches]
        return _build_structured_initial_state(data, state, match_set, strategy=strategy)

    best_effort = constructive()
    if max_eval_trials <= 0:
        return best_effort

    result = _evaluate_full_state(
        case,
        match_set.expand_state(best_effort),
        state_time_limit_s=state_time_limit_s,
        counters=eval_counters,
    )
    if result.get("feasible"):
        return best_effort

    # The TAC evaluator is topology-sensitive; sample a small pool so the
    # published evaluator starts from a valid lower-level solution when possible.
    for _ in range(int(max_eval_trials)):
        state = constructive()
        active = [i for i, v in enumerate(state) if v > 0]
        ranked = _physical_ranked_indices(data, match_set, state=state, jitter=True, strategy=strategy)
        inactive = [i for i in ranked if state[i] <= 0]
        upper = min(len(match_set.matches), max(structure_targets.upper_active, len(active)))
        lower = min(upper, max(structure_targets.lower_active, min(base_target, len(active) + 1)))
        target = random.randint(lower, upper)
        while len(active) < target and inactive:
            if random.random() < 0.82:
                i = inactive.pop(0)
            else:
                i = inactive.pop(random.randrange(len(inactive)))
            state[i] = _strategy_stage(strategy, i, data, state, match_set, randomized=True)
            active.append(i)
        state = _build_structured_initial_state(data, state, match_set, strategy=strategy)
        result = _evaluate_full_state(
            case,
            match_set.expand_state(state),
            state_time_limit_s=state_time_limit_s,
            counters=eval_counters,
        )
        if result.get("feasible"):
            return state
        best_effort = state
    if method == "constructive":
        # Stream coverage alone does not imply a feasible heat balance. If the
        # structural pool fails, construct utilities from the instance itself;
        # this uses no archived topology, witness, BKS or candidate scorer.
        utility_state = _utility_only_initial_state(match_set)
        _record_counter(eval_counters, "initialization_utility_fallback_attempts")
        result = _evaluate_full_state(
            case,
            match_set.expand_state(utility_state),
            state_time_limit_s=state_time_limit_s,
            counters=eval_counters,
        )
        if result.get("feasible"):
            _record_counter(eval_counters, "initialization_utility_fallback_successes")
            return utility_state
    raise RuntimeError(
        f"No verified feasible HEN initial state for {case}; "
        "stop before running an unscorable search"
    )


def _candidate_structure_score(
    data: tuple[Any, ...],
    state: Sequence[int],
    match_set: HENMatchSet,
    i: int,
    counts: HENStructureCounts,
    targets: HENStructureTargets,
    strategy: HENStrategyProgram | None,
    preferred_kind: str | None = None,
    jitter: bool = True,
) -> float:
    h, c = match_set.matches[i]
    kind = _edge_kind((h, c))
    score = _strategy_rank_score(strategy, data, state, match_set, i, jitter=jitter)
    if preferred_kind is not None and kind == preferred_kind:
        score += 1.8
    if _kind_count(counts, kind) < _kind_target(targets, kind):
        score += 1.1
    if h != "HU" and counts.hot_counts.get(h, 0) == 0:
        score += 2.2
    if c != "CU" and counts.cold_counts.get(c, 0) == 0:
        score += 2.2
    if h != "HU" and counts.hot_counts.get(h, 0) >= targets.hot_max_degree:
        score -= 1.4
    if c != "CU" and counts.cold_counts.get(c, 0) >= targets.cold_max_degree:
        score -= 1.4
    if kind != "process" and counts.process < targets.process_target:
        score -= 0.5
    qmax = max(match_set.qs) if match_set.qs else 1.0
    score += 0.2 * (float(match_set.qs[i]) / max(qmax, 1e-12))
    return score


def _select_structure_add(
    data: tuple[Any, ...],
    state: Sequence[int],
    match_set: HENMatchSet,
    counts: HENStructureCounts,
    targets: HENStructureTargets,
    strategy: HENStrategyProgram | None,
    preferred_kind: str | None = None,
    required_hot: str | None = None,
    required_cold: str | None = None,
    allow_degree_overflow: bool = False,
) -> int | None:
    candidates = []
    for i, value in enumerate(state):
        if int(value) > 0:
            continue
        h, c = match_set.matches[i]
        if required_hot is not None and h != required_hot:
            continue
        if required_cold is not None and c != required_cold:
            continue
        if preferred_kind is not None and _edge_kind((h, c)) != preferred_kind:
            continue
        if not allow_degree_overflow:
            if h != "HU" and counts.hot_counts.get(h, 0) >= targets.hot_max_degree:
                continue
            if c != "CU" and counts.cold_counts.get(c, 0) >= targets.cold_max_degree:
                continue
        candidates.append(i)
    if not candidates:
        return None
    return max(
        candidates,
        key=lambda i: _candidate_structure_score(
            data,
            state,
            match_set,
            i,
            counts,
            targets,
            strategy,
            preferred_kind=preferred_kind,
            jitter=True,
        ),
    )


__all__ = (
    "_default_destroy_sizes",
    "_legacy_enforce_active_count",
    "_legacy_eoh_seed_initial_state",
    "_utility_only_initial_state",
    "_fixed_feasible_initial_record",
    "_fixed_feasible_initial_state",
    "_fixed_feasible_initial_tac",
    "_external_initial_record",
    "_external_initial_state",
    "_external_initial_physical_snapshot",
    "_fixed_bad_initial_state",
    "_build_structured_initial_state",
    "_seed_initial_state",
    "_candidate_structure_score",
    "_select_structure_add",
)
