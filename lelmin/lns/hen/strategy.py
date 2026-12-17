"""Internal HEN strategy component."""

from __future__ import annotations

import math
import inspect
import os
import random
import signal
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Sequence

from ...profiles import HENMatchSet
from ..common import compile_scoring_namespace, finite_scores
from ...scoring_interface import check_hen_score_signature
from ...tools.paths import si_g_path

from .types import (
    FIT_ACTIVE_TARGET_COEF,
    FIT_FEATURE_MEAN,
    FIT_FEATURE_STD,
    FIT_RETAIN_COEF,
    HENStrategyProgram,
    HEN_PUBLIC_EDGE_FEATURE_NAMES,
    coverage_counts,
)

from .physics import (
    _edge_kind,
    _load_stage,
    _stream_duties,
    _transition_edge_signals,
    _valid_hen_solve_context,
    build_hen_public_edge_features,
    pack_hen_public_physical_feature,
    unpack_hen_public_edge_quantities,
)


_CURRENT_REPAIR_NAME = ""


def _set_current_repair_name(name: str | None) -> None:
    global _CURRENT_REPAIR_NAME
    _CURRENT_REPAIR_NAME = str(name or "")


def _current_repair_name() -> str:
    return _CURRENT_REPAIR_NAME


_CANONICAL_HEN_STRATEGY_PATH = si_g_path()


def _canonical_hen_strategy_code() -> str:
    """Return the canonical SI-G edge-score source selected by LELMIN."""
    try:
        return _CANONICAL_HEN_STRATEGY_PATH.read_text(encoding="utf-8")
    except OSError:
        return ""


def compile_hen_strategy(code_str: str | None) -> HENStrategyProgram:
    # The canonical request scorer must pass through the same adapter as an
    # explicitly supplied scorer. Loading it at the old fallback below would
    # bypass the request/candidate-bundle adapters.
    if not code_str:
        code_str = _CANONICAL_HEN_STRATEGY_PATH.read_text(encoding="utf-8")
    namespace = compile_scoring_namespace(code_str, strict=bool(code_str))
    score_fn = namespace.get("compute_neighbor_score")
    unified_score = namespace.get("score_repair_candidates")

    # New evolution target: one public function, one request object, one
    # structured result. The framework keeps its historical internal adapter
    # signature, while the evolved code sees only the documented request.
    if code_str and callable(score_fn):
        try:
            request_mode = list(inspect.signature(score_fn).parameters) == ["request"]
        except (TypeError, ValueError):
            request_mode = False
        if request_mode:
            raw_request_score = score_fn

            def _make_request(
                data, state, matches, base=1.0,
                hot_counts=None, cold_counts=None, qs=None,
                exploration_history=None, restart_counter=None,
                physical_feature=None, solver_context=None, source_state=None,
                action_features=None, action_feature_names=None,
                action_states=None, candidate_bundle=None,
            ):
                bundle = dict(candidate_bundle) if isinstance(candidate_bundle, dict) else {}
                if "repair_actions" not in bundle and isinstance(action_states, (list, tuple)):
                    repairs = []
                    features = action_features if isinstance(action_features, (list, tuple)) else []
                    for index, candidate_state in enumerate(action_states):
                        feature = features[index] if index < len(features) and isinstance(features[index], dict) else {}
                        repairs.append({
                            "destroy_id": feature.get("destroy_id", index),
                            "state": list(candidate_state),
                            "features": dict(feature),
                        })
                    bundle["repair_actions"] = repairs
                return {
                    "data": data, "state": state, "matches": matches, "base": base,
                    "hot_counts": hot_counts, "cold_counts": cold_counts, "qs": qs,
                    "exploration_history": exploration_history,
                    "restart_counter": restart_counter,
                    "physical_feature": physical_feature,
                    "solver_context": solver_context,
                    "source_state": source_state,
                    "action_features": action_features,
                    "action_feature_names": action_feature_names,
                    "action_states": action_states,
                    "candidate_bundle": bundle,
                }

            def request_edge_score(
                data, state, matches, base=1.0,
                hot_counts=None, cold_counts=None, qs=None,
                exploration_history=None, restart_counter=None,
                physical_feature=None, solver_context=None, source_state=None,
            ):
                result = raw_request_score(_make_request(
                    data, state, matches, base=base,
                    hot_counts=hot_counts, cold_counts=cold_counts, qs=qs,
                    exploration_history=exploration_history,
                    restart_counter=restart_counter,
                    physical_feature=physical_feature,
                    solver_context=solver_context, source_state=source_state,
                ))
                return result.get("neighbor_scores", []) if isinstance(result, dict) else result

            def request_candidate_score(
                data, state, matches, base=1.0, qs=None,
                physical_feature=None, action_features=None,
                action_feature_names=None, action_states=None,
                solver_context=None,
            ):
                result = raw_request_score(_make_request(
                    data, state, matches, base=base, qs=qs,
                    physical_feature=physical_feature,
                    solver_context=solver_context,
                    action_features=action_features,
                    action_feature_names=action_feature_names,
                    action_states=action_states,
                ))
                return result.get("repair_scores", []) if isinstance(result, dict) else result

            request_edge_score._lelmin_repair_action_score = request_candidate_score
            request_edge_score._lelmin_action_aware = True
            request_edge_score._lelmin_needs_action_states = True
            request_edge_score._lelmin_request_unified = True
            # The bundle coordinator uses the historical internal call shape.
            # Keep the evolved public function request-only, but expose a
            # private compatibility adapter that reconstructs the same request
            # when complete destroy/repair bundles are scored.
            def request_unified_compat(
                data, state, matches, base=1.0,
                hot_counts=None, cold_counts=None, qs=None,
                exploration_history=None, restart_counter=None,
                physical_feature=None, solver_context=None, source_state=None,
                action_features=None, action_feature_names=None,
                action_states=None, candidate_bundle=None,
            ):
                return raw_request_score(_make_request(
                    data, state, matches, base=base,
                    hot_counts=hot_counts, cold_counts=cold_counts, qs=qs,
                    exploration_history=exploration_history,
                    restart_counter=restart_counter,
                    physical_feature=physical_feature,
                    solver_context=solver_context,
                    source_state=source_state,
                    action_features=action_features,
                    action_feature_names=action_feature_names,
                    action_states=action_states,
                    candidate_bundle=candidate_bundle,
                ))

            request_edge_score._lelmin_unified_raw = request_unified_compat
            target_active_count = namespace.get("target_active_count")
            score_candidate_match = namespace.get("score_candidate_match")
            predict_stage = namespace.get("predict_stage")
            return HENStrategyProgram(
                score_fn=request_edge_score,
                target_active_count=target_active_count if callable(target_active_count) else None,
                score_candidate_match=score_candidate_match if callable(score_candidate_match) else None,
                predict_stage=predict_stage if callable(predict_stage) else None,
            )
    is_exact_unified = False
    # The complete physical SI-G now exposes one public
    # ``compute_neighbor_score`` function.  Its optional action inputs allow
    # the caller to supply both candidate pools in the same invocation without
    # adding a second public scorer.  Keep the older
    # ``score_repair_candidates`` entry point loadable for previously frozen
    # isolated policies.
    if code_str and callable(score_fn):
        try:
            is_exact_unified = "action_states" in inspect.signature(score_fn).parameters
        except (TypeError, ValueError):
            is_exact_unified = False
        if is_exact_unified:
            unified_score = score_fn
    if code_str and not callable(score_fn) and callable(unified_score):
        try:
            is_exact_unified = "action_states" in inspect.signature(unified_score).parameters
        except (TypeError, ValueError):
            is_exact_unified = False
    if is_exact_unified:
        # Exact unified policies retain both numerical SI-G calculations in a
        # single public function.  These adapters only satisfy the old loader
        # and do not duplicate or alter either calculation.  The raw function
        # remains available to the bundle coordinator for one-call scoring.
        raw_parameters = inspect.signature(unified_score).parameters
        raw_accepts_bundle = "candidate_bundle" in raw_parameters

        def invoke_unified(
            data, state, matches, base=1.0,
            hot_counts=None, cold_counts=None, qs=None,
            exploration_history=None, restart_counter=None,
            physical_feature=None, solver_context=None, source_state=None,
            action_features=None, action_feature_names=None,
            action_states=None, candidate_bundle=None,
        ):
            features = action_features
            states = action_states
            names = action_feature_names
            if isinstance(candidate_bundle, dict):
                repairs = candidate_bundle.get("repair_actions", ())
                repairs = list(repairs) if isinstance(repairs, (list, tuple)) else []
                if not states:
                    states = [
                        list(row.get("state", ()))
                        for row in repairs if isinstance(row, dict)
                    ]
                # Always synchronize the join key, even when the caller has
                # already supplied feature rows.  ``bundle_scoring`` passes
                # those rows separately, and silently keeping a stale or
                # missing destroy_id would mis-pair the historical joint score.
                supplied = list(features) if isinstance(features, (list, tuple)) else []
                projected = []
                for index, row in enumerate(repairs):
                    item = dict(supplied[index]) if index < len(supplied) and isinstance(supplied[index], dict) else {}
                    if isinstance(row, dict):
                        item.update(dict(row.get("features", {}) or {}))
                        item["destroy_id"] = row.get("destroy_id", index)
                    projected.append(item)
                if projected:
                    features = projected
                if not names:
                    names = list(candidate_bundle.get("action_feature_names", ()) or ())
            kwargs = dict(
                base=base, hot_counts=hot_counts, cold_counts=cold_counts,
                qs=qs, exploration_history=exploration_history,
                restart_counter=restart_counter, physical_feature=physical_feature,
                solver_context=solver_context, source_state=source_state,
                action_features=features, action_feature_names=names,
                action_states=states,
            )
            if raw_accepts_bundle:
                kwargs["candidate_bundle"] = candidate_bundle
            return unified_score(data, state, matches, **kwargs)

        def unified_edge_score(
            data, state, matches, base=1.0,
            hot_counts=None, cold_counts=None, qs=None,
            exploration_history=None, restart_counter=None,
            physical_feature=None, solver_context=None, source_state=None,
        ):
            result = invoke_unified(
                data, state, matches, base=base, qs=qs,
                exploration_history=exploration_history,
                restart_counter=restart_counter,
                physical_feature=physical_feature,
                solver_context=solver_context,
                source_state=source_state,
            )
            return result.get("neighbor_scores", []) if isinstance(result, dict) else result

        def unified_candidate_score(
            data, state, matches, base=1.0, qs=None,
            physical_feature=None, action_features=None,
            action_feature_names=None, action_states=None,
            solver_context=None,
        ):
            result = invoke_unified(
                data, state, matches, base=base, qs=qs,
                physical_feature=physical_feature,
                solver_context=solver_context,
                action_features=action_features,
                action_feature_names=action_feature_names,
                action_states=action_states,
            )
            return result.get("repair_scores", []) if isinstance(result, dict) else result

        score_fn = unified_edge_score
        score_fn._lelmin_repair_action_score = unified_candidate_score
        score_fn._lelmin_action_aware = True
        score_fn._lelmin_needs_action_states = True
        score_fn._lelmin_exact_unified = True
        score_fn._lelmin_unified_raw = invoke_unified
        namespace.pop("score_repair_candidates", None)

    compact_feature_score = namespace.get("score_repair_candidates")
    if (code_str and not callable(score_fn)
            and callable(compact_feature_score)):
        # Compact policies expose one LLM-evolvable feature combiner.  The
        # adapters below keep the historical framework contract while moving
        # all physical feature construction outside the policy.
        def compact_edge_score(
            data, state, matches, base=1.0,
            hot_counts=None, cold_counts=None, qs=None,
            exploration_history=None, restart_counter=None,
            physical_feature=None, solver_context=None, source_state=None,
        ):
            rows = ((physical_feature or {}).get("edge_quantities", [])
                    if isinstance(physical_feature, dict) else [])
            history_data = exploration_history if isinstance(exploration_history, dict) else {}
            reference = history_data.get("_reference", {})
            stagnation = reference.get(
                "stagnation_steps", history_data.get("_stagnation", 0.0)
            ) if isinstance(reference, dict) else history_data.get("_stagnation", 0.0)
            recent = history_data.get("_recent_events", [])
            raw = compact_feature_score(
                rows or [{} for _ in matches],
                phase=max(0.0, min(2.0, float(stagnation) / 12.0)),
                history=max(0.0, float(stagnation)) + 0.25 * len(recent),
                restart=(restart_counter or {}).get("count", 0.0)
                if isinstance(restart_counter, dict) else 0.0,
            )
            return [float(base) + float(value)
                    for value in list(raw)[:len(matches)]]

        def compact_candidate_score(
            data, state, matches, base=1.0, qs=None,
            physical_feature=None, action_features=None,
            action_feature_names=None, action_states=None,
            solver_context=None,
        ):
            from .repair_potential import (
                score_repair_candidates as physical_candidate_score,
            )

            names = list(action_feature_names or [])
            rows = []
            for row in action_features or []:
                if isinstance(row, dict):
                    rows.append(dict(row))
                else:
                    rows.append({name: value for name, value in zip(names, row)})
            physical = physical_candidate_score(
                data, state, matches, base=0.0,
                physical_feature=physical_feature,
                action_features=action_features,
                action_feature_names=action_feature_names,
                action_states=action_states,
                solver_context=solver_context,
            )
            for row, value in zip(rows, physical):
                row["physical_potential"] = float(value)
            raw = compact_feature_score(rows)
            return [float(base) + float(value) for value in raw]

        score_fn = compact_edge_score
        score_fn._lelmin_repair_action_score = compact_candidate_score
        score_fn._lelmin_action_aware = True
        score_fn._lelmin_needs_action_states = True
        score_fn._lelmin_compact_unified = True
        # Do not let the generic legacy branch replace the adapter with the
        # compact function, whose intentionally simple signature is different.
        namespace.pop("score_repair_candidates", None)
    if code_str and not callable(score_fn):
        raise ValueError("score code must define callable compute_neighbor_score")
    if not callable(score_fn):
        # The canonical SI-G physical-rule scorer is the target-blind default;
        # the legacy simple scorer remains only as a last-resort fallback.
        canonical_code = _canonical_hen_strategy_code()
        if canonical_code:
            namespace = compile_scoring_namespace(canonical_code, strict=False)
            score_fn = namespace.get("compute_neighbor_score")
            if not callable(score_fn):
                raise ValueError(
                    "canonical si_g strategy must define callable compute_neighbor_score"
                )
    if callable(score_fn):
        check_hen_score_signature(score_fn)
    # An explicit framework setting owns candidate evaluation independently of SI-G.
    # Legacy combined scorers keep their original action path unchanged.
    repair_policy = os.environ.get("LELMIN_HEN_REPAIR_ACTION_POLICY", "")
    if repair_policy and repair_policy != "recovery_square":
        raise ValueError("unknown repair action policy: " + repair_policy)
    if (callable(score_fn)
            and bool(code_str)
            and os.environ.get("LELMIN_HEN_SINGLE_ACTION_SCORE") == "1"
            and repair_policy == "recovery_square"
            and not getattr(score_fn, "_lelmin_action_aware", False)):
        from .repair_potential import score_repair_candidates
        score_fn._lelmin_repair_action_score = score_repair_candidates
        # Historical capability flags are also consumed by stage-beam generation.
        score_fn._lelmin_action_aware = True
        score_fn._lelmin_needs_action_states = True
    target_active_count = namespace.get("target_active_count")
    score_candidate_match = namespace.get("score_candidate_match")
    predict_stage = namespace.get("predict_stage")
    repair_candidate_score = namespace.get("score_repair_candidates")
    if (callable(score_fn) and bool(code_str)
            and os.environ.get("LELMIN_HEN_SINGLE_ACTION_SCORE") == "1"
            and repair_policy == "recovery_square"
            and callable(repair_candidate_score)):
        # An explicitly supplied candidate scorer is part of SI-G. It is only
        # used in the isolated action-priority experiment; the default package
        # keeps the historical physical repair scorer.
        score_fn._lelmin_repair_action_score = repair_candidate_score
        score_fn._lelmin_action_aware = True
        score_fn._lelmin_needs_action_states = True
    return HENStrategyProgram(
        score_fn=score_fn if callable(score_fn) else default_compute_neighbor_score,
        target_active_count=target_active_count if callable(target_active_count) else None,
        score_candidate_match=score_candidate_match if callable(score_candidate_match) else None,
        predict_stage=predict_stage if callable(predict_stage) else None,
    )


_canonical_hen_score_fn_cache: object | None = None


def canonical_hen_score_fn():
    """Return the canonical SI-G compute_neighbor_score (cached).

    Repairs that run without an explicit strategy program (strategy=None) must
    still score with the canonical target-blind SI-G scorer instead of the
    legacy simple default.
    """
    global _canonical_hen_score_fn_cache
    if _canonical_hen_score_fn_cache is None:
        _canonical_hen_score_fn_cache = compile_hen_strategy(None).score_fn
    return _canonical_hen_score_fn_cache


def default_compute_neighbor_score(
    data,
    state,
    matches,
    base=1.0,
    hot_counts=None,
    cold_counts=None,
    qs=None,
    exploration_history=None,
    restart_counter=None,
    physical_feature=None,
    solver_context=None,
    source_state=None,
):
    reference = (exploration_history or {}).get("_reference", {})
    reference_status = str(reference.get("status") or "").lower()
    structure_diagnostics = reference.get("structure")
    if not isinstance(structure_diagnostics, dict):
        structure_diagnostics = {}
    missing_hot = set(str(x) for x in structure_diagnostics.get("missing_hot", []) or [])
    missing_cold = set(str(x) for x in structure_diagnostics.get("missing_cold", []) or [])
    degree_over_hot = set(str(x) for x in structure_diagnostics.get("degree_over_hot", []) or [])
    degree_over_cold = set(str(x) for x in structure_diagnostics.get("degree_over_cold", []) or [])
    kind_deficits = structure_diagnostics.get("kind_deficits", {}) or {}
    process_deficit = max(0.0, float(kind_deficits.get("process", 0.0) or 0.0))
    active_deficit = max(0.0, float(structure_diagnostics.get("active_deficit", 0.0) or 0.0))
    qvals = qs or [1.0] * len(matches)
    qmax = max(qvals) if qvals else 1.0
    try:
        transition_signals = _transition_edge_signals(
            data,
            state,
            matches,
            qs=qvals,
            max_stage=int(data[24]),
        )
    except Exception:
        transition_signals = [{} for _ in matches]
    scores = []
    for i, (h, c) in enumerate(matches):
        active = int(state[i]) > 0
        q_norm = float(qvals[i]) / max(qmax, 1e-12)
        redundancy = 0.0
        if active and h != "HU" and hot_counts:
            redundancy += max(0, hot_counts.get(h, 0) - 1)
        if active and c != "CU" and cold_counts:
            redundancy += max(0, cold_counts.get(c, 0) - 1)
        utility_penalty = 0.2 if (h == "HU" or c == "CU") else 0.0
        score = float(base) + redundancy + (1.0 - q_norm) + utility_penalty
        if active and reference_status == "infeasible":
            protects_missing = (h != "HU" and str(h) in missing_hot) or (c != "CU" and str(c) in missing_cold)
            if protects_missing:
                score -= 1.2
            if process_deficit > 0 and (h == "HU" or c == "CU"):
                score += 0.8
            if active_deficit > 0:
                score -= 0.5
            if (h != "HU" and str(h) in degree_over_hot) or (c != "CU" and str(c) in degree_over_cold):
                score += 0.9
        signal = transition_signals[i] if i < len(transition_signals) and isinstance(transition_signals[i], dict) else {}
        if active:
            score += 0.85 * float(signal.get("delete_score", 0.0))
        else:
            # Inactive scores are ignored by destroy and remain available to
            # repair as add-priority signals.
            score += 0.85 * float(signal.get("add_score", 0.0))
        scores.append(max(1e-6, score))
    return scores


def _heuristic_active_target(data: tuple[Any, ...], match_set: HENMatchSet) -> float:
    n_matches = float(len(match_set.matches))
    row = [1.0, float(data[-2]), n_matches, float(len(data[0])), float(len(data[4])), float(data[-1])]
    pred = sum(a * b for a, b in zip(row, FIT_ACTIVE_TARGET_COEF))
    return max(float(data[-2]), min(n_matches, pred))


def _physical_retain_priority(data: tuple[Any, ...], match_set: HENMatchSet, i: int, stage: int | None = None) -> float:
    thin, tcin = data[0], data[4]
    thuin, tcuin = data[10], data[15]
    n = max(1, len(match_set.matches))
    n_hot = max(1, len(thin))
    n_cold = max(1, len(tcin))
    stage_num = max(1.0, float(data[-1]))
    h, c = match_set.matches[i]
    qmax = max(match_set.qs) if match_set.qs else 1.0
    q_norm = float(match_set.qs[i]) / max(qmax, 1e-12)
    hot_loads, cold_loads = _stream_duties(data)
    hload = cold_loads.get(c, 0.0) if h == "HU" else hot_loads.get(h, 0.0)
    cload = hot_loads.get(h, 0.0) if c == "CU" else cold_loads.get(c, 0.0)
    hmax = max(max(hot_loads.values() or [1.0]), 1e-12)
    cmax = max(max(cold_loads.values() or [1.0]), 1e-12)
    hdeg = sum(1 for hh, _ in match_set.matches if hh == h) if h != "HU" else n_cold
    cdeg = sum(1 for _, cc in match_set.matches if cc == c) if c != "CU" else n_hot

    if h == "HU":
        gap = float(thuin) - float(tcin[c])
    elif c == "CU":
        gap = float(thin[h]) - float(tcuin)
    else:
        gap = float(thin[h]) - float(tcin[c])
    process_gaps = [abs(float(thin[hh]) - float(tcin[cc])) for hh in thin for cc in tcin]
    gap_norm = max(0.0, gap) / max(1.0, max(process_gaps or [1.0]))
    if stage is None:
        stage = _load_stage(i, match_set)
    stage_frac = float(max(0, int(stage))) / stage_num if int(stage) > 0 else 0.0
    features = [
        q_norm,
        math.sqrt(max(0.0, q_norm)),
        1.0 if h != "HU" and c != "CU" else 0.0,
        1.0 if h == "HU" else 0.0,
        1.0 if c == "CU" else 0.0,
        float(hload) / hmax,
        float(cload) / cmax,
        gap_norm,
        float(hdeg) / float(n),
        float(cdeg) / float(n),
        float(n_hot) / 22.0,
        float(n_cold) / 17.0,
        float(n) / 409.0,
        float(data[-2]) / float(n),
        stage_num / 17.0,
        stage_frac,
        stage_frac * stage_frac,
    ]
    z = FIT_RETAIN_COEF[0]
    for value, mean_value, std_value, coef in zip(features, FIT_FEATURE_MEAN, FIT_FEATURE_STD, FIT_RETAIN_COEF[1:]):
        z += coef * ((float(value) - mean_value) / max(std_value, 1e-12))
    return float(1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, z)))))


def _physical_stage(i: int, data: tuple[Any, ...], match_set: HENMatchSet, randomized: bool = True) -> int:
    return _load_stage(i, match_set)


def _physical_rank_score(data: tuple[Any, ...], match_set: HENMatchSet, i: int, jitter: bool = False) -> float:
    retain = _physical_retain_priority(data, match_set, i)
    qmax = max(match_set.qs) if match_set.qs else 1.0
    qnorm = float(match_set.qs[i]) / max(qmax, 1e-12)
    h, c = match_set.matches[i]
    process_bonus = 0.08 if h != "HU" and c != "CU" else 0.0
    utility_bonus = 0.05 if retain >= 0.65 and (h == "HU" or c == "CU") else 0.0
    noise = random.random() * 0.03 if jitter else 0.0
    return 2.4 * retain + 0.45 * qnorm + process_bonus + utility_bonus + noise


def _physical_ranked_indices(
    data: tuple[Any, ...],
    match_set: HENMatchSet,
    state: Sequence[int] | None = None,
    jitter: bool = False,
    strategy: HENStrategyProgram | None = None,
) -> list[int]:
    return sorted(
        range(len(match_set.matches)),
        key=lambda i: _strategy_rank_score(strategy, data, state, match_set, i, jitter=jitter),
        reverse=True,
    )


def _strategy_active_target(
    strategy: HENStrategyProgram | None,
    data: tuple[Any, ...],
    match_set: HENMatchSet,
) -> float:
    fn = strategy.target_active_count if strategy is not None else None
    if callable(fn):
        try:
            value = fn(
                data,
                match_set.matches,
                qs=match_set.qs,
                nmin=int(data[-2]),
                max_stage=match_set.max_stage,
            )
            numeric = float(value)
            if math.isfinite(numeric):
                return max(float(data[-2]), min(float(len(match_set.matches)), numeric))
        except Exception:
            pass
    return _heuristic_active_target(data, match_set)


def _strategy_rank_score(
    strategy: HENStrategyProgram | None,
    data: tuple[Any, ...],
    state: Sequence[int] | None,
    match_set: HENMatchSet,
    i: int,
    jitter: bool = False,
) -> float:
    fn = strategy.score_candidate_match if strategy is not None else None
    if callable(fn):
        try:
            local_state = list(state) if state is not None else [0 for _ in match_set.matches]
            hot_counts, cold_counts = coverage_counts(data, local_state, match_set.matches)
            value = fn(
                data,
                local_state,
                match_set.matches,
                i,
                qs=match_set.qs,
                hot_counts=hot_counts,
                cold_counts=cold_counts,
                max_stage=match_set.max_stage,
                match_set=match_set,
                repair_name=_current_repair_name(),
            )
            numeric = float(value)
            if math.isfinite(numeric):
                return numeric + (random.random() * 0.03 if jitter else 0.0)
        except Exception:
            pass
    score = _physical_rank_score(data, match_set, i, jitter=jitter)
    return score


def _strategy_stage(
    strategy: HENStrategyProgram | None,
    i: int,
    data: tuple[Any, ...],
    state: Sequence[int] | None,
    match_set: HENMatchSet,
    randomized: bool = True,
) -> int:
    fn = strategy.predict_stage if strategy is not None else None
    if callable(fn):
        try:
            local_state = list(state) if state is not None else [0 for _ in match_set.matches]
            value = fn(
                data,
                local_state,
                match_set.matches,
                i,
                qs=match_set.qs,
                max_stage=match_set.max_stage,
                repair_name=_current_repair_name(),
            )
            stage = int(round(float(value)))
            if randomized and match_set.max_stage > 1:
                stage += random.choice([-1, 0, 0, 1])
            return max(1, min(max(1, match_set.max_stage), stage))
        except Exception:
            pass
    return _physical_stage(i, data, match_set, randomized=randomized)


def _compute_destroy_scores(
    score_fn: Callable,
    data: tuple[Any, ...],
    state: list[int],
    match_set: HENMatchSet,
    exploration_history: dict[str, Any],
    restart_counter: dict[str, int],
) -> list[float]:
    hot_counts, cold_counts = coverage_counts(data, state, match_set.matches)
    reference = exploration_history.get("_reference", {}) if isinstance(exploration_history, dict) else {}
    if not isinstance(reference, dict):
        reference = {}
    repair_name = ""
    if isinstance(exploration_history, dict):
        repair_name = str(exploration_history.get("_current_repair_name") or "")
    if not repair_name:
        repair_name = _current_repair_name()
    solver_context = (
        exploration_history.get("_solver_context")
        if isinstance(exploration_history, dict)
        else None
    )
    solver_context = _valid_hen_solve_context(solver_context, state, len(match_set.matches))
    physical_features = build_hen_public_edge_features(
        data,
        state,
        match_set,
        solver_context=solver_context,
    )
    destroy_context = {}
    if os.environ.get("LELMIN_HEN_SCORE_OWNERSHIP", "random").strip().lower() == "si_g_owns_physics":
        from .physics import _thermal_state_proxy
        proxy = _thermal_state_proxy(data, state, match_set)
        destroy_context["delete_scores"] = list(proxy.get("delete_scores") or [])
        destroy_context["add_scores"] = list(proxy.get("add_scores") or [])
    raw = score_fn(data, state, match_set.matches, base=1.0, hot_counts=hot_counts, cold_counts=cold_counts, qs=match_set.qs, exploration_history=exploration_history, restart_counter=restart_counter, physical_feature=pack_hen_public_physical_feature(physical_features, destroy_context=destroy_context), solver_context=solver_context, source_state=state)
    # Unified SI-G policies return a mapping containing separate pools.  The
    # destroy phase consumes only the edge pool; passing the mapping directly
    # to ``finite_scores`` would iterate over its string keys and silently
    # replace every score with the default value.
    if isinstance(raw, dict):
        raw = raw.get("neighbor_scores", ())
    scores = finite_scores(raw, len(state), default=1.0)
    return scores


def _dynamic_destroy_enabled() -> bool:
    return os.environ.get("LELMIN_HEN_DYNAMIC_DESTROY", "1").strip().lower() not in {
        "0",
        "false",
        "no",
        "off",
    }


def _dynamic_destroy_stats(
    exploration_history: dict[str, Any],
) -> dict[str, Any]:
    events = exploration_history.get("_recent_events", []) if isinstance(exploration_history, dict) else []
    if not isinstance(events, list):
        events = []
    edge_seen: Counter[int] = Counter()
    edge_bad: Counter[int] = Counter()
    edge_good: Counter[int] = Counter()
    drop_counter: Counter[tuple[int, ...]] = Counter()
    good_removed: Counter[int] = Counter()
    good_added: Counter[int] = Counter()
    recent_state_keys: set[tuple[int, ...]] = set()
    good_drop_streams: Counter[tuple[str, str, str]] = Counter()
    bad_drop_streams: Counter[tuple[str, str, str]] = Counter()

    for event in events[-80:]:
        if not isinstance(event, dict):
            continue
        raw_dropped = event.get("dropped", [])
        if not isinstance(raw_dropped, (list, tuple)):
            raw_dropped = []
        dropped = tuple(sorted(int(i) for i in raw_dropped if isinstance(i, int)))
        if dropped:
            drop_counter[dropped] += 1
        key = event.get("state_key")
        if isinstance(key, (list, tuple)):
            recent_state_keys.add(tuple(int(v) for v in key))
        try:
            improvement = float(event.get("improvement", 0.0) or 0.0)
        except Exception:
            improvement = 0.0
        repeated = bool(event.get("repeated")) or bool(event.get("cache_hit"))
        source_value = event.get("source_search_value")
        candidate_value = event.get("candidate_search_value")
        non_improving = improvement <= 1e-9
        try:
            if source_value is not None and candidate_value is not None:
                non_improving = non_improving and float(candidate_value) >= float(source_value) - 1e-9
        except Exception:
            pass
        is_bad = bool(dropped) and (non_improving or repeated)
        is_good = bool(dropped) and improvement > 1e-9
        for i in dropped:
            edge_seen[i] += 1
            if is_bad:
                edge_bad[i] += 1
            if is_good:
                edge_good[i] += 1
        if is_good:
            for i in event.get("removed", []) or []:
                if isinstance(i, int):
                    good_removed[i] += 1
            for i in event.get("added", []) or []:
                if isinstance(i, int):
                    good_added[i] += 1
    return {
        "edge_seen": edge_seen,
        "edge_bad": edge_bad,
        "edge_good": edge_good,
        "drop_counter": drop_counter,
        "good_removed": good_removed,
        "good_added": good_added,
        "recent_state_keys": recent_state_keys,
        "good_drop_streams": good_drop_streams,
        "bad_drop_streams": bad_drop_streams,
        "event_count": len(events),
    }


def _dynamic_adjust_destroy_scores(
    data: tuple[Any, ...],
    state: list[int],
    match_set: HENMatchSet,
    scores: list[float],
    exploration_history: dict[str, Any],
) -> tuple[list[float], dict[str, Any]]:
    mode = os.environ.get("LELMIN_HEN_SCORE_OWNERSHIP", "legacy").strip().lower()
    if mode in {"flat", "top3", "si_g_destroy_repair"}:
        return list(scores), {"enabled": False, "history_owner": "si_g" if mode != "flat" else "none", "mode": mode}
    if os.environ.get("LELMIN_HEN_SCORE_OWNS_HISTORY") == "1":
        return list(scores), {"enabled": False, "history_owner": "score"}
    if not _dynamic_destroy_enabled():
        return scores, {"enabled": False}
    stats = _dynamic_destroy_stats(exploration_history)
    events_seen = int(stats.get("event_count", 0) or 0)
    if events_seen <= 0:
        return scores, {"enabled": True, "events": 0}

    reference = exploration_history.get("_reference", {}) if isinstance(exploration_history, dict) else {}
    stagnation = 0
    if isinstance(reference, dict):
        try:
            stagnation = int(reference.get("stagnation_steps", 0) or 0)
        except Exception:
            stagnation = 0
    stagnation_scale = min(1.8, 0.8 + float(stagnation) / 180.0)
    active = [i for i, value in enumerate(state) if int(value) > 0]
    qmax = max(match_set.qs) if match_set.qs else 1.0
    edge_seen: Counter[int] = stats["edge_seen"]
    edge_bad: Counter[int] = stats["edge_bad"]
    edge_good: Counter[int] = stats["edge_good"]
    good_removed: Counter[int] = stats["good_removed"]
    good_added: Counter[int] = stats["good_added"]

    successful_added_streams: Counter[tuple[str, str]] = Counter()
    for i, count in good_added.items():
        if 0 <= int(i) < len(match_set.matches):
            h, c = match_set.matches[int(i)]
            if h != "HU":
                successful_added_streams[("hot", str(h))] += int(count)
            if c != "CU":
                successful_added_streams[("cold", str(c))] += int(count)

    adjusted = list(scores)
    for i in active:
        h, c = match_set.matches[i]
        kind = _edge_kind((h, c))
        qnorm = float(match_set.qs[i]) / max(qmax, 1e-12)
        penalty = 0.0
        penalty += min(2.4, 0.32 * float(edge_bad.get(i, 0)))
        penalty += min(0.9, 0.06 * float(edge_seen.get(i, 0)))
        if edge_seen.get(i, 0) >= 3 and edge_good.get(i, 0) <= 0:
            penalty += 0.45 * stagnation_scale

        boost = 0.0
        if edge_seen.get(i, 0) <= 0 and stagnation >= 8:
            boost += 0.18 * stagnation_scale
        if good_removed.get(i, 0) > 0 and edge_bad.get(i, 0) <= good_removed.get(i, 0):
            boost += min(0.45, 0.10 * float(good_removed.get(i, 0)))
        if kind != "process":
            if h != "HU":
                boost += min(0.35, 0.05 * float(successful_added_streams.get(("hot", str(h)), 0)))
            if c != "CU":
                boost += min(0.35, 0.05 * float(successful_added_streams.get(("cold", str(c)), 0)))
        else:
            boost -= 0.08 * (1.0 - qnorm)

        adjusted[i] = max(1e-6, float(adjusted[i]) - penalty + boost + random.random() * 1e-4)

    return adjusted, {
        "enabled": True,
        "events": events_seen,
        "stagnation_steps": int(stagnation),
        "bad_edges": int(len(edge_bad)),
        "seen_edges": int(len(edge_seen)),
        "good_removed_edges": int(len(good_removed)),
    }


def _select_diverse_destroy_set(
    active: list[int],
    scores: list[float],
    target_count: int,
    exploration_history: dict[str, Any],
) -> tuple[list[int], dict[str, Any]]:
    mode = os.environ.get("LELMIN_HEN_SCORE_OWNERSHIP", "legacy").strip().lower()
    if mode in {"flat", "top3", "si_g_destroy_repair"}:
        target = max(1, min(int(target_count), len(active)))
        selected = sorted(active, key=lambda i: (-float(scores[i]), int(i)))[:target]
        return sorted(selected), {"enabled": False, "history_owner": "si_g" if mode != "flat" else "none", "mode": "score_top_k", "target_count": target, "candidate_sets": 1}
    if os.environ.get("LELMIN_HEN_SCORE_OWNS_HISTORY") == "1":
        target = max(1, min(int(target_count), len(active)))
        selected = sorted(active, key=lambda i: float(scores[i]), reverse=True)[:target]
        return sorted(selected), {"enabled": False, "history_owner": "score", "mode": "score_top_k", "target_count": target, "candidate_sets": 1}
    target = max(1, min(int(target_count), len(active)))
    if os.environ.get("LELMIN_HEN_RANK_SAMPLING", "0") == "1":
        from .rank_sampling import sample_ranked_subset
        selected = sample_ranked_subset(active, scores, target)
        return selected, {"enabled": True, "mode": "rank_sampling", "target_count": target}
    ranked = sorted(active, key=lambda i: float(scores[i]), reverse=True)
    baseline = tuple(sorted(ranked[:target]))
    if not _dynamic_destroy_enabled() or len(active) <= target:
        return list(baseline), {
            "enabled": _dynamic_destroy_enabled(),
            "selected_repeat_count": 0,
            "candidate_sets": 1,
        }

    stats = _dynamic_destroy_stats(exploration_history)
    drop_counter: Counter[tuple[int, ...]] = stats["drop_counter"]
    edge_bad: Counter[int] = stats["edge_bad"]
    edge_seen: Counter[int] = stats["edge_seen"]
    reference = exploration_history.get("_reference", {}) if isinstance(exploration_history, dict) else {}
    try:
        stagnation = int(reference.get("stagnation_steps", 0) or 0) if isinstance(reference, dict) else 0
    except Exception:
        stagnation = 0
    window_size = max(target + 3, min(len(active), target * 3 + 8))
    window = ranked[:window_size]
    candidates: list[tuple[int, ...]] = [baseline]

    tail = [i for i in window if i not in baseline]
    for swaps in range(1, min(4, target, len(tail)) + 1):
        local = list(ranked[:target])
        for _ in range(swaps):
            if not tail or not local:
                break
            remove_pos = max(range(len(local)), key=lambda pos: (edge_bad.get(local[pos], 0), edge_seen.get(local[pos], 0), -scores[local[pos]]))
            replacement = tail.pop(0)
            local[remove_pos] = replacement
        candidates.append(tuple(sorted(local)))

    try:
        sample_count = int(os.environ.get("LELMIN_HEN_DYNAMIC_DESTROY_SAMPLES", "18"))
    except Exception:
        sample_count = 18
    sample_count = max(0, min(80, sample_count))
    min_score = min(float(scores[i]) for i in window)
    weights = [max(1e-6, float(scores[i]) - min_score + 1e-3) for i in window]
    for _ in range(sample_count):
        pool = list(window)
        pool_weights = list(weights)
        chosen: list[int] = []
        while pool and len(chosen) < target:
            pick = random.choices(range(len(pool)), weights=pool_weights, k=1)[0]
            chosen.append(pool.pop(pick))
            pool_weights.pop(pick)
        if len(chosen) == target:
            candidates.append(tuple(sorted(chosen)))

    best_key = baseline
    best_value = -math.inf
    for key in candidates:
        raw = sum(float(scores[i]) for i in key)
        repeat_penalty = 1.15 * float(drop_counter.get(key, 0))
        edge_repeat_penalty = 0.10 * sum(float(edge_bad.get(i, 0)) for i in key)
        novelty = sum(1 for i in key if edge_seen.get(i, 0) <= 0) / float(target)
        diversity_bonus = (0.10 + min(0.35, float(stagnation) / 350.0)) * novelty * float(target)
        value = raw - repeat_penalty - edge_repeat_penalty + diversity_bonus + random.random() * 1e-6
        if value > best_value:
            best_value = value
            best_key = key

    return list(best_key), {
        "enabled": True,
        "selected_repeat_count": int(drop_counter.get(best_key, 0)),
        "baseline_repeat_count": int(drop_counter.get(baseline, 0)),
        "candidate_sets": int(len(candidates)),
        "target_count": int(target),
    }


def _structure_stage(
    strategy: HENStrategyProgram | None,
    i: int,
    data: tuple[Any, ...],
    state: Sequence[int] | None,
    match_set: HENMatchSet,
    add_index: int,
) -> int:
    max_stage = max(1, match_set.max_stage)
    if max_stage == 1:
        return 1
    stage = _strategy_stage(strategy, i, data, state, match_set, randomized=True)
    if max_stage >= 7:
        qmax = max(match_set.qs) if match_set.qs else 1.0
        qnorm = float(match_set.qs[i]) / max(qmax, 1e-12)
        early_prob = 0.45 + 0.25 * qnorm
        late_prob = 0.30 + 0.20 * (1.0 - qnorm)
        draw = random.random()
        if draw < early_prob:
            stage = random.choice([1, min(2, max_stage)])
        elif draw < early_prob + late_prob:
            stage = random.choice([max(1, max_stage - 2), max_stage])
    elif random.random() < 0.14:
        stage = random.choice([1, max_stage])
    return max(1, min(max_stage, stage))


__all__ = (
    "_CURRENT_REPAIR_NAME",
    "_set_current_repair_name",
    "_current_repair_name",
    "compile_hen_strategy",
    "default_compute_neighbor_score",
    "_heuristic_active_target",
    "_physical_retain_priority",
    "_physical_stage",
    "_physical_rank_score",
    "_physical_ranked_indices",
    "_strategy_active_target",
    "_strategy_rank_score",
    "_strategy_stage",
    "_compute_destroy_scores",
    "_dynamic_destroy_enabled",
    "_dynamic_destroy_stats",
    "_dynamic_adjust_destroy_scores",
    "_select_diverse_destroy_set",
    "_structure_stage",
)
