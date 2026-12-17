"""Internal HEN search component."""

from __future__ import annotations

import json
import math
import os
import random
import secrets
import time
from pathlib import Path
from statistics import mean
from typing import Any, Optional, Sequence

from ...iterative import IterationTrace, summarize_trace
from ...profiles import build_hen_profile
from ...problems.hen.standalone_verify import verify_fixed_solution
from ...fitness import mean_relative_improvement, relative_improvement
from ...search_feedback import SearchFeedback, fingerprint
from ..common import (
    OperatorPairAOS,
    sa_accept,
    state_key,
    update_temperature,
)

from .phase_aos import PhaseOperatorAOS

from .scorer_exploration import exploration_program, choose_program
from .topology_key import physical_order_key
from .acceptance import relative_sa_accept

from .types import (
    HENCaseResult,
    configured_repairs,
    get_hen_interface,
)

from .physics import (
    _build_hen_solve_context,
    build_hen_public_edge_features,
    pack_hen_public_physical_feature,
    _search_objective_value,
    _structural_infeasibility_score,
    _structure_diagnostics,
    _valid_hen_solve_context,
)

from .strategy import (
    _set_current_repair_name,
    compile_hen_strategy,
)

from .evaluation import (
    _evaluation_counter,
    _evaluation_health,
    _record_counter,
    _solver_context_enabled,
    evaluate_filtered_candidate_state,
)

from .initial import (
    _default_destroy_sizes,
    _external_initial_state,
    _external_initial_physical_snapshot,
    _seed_initial_state,
)

from .repairs import (
    _destroy_local_score_block_with_context,
    _destroy_macro_motif_v24_with_context,
    _evaluate_joint_candidate_pool,
    build_hen_repair_candidates,
)
from .bundle_scoring import score_neighbor_bundle


def _build_hen_operator_aos(
    destroy_sizes: Sequence[int],
    repair_names: Sequence[str],
) -> tuple[OperatorPairAOS, str]:
    """Create the HEN operator-pair portfolio, optionally with scoped sizes."""
    policy = os.environ.get("LELMIN_HEN_AOS_PAIR_POLICY", "cartesian").strip().lower()
    sizes = tuple(dict.fromkeys(max(1, int(value)) for value in destroy_sizes))
    names = tuple(dict.fromkeys(str(value) for value in repair_names))
    if policy == "hybrid_polish":
        macro_sizes = {2, 3, 5, 8, 13}
        pairs = []
        for name in names:
            if name == "conditional_reroute":
                pairs.extend((size, name) for size in sizes if size <= 5)
            elif name in {"coupled_reroute", "topology_stage"}:
                macro_max = max(1, int(os.environ.get("LELMIN_HEN_HYBRID_MACRO_MAX_SIZE", "2")))
                pairs.extend((size, name) for size in sizes if size <= macro_max)
            elif name == "split_merge":
                pairs.extend((size, name) for size in sizes if size in macro_sizes)
            else:
                pairs.extend((size, name) for size in sizes)
    else:
        policy = "cartesian"
        pairs = [(size, name) for size in sizes for name in names]
    if not pairs:
        pairs = [(size, name) for size in sizes for name in names]
    if os.environ.get("LELMIN_HEN_EFFECTIVE_SIZES", "0") == "1":
        # AOS must choose genuinely different neighborhood sizes, not aliases
        # silently clamped or replaced downstream.
        effective_pairs = []
        for size, name in pairs:
            if name == "utility_process_chain":
                size = 2
            elif name == "split_merge":
                size = max(2, min(8, size))
            else:
                size = max(1, min(2, size))
            effective_pairs.append((size, name))
        pairs = list(dict.fromkeys(effective_pairs))
    try:
        mu = float(os.environ.get("LELMIN_HEN_AOS_MU", "0.2"))
    except Exception:
        mu = 0.2
    try:
        epsilon = float(os.environ.get("LELMIN_HEN_AOS_EPSILON", "0.05"))
    except Exception:
        epsilon = 0.05
    aos_type = (
        PhaseOperatorAOS if os.environ.get("LELMIN_HEN_AOS_STAGE_POLICY") == "contextual"
        else OperatorPairAOS
    )
    return (
        aos_type(
            pairs,
            mu=max(0.0, min(1.0, mu)),
            epsilon=max(0.0, min(1.0, epsilon)),
        ),
        policy,
    )


def _aos_family_warmup_pair(
    aos: OperatorPairAOS,
    repair_names: Sequence[str],
    eligible_pairs: Sequence[tuple[int, str]] | None = None,
) -> tuple[int, str] | None:
    """Select one representative pair from each untried repair family."""
    enabled = os.environ.get("LELMIN_HEN_AOS_FAMILY_WARMUP", "0").strip().lower()
    if enabled not in {"1", "true", "yes", "on"}:
        return None
    preferred_k = {
        "conditional_reroute": 2,
        "split_merge": 5,
        "coupled_reroute": 1,
        "topology_stage": 1,
    }
    allowed = None if eligible_pairs is None else set(eligible_pairs)
    for repair_name in repair_names:
        family = [
            pair
            for pair in aos.pairs
            if pair[1] == str(repair_name) and (allowed is None or pair in allowed)
        ]
        if not family or any(int(aos.counts.get(pair, 0)) > 0 for pair in family):
            continue
        target = int(preferred_k.get(str(repair_name), family[0][0]))
        return min(family, key=lambda pair: (abs(int(pair[0]) - target), int(pair[0])))
    return None


def _coupled_reroute_allowed(
    eval_counters: dict[str, int],
    step: int,
    stagnation_steps: int,
    exploration_history: dict[str, Any],
) -> bool:
    """Gate coupled reroutes using their observed NLP feasibility."""
    enabled = os.environ.get(
        "LELMIN_HEN_COUPLED_REROUTE_POLISH_ONLY", "0"
    ).strip().lower()
    if enabled not in {"1", "true", "yes", "on"}:
        return True
    min_step = max(
        0, int(os.environ.get("LELMIN_HEN_COUPLED_REROUTE_MIN_STEP", "2"))
    )
    min_stagnation = max(
        0,
        int(os.environ.get("LELMIN_HEN_COUPLED_REROUTE_MIN_STAGNATION", "2")),
    )
    if int(step) < min_step or int(stagnation_steps) < min_stagnation:
        return False
    evaluated = max(0, int(eval_counters.get("repair_family_chain_reroute_evaluated", 0)))
    feasible = max(0, int(eval_counters.get("repair_family_chain_reroute_feasible", 0)))
    min_observations = max(
        1,
        int(os.environ.get("LELMIN_HEN_COUPLED_REROUTE_MIN_OBSERVATIONS", "12")),
    )
    if evaluated < min_observations:
        return True
    min_rate = max(
        0.0,
        min(
            1.0,
            float(
                os.environ.get(
                    "LELMIN_HEN_COUPLED_REROUTE_MIN_FEASIBILITY", "0.12"
                )
            ),
        ),
    )
    if float(feasible) / float(max(1, evaluated)) >= min_rate:
        return True
    retry_steps = max(
        1, int(os.environ.get("LELMIN_HEN_COUPLED_REROUTE_RETRY_STEPS", "20"))
    )
    last_attempt = int(
        exploration_history.get("_coupled_reroute_last_attempt_step", -retry_steps)
    )
    return int(step) - last_attempt >= retry_steps


def run_hen_case(
    case: str,
    code_str: str | None = None,
    nt: int = 1000,
    seed: int | None = None,
    destroy_sizes: Sequence[int] | None = None,
    t0: float | None = None,
    alpha_cool: float | None = None,
    sigma_global: float = 8.0,
    sigma_local: float = 3.0,
    sigma_accept: float = 1.0,
    time_limit_s: float | None = None,
    checkpoint_path: str | Path | None = None,
    checkpoint_interval_s: float = 300.0,
    seed_eval_trials: int = 200,
    state_time_limit_s: float | None = None,
    initial_state_method: str = "constructive",
    initial_state_path: str | Path | None = None,
    move_trace_path: str | Path | None = None,
    move_trace_every: int = 1,
) -> HENCaseResult:
    effective_repair_names = configured_repairs(os.environ)
    if t0 is None:
        t0 = float(os.environ.get("LELMIN_HEN_SA_T0", "1000.0"))
    if alpha_cool is None:
        alpha_cool = float(os.environ.get("LELMIN_HEN_SA_ALPHA", "0.995"))
    if seed is None:
        seed = secrets.randbits(63)
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(int(seed))
    except Exception:
        pass
    started_at = time.time()
    last_checkpoint_at = started_at
    data, match_set = get_hen_interface(case)
    profile = build_hen_profile(data, match_set)
    effective_destroy_sizes = tuple(int(k) for k in (destroy_sizes or _default_destroy_sizes(case, match_set)))
    strategy_program = compile_hen_strategy(code_str)
    configured_strategy = strategy_program
    uniform_strategy = exploration_program(configured_strategy)
    scorer_exploration_probability = max(0.0, min(1.0, float(
        os.environ.get("LELMIN_HEN_SCORER_EXPLORATION_PROB", "0")
    )))
    _set_current_repair_name("")
    score_fn = strategy_program.score_fn
    aos, aos_pair_policy = _build_hen_operator_aos(effective_destroy_sizes, effective_repair_names)
    cache: dict[tuple[int, ...], Optional[float]] = {}
    solve_context_cache: dict[tuple[int, ...], dict[str, Any]] = {}
    trace = IterationTrace()
    exploration_history: dict[str, Any] = {}
    trajectory_history: list[dict[str, Any]] = []
    restart_counter = {"count": 0, "threshold": 50}
    eval_counters = _evaluation_counter()
    external_snapshot_status = "not_requested"

    if initial_state_path is not None:
        current = _external_initial_state(initial_state_path, case, match_set)
        effective_initial_state_method = "external"
        external_snapshot_status = "state_only"
    else:
        current = _seed_initial_state(
            case,
            data,
            match_set,
            max_eval_trials=seed_eval_trials,
            state_time_limit_s=state_time_limit_s,
            eval_counters=eval_counters,
            strategy=None,  # shared initialization must not depend on the candidate scorer
            initial_state_method=initial_state_method,
        )
        effective_initial_state_method = initial_state_method
    utility_mode = (
        effective_initial_state_method.replace("-", "_").lower()
        in {"utility_only", "utility_bad", "bad_utility"}
        and os.environ.get("LELMIN_HEN_UTILITY_BOOTSTRAP", "0").strip().lower()
        in {"1", "true", "yes", "on"}
    )
    try:
        utility_bootstrap_steps = max(0, int(os.environ.get("LELMIN_HEN_UTILITY_BOOTSTRAP_STEPS", "2")))
    except ValueError:
        utility_bootstrap_steps = 2
    try:
        utility_repeat_after = max(1, int(os.environ.get("LELMIN_HEN_UTILITY_REPEAT_AFTER", "8")))
    except ValueError:
        utility_repeat_after = 8
    try:
        utility_uphill_limit = max(0.0, float(os.environ.get("LELMIN_HEN_UTILITY_UPHILL_LIMIT", "0.03")))
    except ValueError:
        utility_uphill_limit = 0.03
    try:
        utility_accept_temperature = max(1e-6, float(os.environ.get("LELMIN_HEN_UTILITY_ACCEPT_TEMPERATURE", "0.01")))
    except ValueError:
        utility_accept_temperature = 0.01
    try:
        initial_state_time_limit_s = float(
            os.environ.get(
                "LELMIN_HEN_INITIAL_STATE_TIME_LIMIT",
                str(state_time_limit_s or 0.0),
            )
        )
    except ValueError:
        initial_state_time_limit_s = float(state_time_limit_s or 0.0)
    if initial_state_time_limit_s <= 0.0:
        initial_state_time_limit_s = state_time_limit_s
    current_val = None
    cache_hit = False
    repeated = False
    if initial_state_path is not None:
        snapshot = _external_initial_physical_snapshot(
            initial_state_path,
            case,
            current,
        )
        if snapshot is not None:
            strict = verify_fixed_solution(
                case,
                state=match_set.expand_state(current),
                q=snapshot.get("q"),
                exchangers=snapshot.get("exchangers"),
                recorded_stream_temp=snapshot.get(
                    "stream_temp",
                    snapshot.get("stream_temperatures"),
                ),
            )
            canonical = strict.get("canonical_state_vector")
            if (
                strict.get("feasible")
                and strict.get("tac") is not None
                and isinstance(canonical, list)
                and state_key(canonical) == state_key(match_set.expand_state(current))
            ):
                current_val = float(strict["tac"])
                cache[state_key(current)] = current_val
                _record_counter(eval_counters, "states_solved")
                _record_counter(eval_counters, "states_feasible")
                _record_counter(eval_counters, "solver_external_strict_snapshot")
                solve_context_cache[state_key(current)] = _build_hen_solve_context(
                    data, current, match_set, strict
                )
                external_snapshot_status = "strict_verified"
            else:
                external_snapshot_status = "strict_rejected"
    if current_val is None:
        current_val, cache_hit, repeated, current = evaluate_filtered_candidate_state(
            case,
            match_set,
            current,
            cache,
            state_time_limit_s=initial_state_time_limit_s,
            eval_counters=eval_counters,
            solve_context_cache=solve_context_cache,
        )
    best = current.copy()
    best_val = current_val
    init_val = current_val
    initial_state = current.copy()
    current_infeasibility_score = (
        None
        if current_val is not None
        else 1_000_000.0 + _structural_infeasibility_score(data, current, match_set)
    )
    current_search_value = _search_objective_value(current_val, current_infeasibility_score)
    best_search_value = current_search_value
    best_infeasibility_score = current_infeasibility_score
    best_strict_verification: dict[str, Any] | None = None
    elite_archive: dict[tuple[int, ...], dict[str, Any]] = {}
    bridge_archive_enabled = os.environ.get(
        "LELMIN_HEN_BRIDGE_ARCHIVE", "0"
    ).strip().lower() in {"1", "true", "yes", "on"}
    bridge_allow_stage = os.environ.get(
        "LELMIN_HEN_BRIDGE_ALLOW_STAGE", "0"
    ).strip().lower() in {"1", "true", "yes", "on"}
    try:
        bridge_archive_capacity = max(
            4, int(os.environ.get("LELMIN_HEN_BRIDGE_CAPACITY", "96"))
        )
    except ValueError:
        bridge_archive_capacity = 96
    try:
        bridge_max_penalty = max(
            0.0, float(os.environ.get("LELMIN_HEN_BRIDGE_MAX_PENALTY", "0.12"))
        )
    except ValueError:
        bridge_max_penalty = 0.12
    bridge_archive: dict[tuple[int, ...], dict[str, Any]] = {}
    bridge_archive_sequence = 0

    def snapshot_witness(local, fallback):
        context = solve_context_cache.get(state_key(local)) or fallback or {}
        exchangers = context.get("exchangers")
        if not exchangers:
            return None
        return verify_fixed_solution(case, state=match_set.expand_state(local),
                                     exchangers=exchangers, emat_tol=1e-7)

    def archive_key(local):
        if os.environ.get("LELMIN_HEN_PHYSICAL_ARCHIVE", "0") == "1":
            return physical_order_key(local, match_set.matches)
        return state_key(local)

    def add_to_elite_archive(local: Sequence[int], tac: float | None, step: int) -> None:
        if tac is None or not math.isfinite(float(tac)):
            return
        key = archive_key(local)
        previous = elite_archive.get(key)
        if previous is None or float(tac) < float(previous["tac"]):
            elite_archive[key] = {
                "state": [int(value) for value in local],
                "tac": float(tac),
                "step": int(step),
            }
            _record_counter(eval_counters, "archive_candidates_added")
        if len(elite_archive) > 12:
            keep = sorted(elite_archive.items(), key=lambda item: float(item[1]["tac"]))[:12]
            elite_archive.clear()
            elite_archive.update(keep)

    def add_to_bridge_archive(
        local: Sequence[int],
        tac: float | None,
        step: int,
        transition: dict[str, Any] | None,
        family: str | None,
        source_tac: float | None,
        parent_sequence: int | None,
        selection_priority: int,
    ) -> None:
        nonlocal bridge_archive_sequence
        if (
            not bridge_archive_enabled
            or tac is None
            or best_val is None
            or not math.isfinite(float(tac))
        ):
            return
        tolerance = max(1.0, 1e-6 * abs(float(best_val)))
        penalty = (float(tac) - float(best_val)) / max(1.0, abs(float(best_val)))
        if float(tac) <= float(best_val) + tolerance or penalty > bridge_max_penalty:
            return
        key = state_key(local)
        if len(key) != len(match_set.matches):
            return
        physical_transition = transition if isinstance(transition, dict) else {}
        topology_signature = (
            tuple(
                sorted(
                    int(index)
                    for index in physical_transition.get("removed_edges", [])
                )
            ),
            tuple(
                sorted(
                    int(index)
                    for index in physical_transition.get("added_edges", [])
                )
            ),
        )
        stage_changed_edges = tuple(
            sorted(
                int(index)
                for index in physical_transition.get("stage_changed_edges", [])
            )
        )
        stage_only = not topology_signature[0] and not topology_signature[1]
        if stage_only and (not bridge_allow_stage or not stage_changed_edges):
            return
        previous = bridge_archive.get(key)
        if previous is not None:
            if float(tac) < float(previous["tac"]):
                previous["tac"] = float(tac)
                previous["penalty"] = float(penalty)
                previous["step"] = int(step)
            return
        bridge_archive_sequence += 1
        bridge_archive[key] = {
            "state": [int(value) for value in local],
            "tac": float(tac),
            "source_tac": None if source_tac is None else float(source_tac),
            "penalty": float(penalty),
            "step": int(step),
            "family": str(family or "other"),
            "topology_signature": [
                list(topology_signature[0]),
                list(topology_signature[1]),
            ],
            "stage_changed_edges": list(stage_changed_edges),
            "stage_only": bool(stage_only),
            "uses": 0,
            "sequence": int(bridge_archive_sequence),
            "parent_sequence": parent_sequence,
            "selection_priority": int(selection_priority),
            "topology_imbalance": abs(
                len(topology_signature[1]) - len(topology_signature[0])
            ),
        }
        _record_counter(eval_counters, "bridge_archive_candidates_added")
        if len(bridge_archive) > bridge_archive_capacity:
            evict_key, _ = max(
                bridge_archive.items(),
                key=lambda item: (
                    int(item[1].get("uses", 0)),
                    -int(item[1].get("sequence", 0)),
                    float(item[1]["tac"]),
                ),
            )
            del bridge_archive[evict_key]
            _record_counter(eval_counters, "bridge_archive_candidates_evicted")

    add_to_elite_archive(current, current_val, -1)
    qs_summary = {
        "count": float(len(match_set.qs)),
        "min": min(match_set.qs) if match_set.qs else 0.0,
        "max": max(match_set.qs) if match_set.qs else 0.0,
        "mean": mean(match_set.qs) if match_set.qs else 0.0,
    }
    checkpoint = Path(checkpoint_path) if checkpoint_path else None
    if checkpoint is not None:
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
    move_trace = Path(move_trace_path) if move_trace_path else None
    move_trace_handle = None
    if move_trace is not None:
        move_trace.parent.mkdir(parents=True, exist_ok=True)
        move_trace_handle = move_trace.open("w", encoding="utf-8")

    def operator_weights() -> dict[str, float]:
        return {f"K{k}:{r}": w for (k, r), w in aos.weights.items()}

    def operator_counts() -> dict[str, int]:
        return {f"K{k}:{r}": int(count) for (k, r), count in aos.counts.items()}

    def solve_context_summary(local: Sequence[int]) -> dict[str, Any] | None:
        context = _valid_hen_solve_context(
            solve_context_cache.get(state_key(local)),
            local,
            len(match_set.matches),
        )
        if context is None:
            return None
        return {
            "solver": context.get("solver"),
            "detail_edge_count": int(context.get("detail_edge_count", 0)),
            "total_process_q": float(context.get("total_process_q", 0.0)),
            "total_utility_q": float(context.get("total_utility_q", 0.0)),
            "total_area": float(context.get("total_area", 0.0)),
            "active_count": int(context.get("active_count", 0)),
            "fixed_cost_pressure": float(context.get("fixed_cost_pressure", 0.0)),
        }

    feedback = SearchFeedback(nt, time_limit_s, fingerprint({
        "initialization": effective_initial_state_method,
        "destroy_sizes": list(effective_destroy_sizes),
        "repairs": list(effective_repair_names),
        "environment": {k:v for k,v in os.environ.items() if k.startswith("LELMIN_HEN_")},
    }))

    def fitness_so_far() -> float:
        if init_val is None or best_val is None:
            return 0.0
        # Checkpoints use the same dimensionless relative-improvement
        # fitness as the final HENCaseResult and evolutionary selection.
        return float(relative_improvement(init_val, best_val))

    def write_checkpoint(iterations_done: int, stop_reason: str) -> None:
        if checkpoint is None:
            return
        segment_length = max(1, max(1, iterations_done) // 10)
        payload = {
            "case": case,
            "seed": int(seed),
            "init_tac": init_val,
            "best_tac": best_val,
            "best_state": best,
            "best_strict_verification": (
                best_strict_verification or snapshot_witness(best, None)
                if best_val is not None else None
            ),
            "iterations": int(iterations_done),
            "iteration_limit": int(nt),
            "elapsed_s": time.time() - started_at,
            "stop_reason": stop_reason,
            "fitness": fitness_so_far(),
            "iterative_information": summarize_trace(trace, segment_length=segment_length).as_dict(),
            "problem_profile": profile.as_dict(),
            "operator_weights": operator_weights(),
            "qs_summary": qs_summary,
            "evaluation_summary": {
                "search_feedback": feedback.summary(),
                **{k: float(v) for k, v in eval_counters.items()},
                "health": _evaluation_health(eval_counters, iterations_done),
                "state_time_limit_s": float(state_time_limit_s or 0.0),
                "initial_state_time_limit_s": float(
                    initial_state_time_limit_s or 0.0
                ),
                "initial_state_method": effective_initial_state_method,
                "initial_state_path": str(initial_state_path or ""),
                "external_snapshot_status": external_snapshot_status,
                "destroy_sizes": list(effective_destroy_sizes),
                "repair_names": list(effective_repair_names),
                "aos_pair_policy": aos_pair_policy,
                "aos_mu": float(aos.mu),
                "aos_epsilon": float(aos.epsilon),
                "aos_weight_floor": float(getattr(aos, "weight_floor", 0.0)),
                "utility_bootstrap": bool(utility_mode),
                "utility_bootstrap_steps": int(utility_bootstrap_steps),
                "operator_counts": operator_counts(),
                "solver_context_enabled": _solver_context_enabled(),
                "solver_context_states": int(len(solve_context_cache)),
                "current_solver_context": solve_context_summary(current),
                "current_search_value": current_search_value,
                "current_infeasibility_score": current_infeasibility_score,
                "best_search_value": best_search_value,
                "best_infeasibility_score": best_infeasibility_score,
                "elite_archive": sorted(
                    elite_archive.values(),
                    key=lambda row: float(row["tac"]),
                ),
                "bridge_archive": sorted(
                    bridge_archive.values(),
                    key=lambda row: (int(row.get("uses", 0)), int(row["sequence"])),
                ),
            },
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        tmp = checkpoint.with_suffix(checkpoint.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        tmp.replace(checkpoint)

    def write_move_trace(row: dict[str, Any]) -> None:
        if move_trace_handle is None:
            return
        move_trace_handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        if int(row.get("step", 0)) % 100 == 0:
            move_trace_handle.flush()

    add_to_elite_archive(current, current_val, -1)
    completed_iterations = 0
    stop_reason = "iteration_limit"
    last_best_step = 0
    stagnation_seconds = max(0.0, float(os.environ.get("LELMIN_HEN_STAGNATION_TIME_LIMIT", "0")))
    progress_watch = None
    if stagnation_seconds > 0.0:
        from .stagnation import IncumbentProgress
        progress_watch = IncumbentProgress(
            best_val, time.monotonic(),
            float(os.environ.get("LELMIN_HEN_STAGNATION_RELATIVE_GAIN", "0.001")),
        )
    best_centered_polish = os.environ.get(
        "LELMIN_HEN_POLISH_BEST_CENTERED", "0"
    ).strip().lower() in {"1", "true", "yes", "on"}
    try:
        bridge_interval = max(
            1, int(os.environ.get("LELMIN_HEN_BRIDGE_INTERVAL", "4"))
        )
    except ValueError:
        bridge_interval = 4
    try:
        bridge_min_stagnation = max(
            0, int(os.environ.get("LELMIN_HEN_BRIDGE_MIN_STAGNATION", "1"))
        )
    except ValueError:
        bridge_min_stagnation = 1
    bridge_reset_pending = False
    try:
        for step in range(int(nt)):
            if time_limit_s is not None:
                remaining_run_s = float(time_limit_s) - (time.time() - started_at)
                iteration_budget_s = max(2.0, min(30.0, float(state_time_limit_s or 10.0)))
                if remaining_run_s <= iteration_budget_s:
                    stop_reason = "time_limit"
                    break
            if progress_watch is not None:
                progress_now = time.monotonic()
                progress_watch.observe(best_val, progress_now)
                if progress_watch.stalled(progress_now, stagnation_seconds):
                    stop_reason = "stagnation_time_limit"
                    break
            if best_centered_polish and best_val is not None:
                current = best.copy()
                current_val = float(best_val)
                current_infeasibility_score = None
                current_search_value = _search_objective_value(current_val, None)
                _record_counter(eval_counters, "polish_best_centered_sources")
            if bridge_reset_pending and best_val is not None:
                current = best.copy()
                current_val = float(best_val)
                current_infeasibility_score = None
                current_search_value = _search_objective_value(current_val, None)
                bridge_reset_pending = False
            bridge_source_active = False
            bridge_source_sequence: int | None = None
            if (
                bridge_archive_enabled
                and bridge_archive
                and (step - last_best_step) >= bridge_min_stagnation
                and step % bridge_interval == 0
            ):
                bridge_row = min(
                    bridge_archive.values(),
                    key=lambda row: (
                        int(row.get("uses", 0)),
                        int(row.get("topology_imbalance", 0)),
                        float(row["tac"]),
                        int(row.get("selection_priority", 2)),
                        int(row.get("sequence", 0)),
                    ),
                )
                bridge_row["uses"] = int(bridge_row.get("uses", 0)) + 1
                current = [int(value) for value in bridge_row["state"]]
                current_val = float(bridge_row["tac"])
                current_infeasibility_score = None
                current_search_value = _search_objective_value(current_val, None)
                bridge_source_active = True
                bridge_source_sequence = int(bridge_row["sequence"])
                bridge_reset_pending = True
                _record_counter(eval_counters, "bridge_archive_sources_activated")
            iteration_started_at = time.time()
            best_tac_before_iteration = best_val
            exploration_history["_score_context"] = {"seed": int(seed), "step": int(step)}
            strategy_program, scorer_mode = choose_program(
                configured_strategy, uniform_strategy, scorer_exploration_probability
            )
            uniform_destroy = os.environ.get("LELMIN_HEN_UNIFORM_DESTROY", "0") == "1"
            uniform_repair = os.environ.get("LELMIN_HEN_UNIFORM_REPAIR", "0") == "1"
            score_fn = uniform_strategy.score_fn if uniform_destroy else strategy_program.score_fn
            repair_strategy = uniform_strategy if uniform_repair else strategy_program
            _record_counter(eval_counters, "scorer_mode_" + scorer_mode)
            source_state = current.copy()
            source_val = current_val
            source_search_value = current_search_value
            source_infeasibility_score = current_infeasibility_score
            current_structure = _structure_diagnostics(data, current, match_set)
            reference_status = "feasible" if current_val is not None else "infeasible"
            exploration_history["_reference"] = {
                "status": reference_status,
                "objective_type": "tac" if current_val is not None else "structural_infeasibility",
                "objective_value": current_search_value,
                "tac": current_val,
                "infeasibility_score": current_infeasibility_score,
                "structure": current_structure,
                "stagnation_steps": int(step - last_best_step),
            }
            exploration_history["_solver_context"] = solve_context_cache.get(state_key(current))
            stagnation_steps = int(step - last_best_step)
            if hasattr(aos, "set_context"):
                aos.set_context(exploration_history.get("_solver_context"))
            stage_policy = os.environ.get("LELMIN_HEN_AOS_STAGE_POLICY", "").strip().lower()
            eligible_pairs = None
            if stage_policy == "transition_polish":
                conditional_pairs = [
                    pair for pair in aos.pairs if pair[1] == "conditional_reroute"
                ]
                conditional_calls = max(
                    0,
                    int(
                        eval_counters.get(
                            "repair_conditional_reroute_pool_calls", 0
                        )
                    ),
                )
                conditional_fallbacks = max(
                    0,
                    int(
                        eval_counters.get(
                            "repair_conditional_reroute_source_fallbacks", 0
                        )
                    ),
                )
                conditional_healthy = (
                    conditional_calls < 3
                    or conditional_fallbacks / max(1, conditional_calls) < 1.0 / 3.0
                )
                if conditional_pairs and conditional_healthy and step % 8 == 0:
                    eligible_pairs = conditional_pairs
                elif step > 0 and stagnation_steps <= 1 and random.random() < 0.55:
                    eligible_pairs = [p for p in aos.pairs if p[1] == "topology_stage"]
                elif stagnation_steps >= 4 and random.random() < 0.70:
                    topology_names = {
                        "conditional_reroute",
                        "split_merge",
                        "coupled_reroute",
                        "topology_stage",
                    }
                    if not conditional_healthy:
                        topology_names.discard("conditional_reroute")
                    eligible_pairs = [pair for pair in aos.pairs if pair[1] in topology_names]
                if (
                    eligible_pairs is None
                    and conditional_pairs
                    and not conditional_healthy
                ):
                    eligible_pairs = [
                        pair
                        for pair in aos.pairs
                        if pair[1] != "conditional_reroute"
                    ]
            if utility_mode:
                utility_pairs = [
                    pair for pair in aos.pairs if pair[1] == "utility_process_chain"
                ]
                force_utility = bool(utility_pairs) and (
                    step < utility_bootstrap_steps
                    or (
                        stagnation_steps >= utility_repeat_after
                        and step % utility_repeat_after == 0
                    )
                )
                if force_utility:
                    eligible_pairs = utility_pairs
                    _record_counter(eval_counters, "utility_bootstrap_forced_steps")
            coupled_reroute_allowed = bridge_source_active or _coupled_reroute_allowed(
                eval_counters,
                step,
                stagnation_steps,
                exploration_history,
            )
            if not coupled_reroute_allowed:
                base_pairs = aos.pairs if eligible_pairs is None else eligible_pairs
                eligible_pairs = [
                    pair for pair in base_pairs if pair[1] != "coupled_reroute"
                ]
                _record_counter(
                    eval_counters, "repair_coupled_reroute_aos_suppressed"
                )
            bridge_pairs = [
                pair for pair in aos.pairs if pair[1] == "coupled_reroute"
            ]
            if bridge_source_active and bridge_pairs:
                pair = aos.select(bridge_pairs)
            else:
                warmup_pair = _aos_family_warmup_pair(
                    aos,
                    effective_repair_names,
                    eligible_pairs=eligible_pairs,
                )
                pair = (
                    aos.select([warmup_pair])
                    if warmup_pair is not None
                    else aos.select(eligible_pairs)
                )
            k, repair_name = pair
            coupled_reroute_source_mode = "current"
            repair_source_mode = "current"
            if repair_name == "coupled_reroute":
                exploration_history["_coupled_reroute_last_attempt_step"] = int(step)
                source_policy = os.environ.get(
                    "LELMIN_HEN_COUPLED_REROUTE_SOURCE", "incumbent"
                ).strip().lower()
                if bridge_source_active:
                    repair_source_mode = "bridge_archive"
                    _record_counter(
                        eval_counters, f"repair_{repair_name}_bridge_sources"
                    )
                elif source_policy not in {"current", "accepted"} and best_val is not None:
                    current = best.copy()
                    current_val = float(best_val)
                    current_infeasibility_score = None
                    current_search_value = _search_objective_value(current_val, None)
                    source_state = current.copy()
                    source_val = current_val
                    source_search_value = current_search_value
                    source_infeasibility_score = None
                    repair_source_mode = "incumbent"
                    exploration_history["_solver_context"] = solve_context_cache.get(
                        state_key(current)
                    )
                    exploration_history["_reference"] = {
                        "status": "feasible",
                        "objective_type": "tac",
                        "objective_value": current_search_value,
                        "tac": current_val,
                        "infeasibility_score": None,
                        "structure": _structure_diagnostics(data, current, match_set),
                        "stagnation_steps": int(stagnation_steps),
                    }
                    _record_counter(
                        eval_counters, f"repair_{repair_name}_incumbent_sources"
                    )
                coupled_reroute_source_mode = repair_source_mode
            _set_current_repair_name(repair_name)
            exploration_history["_current_repair_name"] = repair_name
            effective_size_mode = os.environ.get("LELMIN_HEN_EFFECTIVE_SIZES", "0") == "1"
            if repair_name in {"topology_stage", "coupled_reroute"} or (
                effective_size_mode and repair_name == "conditional_reroute"
            ):
                destroyed, destroy_context = _destroy_local_score_block_with_context(
                    score_fn,
                    data,
                    current,
                    match_set,
                    k,
                    exploration_history,
                    restart_counter,
                )
            else:
                macro_k = int(k) if effective_size_mode else 2 + (step % 4)
                destroyed, destroy_context = _destroy_macro_motif_v24_with_context(
                    score_fn,
                    data,
                    current,
                    match_set,
                    macro_k,
                    exploration_history,
                    restart_counter,
                )

            config_prefix = repair_name.upper()
            default_pool_limit = {
                "conditional_reroute": 220,
                "split_merge": 220,
                "coupled_reroute": 3000,
                "topology_stage": 600,
                "utility_process_chain": 180,
            }[repair_name]
            default_pool_evals = {
                "conditional_reroute": 10,
                "split_merge": 10,
                "coupled_reroute": 16,
                "topology_stage": 12,
                "utility_process_chain": 12,
            }[repair_name]
            try:
                pool_limit = int(
                    os.environ.get(
                        f"LELMIN_HEN_{config_prefix}_POOL",
                        str(default_pool_limit),
                    )
                )
            except ValueError:
                pool_limit = default_pool_limit
            try:
                pool_evals = int(
                    os.environ.get(
                        f"LELMIN_HEN_{config_prefix}_EVALS",
                        str(default_pool_evals),
                    )
                )
            except ValueError:
                pool_evals = default_pool_evals
            default_pool_cap = 6000 if repair_name in {
                "coupled_reroute",
                "topology_stage",
                "utility_process_chain",
            } else 400
            try:
                pool_cap = max(
                    24,
                    min(
                        12000,
                        int(
                            os.environ.get(
                                f"LELMIN_HEN_{config_prefix}_POOL_CAP",
                                str(default_pool_cap),
                            )
                        ),
                    ),
                )
            except ValueError:
                pool_cap = default_pool_cap

            candidate_rows = build_hen_repair_candidates(
                repair_name,
                case,
                data,
                destroyed,
                match_set,
                strategy=repair_strategy,
                destroy_context=destroy_context,
                exploration_history=exploration_history,
                restart_counter=restart_counter,
                limit=max(24, min(pool_cap, pool_limit)),
            )
            rank_physics = None
            if (
                os.environ.get("LELMIN_HEN_BUNDLE_SCORING", "0") == "1"
                and candidate_rows
            ):
                # Experimental one-call bundle path.  The existing generator
                # has already produced the discrete repair pool, so the bundle
                # scorer can rank the destroy--repair pairs before NLP calls.
                bundle = {
                    "matches": match_set.matches,
                    "qs": match_set.qs,
                    "destroy_actions": [
                        {
                            "id": 0,
                            "dropped": list(destroy_context.get("dropped", [])),
                        }
                    ],
                    "repair_actions": [
                        {
                            "destroy_id": 0,
                            "state": list(row.get("state", [])),
                            "features": dict(row.get("_si_g_cached_features", {})),
                        }
                        for row in candidate_rows
                    ],
                }
                rank_physics = pack_hen_public_physical_feature(
                    build_hen_public_edge_features(
                        data,
                        source_state,
                        match_set,
                        solver_context=exploration_history.get("_solver_context"),
                    ),
                    destroy_context=destroy_context,
                )
                bundle_result = score_neighbor_bundle(
                    repair_strategy.score_fn,
                    data,
                    source_state,
                    bundle,
                    base=0.0,
                    physical_feature=rank_physics,
                    solver_context=exploration_history.get("_solver_context"),
                    source_state=source_state,
                    exploration_history=exploration_history,
                    restart_counter=restart_counter,
                )
                ranked_indices = [
                    int(row["repair_index"])
                    for row in bundle_result.get("joint_scores", [])
                    if 0 <= int(row["repair_index"]) < len(candidate_rows)
                ]
                if ranked_indices:
                    used = set(ranked_indices)
                    candidate_rows = [
                        candidate_rows[index] for index in ranked_indices
                    ] + [
                        row for index, row in enumerate(candidate_rows)
                        if index not in used
                    ]
                destroy_context["neighbor_score_bundle"] = bundle_result
                _record_counter(eval_counters, "neighbor_score_bundle_calls")
            candidate, pool_payload = _evaluate_joint_candidate_pool(
                case,
                data,
                match_set,
                source_state,
                candidate_rows,
                cache,
                eval_counters,
                state_time_limit_s,
                max_evals=max(1, min(32, pool_evals)),
                deadline=(started_at + float(time_limit_s)) if time_limit_s is not None else None,
                solve_context_cache=solve_context_cache,
                repair_name=repair_name,
                score_fn=repair_strategy.score_fn,
                physical_feature=rank_physics,
            )
            pool_payload["meta"]["mode"] = f"joint_candidate_pool_{repair_name}"
            for outcome in pool_payload["meta"].get("outcomes", []):
                if not outcome.get("feasible") or outcome.get("tac") is None:
                    continue
                outcome_state = outcome.get("state_key")
                if not isinstance(outcome_state, list):
                    continue
                add_to_bridge_archive(
                    outcome_state,
                    float(outcome["tac"]),
                    step,
                    outcome.get("physical_transition"),
                    outcome.get("family"),
                    outcome.get("source_tac"),
                    bridge_source_sequence,
                    (
                        0
                        if outcome.get("unified_action_stratified_selected")
                        else 1
                        if outcome.get("unified_action_selected")
                        else 2
                    ),
                )
            _record_counter(eval_counters, f"repair_{repair_name}_pool_calls")
            if pool_payload["meta"].get("selected_label") == "source_fallback":
                _record_counter(eval_counters, f"repair_{repair_name}_source_fallbacks")
            destroy_context["joint_repair_meta"] = pool_payload["meta"]
            destroy_context[f"{repair_name}_repair_meta"] = pool_payload["meta"]
            destroy_context["repair_evaluated"] = pool_payload["repair_evaluated"]
            candidate_key = state_key(candidate)
            candidate_strict_record: dict[str, Any] | None = None
            for outcome in pool_payload["meta"].get("outcomes", []):
                if outcome.get("selected"):
                    strict_outcome = outcome.get("strict_record")
                    if isinstance(strict_outcome, dict):
                        candidate_strict_record = strict_outcome
                    break
            repair_eval = destroy_context.get("repair_evaluated") if isinstance(destroy_context, dict) else None
            repair_candidate_label = (
                str(repair_eval.get("label"))
                if isinstance(repair_eval, dict) and repair_eval.get("label") is not None
                else None
            )
            if (
                isinstance(repair_eval, dict)
                and tuple(int(v) for v in repair_eval.get("state_key", [])) == candidate_key
            ):
                repeated = bool(repair_eval.get("repeated", False))
                cache_hit = bool(repair_eval.get("cache_hit", False))
                cand_val = (
                    float(repair_eval["tac"])
                    if repair_eval.get("feasible") and repair_eval.get("tac") is not None
                    else None
                )
                if cand_val is not None:
                    cache[candidate_key] = cand_val
            else:
                cand_val, cache_hit, repeated, candidate = evaluate_filtered_candidate_state(
                    case,
                    match_set,
                    candidate,
                    cache,
                    state_time_limit_s=state_time_limit_s,
                    eval_counters=eval_counters,
                    solve_context_cache=solve_context_cache,
                )
            candidate_attempts = max(
                1,
                int(destroy_context.get("joint_repair_meta", {}).get("evaluated", 1)),
            )
            cand_infeasibility_score: float | None = None
            if cand_val is None:
                cand_infeasibility_score = 1_000_000.0 + _structural_infeasibility_score(
                    data,
                    candidate,
                    match_set,
                )
            if cand_val is None:
                _record_counter(eval_counters, "infeasible_candidates_scored")
            else:
                add_to_elite_archive(candidate, cand_val, step)
            cand_search_value = _search_objective_value(cand_val, cand_infeasibility_score)
            temperature = update_temperature(t0, alpha_cool, step)
            relative_acceptance = os.environ.get("LELMIN_HEN_RELATIVE_SA", "0") == "1"
            if relative_acceptance:
                progress = (
                    (time.time() - started_at) / max(float(time_limit_s), 1e-9)
                    if time_limit_s is not None else step / max(int(nt), 1)
                )
                accepted, delta, relative_temperature = relative_sa_accept(
                    current_val, cand_val, progress,
                    start_temperature=float(os.environ.get("LELMIN_HEN_RELATIVE_SA_START", "0.02")),
                    end_temperature=float(os.environ.get("LELMIN_HEN_RELATIVE_SA_END", "0.0002")),
                    uphill_limit=float(os.environ.get("LELMIN_HEN_RELATIVE_SA_CAP", "0.05")),
                )
                temperature = relative_temperature * max(abs(current_val or 0.0), 1e-12)
                _record_counter(eval_counters, "relative_sa_decisions")
                if accepted and delta > 0:
                    _record_counter(eval_counters, "relative_sa_uphill_accepted")
            else:
                accepted, delta = sa_accept(current_search_value, cand_search_value, temperature)
            if (
                utility_mode
                and step < utility_bootstrap_steps
                and cand_val is not None
                and current_val is not None
                and float(cand_val) > float(current_val) + 1e-9
            ):
                # Utility-only starts can require a short, controlled valley
                # crossing before process matches reduce utility duty.
                relative_delta = (float(cand_val) - float(current_val)) / max(
                    abs(float(current_val)), 1.0
                )
                accepted = False
                if relative_delta <= utility_uphill_limit:
                    accepted = random.random() < math.exp(
                        -relative_delta / utility_accept_temperature
                    )
                    _record_counter(eval_counters, "utility_bootstrap_uphill_considered")
                    if accepted:
                        _record_counter(eval_counters, "utility_bootstrap_uphill_accepted")
            if repair_name == "coupled_reroute" and os.environ.get("LELMIN_HEN_COUPLED_ACCEPTANCE", "strict") == "strict":
                accepted = bool(
                    cand_val is not None
                    and best_val is not None
                    and float(cand_val) < float(best_val) - 1e-6
                )
                delta = cand_search_value - current_search_value
            if best_centered_polish:
                accepted = bool(
                    cand_val is not None
                    and best_val is not None
                    and float(cand_val) < float(best_val) - 1e-6
                )
                delta = cand_search_value - current_search_value
            infeasible_reference_bridge = False
            if cand_val is None and current_val is not None and cand_infeasibility_score is not None:
                _record_counter(eval_counters, "infeasible_reference_candidates")
                bridge_after = max(25, min(250, len(match_set.matches)))
                structural_part = max(0.0, float(cand_infeasibility_score) - 1_000_000.0)
                allow_infeasible_bridge = os.environ.get("LELMIN_HEN_ALLOW_INFEASIBLE_BRIDGE", "0").strip().lower() in {
                    "1",
                    "true",
                    "yes",
                    "on",
                }
                allow_bridge = (
                    not best_centered_polish
                    and allow_infeasible_bridge
                    and (step - last_best_step) >= bridge_after
                    and structural_part <= 25000.0
                    and random.random() < 0.12
                )
                if allow_bridge:
                    accepted = True
                    delta = cand_search_value - current_search_value
                    infeasible_reference_bridge = True
                    _record_counter(eval_counters, "infeasible_reference_accepted")
            improvement = 0.0
            search_improvement = max(0.0, current_search_value - cand_search_value)
            reward = 0.0
            if cand_val is not None and best_val is None:
                improvement = 0.0
                reward = sigma_global
                best = candidate.copy()
                best_val = cand_val
                best_search_value = cand_search_value
                best_infeasibility_score = None
                best_strict_verification = snapshot_witness(candidate, candidate_strict_record)
                last_best_step = step
            elif cand_val is not None and best_val is not None and cand_val < best_val:
                improvement = best_val - cand_val
                reward = sigma_global
                best = candidate.copy()
                best_val = cand_val
                best_search_value = cand_search_value
                best_infeasibility_score = None
                best_strict_verification = snapshot_witness(candidate, candidate_strict_record)
                last_best_step = step
            elif cand_val is not None and current_val is not None and cand_val < current_val:
                improvement = current_val - cand_val
                reward = sigma_local
            elif cand_val is None and best_val is None and cand_search_value < best_search_value:
                reward = sigma_local
                best = candidate.copy()
                best_search_value = cand_search_value
                best_infeasibility_score = cand_infeasibility_score
            elif cand_val is None and current_val is None and search_improvement > 0.0:
                reward = sigma_local
            elif accepted and cand_search_value >= current_search_value:
                reward = sigma_accept
            if cand_val is None and os.environ.get("LELMIN_HEN_ALLOW_INFEASIBLE_BRIDGE", "0") != "1":
                accepted = False
                reward = 0.0
            iteration_elapsed_s = max(1e-6, time.time() - iteration_started_at)
            time_normalized_aos = os.environ.get("LELMIN_HEN_AOS_TIME_NORMALIZED", "0").strip().lower() in {
                "1",
                "true",
                "yes",
                "on",
            }
            if time_normalized_aos:
                realized_gain = (
                    max(0.0, float(source_val) - float(cand_val))
                    if source_val is not None and cand_val is not None
                    else 0.0
                )
                if realized_gain > 0.0 and source_val is not None:
                    relative_gain_per_minute = (
                        realized_gain / max(abs(float(source_val)), 1.0)
                    ) * 60.0 / iteration_elapsed_s
                    reward = min(12.0, 1.0 + 100.0 * relative_gain_per_minute)
                elif accepted:
                    reward = min(float(reward), 1.0 / (1.0 + iteration_elapsed_s / 10.0))
                else:
                    reward = 0.0
            joint_meta = destroy_context.get("joint_repair_meta") or {}
            coupled_reroute_batch_rate = None
            if repair_name == "coupled_reroute":
                evaluated_count = int(joint_meta.get("evaluated", 0))
                feasible_count = int(joint_meta.get("feasible", 0))
                coupled_reroute_batch_rate = float(feasible_count) / float(
                    max(1, evaluated_count)
                )
                target_rate = max(
                    1e-6,
                    float(
                        os.environ.get(
                            "LELMIN_HEN_COUPLED_REROUTE_TARGET_FEASIBILITY",
                            "0.25",
                        )
                    ),
                )
                reward *= min(1.0, coupled_reroute_batch_rate / target_rate)
                if not (
                    cand_val is not None
                    and source_val is not None
                    and float(cand_val) < float(source_val) - 1e-6
                ):
                    reward = 0.0
            same_topology_improvement = (
                os.environ.get("LELMIN_HEN_CONTINUOUS_REFINEMENT", "0") == "1"
                and cand_val is not None and source_val is not None
                and float(cand_val) < float(source_val) - max(1e-6, abs(float(source_val))*1e-9)
            )
            if state_key(candidate) == state_key(source_state) and not same_topology_improvement:
                # Returning the unchanged source is not a successful move.
                reward = 0.0
                _record_counter(eval_counters, "noop_reward_suppressed")
            source_active = {i for i, value in enumerate(source_state) if int(value) > 0}
            destroyed_active = {i for i, value in enumerate(destroyed) if int(value) > 0}
            candidate_active = {i for i, value in enumerate(candidate) if int(value) > 0}
            removed_edges = sorted(source_active - candidate_active)
            added_edges = sorted(candidate_active - source_active)
            stage_changed = sorted(
                i for i in (source_active & candidate_active) if int(source_state[i]) != int(candidate[i])
            )
            feedback_row = {
                    "case": case,
                    "seed": int(seed),
                    "step": int(step),
                    "repair": repair_name,
                    "repair_variant": repair_name,
                    "scorer_mode": scorer_mode,
                    "uniform_destroy": uniform_destroy,
                    "uniform_repair": uniform_repair,
                    "k": int(k),
                    "source_tac": source_val,
                    "source_search_value": source_search_value,
                    "source_infeasibility_score": source_infeasibility_score,
                    "candidate_tac": cand_val,
                    "candidate_search_value": cand_search_value,
                    "candidate_infeasibility_score": cand_infeasibility_score,
                    "best_tac_before": best_tac_before_iteration,
                    "best_tac_after": best_val,
                    "accepted": bool(accepted),
                    "reward": float(reward),
                    "iteration_elapsed_s": float(iteration_elapsed_s),
                    "aos_time_normalized": bool(time_normalized_aos),
                    "aos_phase": getattr(aos, "phase", "shared"),
                    "coupled_reroute_allowed": bool(coupled_reroute_allowed),
                    "coupled_reroute_batch_feasibility": (
                        coupled_reroute_batch_rate
                    ),
                    "coupled_reroute_source_mode": (
                        coupled_reroute_source_mode
                    ),
                    "repair_source_mode": repair_source_mode,
                    "bridge_source_active": bool(bridge_source_active),
                    "bridge_source_sequence": bridge_source_sequence,
                    "polish_best_centered": bool(best_centered_polish),
                    "improvement": float(improvement),
                    "cache_hit": bool(cache_hit),
                    "repeated": bool(repeated),
                    "candidate_attempts": int(candidate_attempts),
                    "repair_candidate_label": repair_candidate_label,
                    "infeasible_reference_bridge": bool(infeasible_reference_bridge),
                    "source_state": source_state,
                    "destroyed_state": destroyed,
                    "candidate_state": candidate,
                    "dropped": [int(i) for i in destroy_context.get("dropped", [])],
                    "destroy_dynamic": destroy_context.get("destroy_dynamic"),
                    "destroy_repair_coupling": destroy_context.get("destroy_repair_coupling"),
                    "repair_physical_context": destroy_context.get(
                        "joint_repair_meta"
                    ),
                    "added": added_edges,
                    "removed": removed_edges,
                    "stage_changed": stage_changed,
                    "source_active": len(source_active),
                    "destroyed_active": len(destroyed_active),
                    "candidate_active": len(candidate_active),
                    "source_solver_context": solve_context_summary(source_state),
                    "candidate_solver_context": solve_context_summary(candidate),
                }
            feedback_row["observed_at_epoch"] = time.time()
            feedback.observe(feedback_row, time.time() - started_at)
            if move_trace_handle is not None and (
                max(1, int(move_trace_every)) <= 1
                or step % max(1, int(move_trace_every)) == 0
                or improvement > 0.0
                or cand_val is None
            ):
                write_move_trace(feedback_row)
            aos.update(pair, reward)
            if accepted:
                current = candidate
                current_val = cand_val
                current_infeasibility_score = cand_infeasibility_score if cand_val is None else None
                current_search_value = cand_search_value
                if cand_val is None:
                    _record_counter(eval_counters, "infeasible_candidates_accepted")
            trace.record(cand_val, best_val, accepted, improvement=improvement, cache_hit=cache_hit, repeated=repeated)
            trajectory_history.append(
                {
                    "step": step,
                    "state_key": state_key(candidate),
                    "candidate_tac": cand_val,
                    "candidate_status": "feasible" if cand_val is not None else "infeasible",
                    "candidate_objective_type": "tac" if cand_val is not None else "structural_infeasibility",
                    "candidate_infeasibility_score": cand_infeasibility_score,
                    "candidate_search_value": cand_search_value,
                    "best_tac": best_val,
                    "best_infeasibility_score": best_infeasibility_score,
                    "accepted": accepted,
                    "improvement": float(improvement),
                    "cache_hit": bool(cache_hit),
                    "repeated": bool(repeated),
                    "source_search_value": source_search_value,
                    "dropped": [int(i) for i in destroy_context.get("dropped", [])],
                    "added": added_edges,
                    "removed": removed_edges,
                    "stage_changed": stage_changed,
                    "repair": repair_name,
                    "bridge_source_active": bool(bridge_source_active),
                    "bridge_source_sequence": bridge_source_sequence,
                    "repair_candidate_label": repair_candidate_label,
                    "k": int(k),
                    "destroy_dynamic": destroy_context.get("destroy_dynamic"),
                    "destroy_repair_coupling": destroy_context.get("destroy_repair_coupling"),
                    "infeasible_reference_bridge": infeasible_reference_bridge,
                    "reference_status": reference_status,
                    "temperature": temperature,
                }
            )
            exploration_history["_recent_events"] = trajectory_history[-50:]
            if len(trajectory_history) > 200:
                trajectory_history.pop(0)
            try:
                archive_restart_after = int(os.environ.get("LELMIN_HEN_ARCHIVE_RESTART_AFTER", "12"))
            except ValueError:
                archive_restart_after = 12
            archive_restart_after = max(10, archive_restart_after)
            last_archive_restart = int(exploration_history.get("_last_archive_restart", -archive_restart_after))
            stagnated = (step - last_best_step) >= archive_restart_after
            archive_ready = len(elite_archive) >= 2 and (step - last_archive_restart) >= archive_restart_after
            low_diversity = (
                step > 0
                and step % 250 == 0
                and len({x["state_key"] for x in trajectory_history[-200:]}) < 10
            )
            if stagnated and archive_ready:
                current_key = archive_key(current)
                ranked_archive = sorted(elite_archive.values(), key=lambda row: float(row["tac"]))[:8]
                alternatives = [row for row in ranked_archive if archive_key(row["state"]) != current_key]
                if alternatives:
                    max_distance = max(
                        sum(int(a) != int(b) for a, b in zip(archive_key(current), archive_key(row["state"])))
                        for row in alternatives
                    )
                    diverse = [
                        row
                        for row in alternatives
                        if sum(int(a) != int(b) for a, b in zip(archive_key(current), archive_key(row["state"]))) >= max_distance
                    ]
                    selected_archive = min(diverse, key=lambda row: float(row["tac"]))
                    current = [int(value) for value in selected_archive["state"]]
                    current_val = float(selected_archive["tac"])
                    current_infeasibility_score = None
                    current_search_value = _search_objective_value(current_val, None)
                    exploration_history["_last_archive_restart"] = int(step)
                    restart_counter["count"] = restart_counter.get("count", 0) + 1
                    _record_counter(eval_counters, "archive_restarts")
            elif low_diversity:
                current = _seed_initial_state(
                    case,
                    data,
                    match_set,
                    max_eval_trials=seed_eval_trials,
                    state_time_limit_s=state_time_limit_s,
                    eval_counters=eval_counters,
                    strategy=strategy_program,
                    initial_state_method=initial_state_method,
                )
                current_val, _, _, current = evaluate_filtered_candidate_state(
                    case,
                    match_set,
                    current,
                    cache,
                    state_time_limit_s=state_time_limit_s,
                    eval_counters=eval_counters,
                    solve_context_cache=solve_context_cache,
                )
                current_infeasibility_score = (
                    None
                    if current_val is not None
                    else 1_000_000.0 + _structural_infeasibility_score(data, current, match_set)
                )
                current_search_value = _search_objective_value(current_val, current_infeasibility_score)
                restart_counter["count"] = restart_counter.get("count", 0) + 1
            completed_iterations = step + 1
            now = time.time()
            if checkpoint is not None and (
                improvement > 0 or now - last_checkpoint_at >= float(checkpoint_interval_s)
            ):
                write_checkpoint(completed_iterations, "running")
                last_checkpoint_at = now
    finally:
        if move_trace_handle is not None:
            move_trace_handle.flush()
            move_trace_handle.close()

    if best_val is not None:
        final_check = snapshot_witness(best, best_strict_verification)
        if not final_check or not final_check["feasible"] or not math.isclose(
            final_check["tac"], best_val, rel_tol=0., abs_tol=1e-4
        ):
            raise RuntimeError("Final network does not reproduce the reported TAC")
        best_strict_verification = final_check

    elapsed_s = time.time() - started_at
    metrics = summarize_trace(trace, segment_length=max(1, max(1, completed_iterations) // 10))
    fitness = 0.0
    if init_val is not None and best_val is not None:
        fitness = relative_improvement(init_val, best_val)
    result = HENCaseResult(
        case=case,
        seed=int(seed),
        init_tac=init_val,
        best_tac=best_val,
        best_state=best,
        iterations=int(completed_iterations),
        iteration_limit=int(nt),
        elapsed_s=elapsed_s,
        stop_reason=stop_reason,
        fitness=fitness,
        iterative_information=metrics.as_dict(),
        problem_profile=profile.as_dict(),
        operator_weights=operator_weights(),
        qs_summary=qs_summary,
        best_strict_verification=best_strict_verification,
        evaluation_summary={
            "initial_state": initial_state,
            "search_feedback": feedback.summary(),
            "stagnation_time_limit_s": stagnation_seconds,
            "meaningful_progress_updates": progress_watch.updates if progress_watch is not None else 0,
            **{k: float(v) for k, v in eval_counters.items()},
            "health": _evaluation_health(eval_counters, completed_iterations),
            "state_time_limit_s": float(state_time_limit_s or 0.0),
            "initial_state_time_limit_s": float(
                initial_state_time_limit_s or 0.0
            ),
            "initial_state_method": effective_initial_state_method,
            "initial_state_path": str(initial_state_path or ""),
            "external_snapshot_status": external_snapshot_status,
            "destroy_sizes": list(effective_destroy_sizes),
            "repair_names": list(effective_repair_names),
            "aos_pair_policy": aos_pair_policy,
            "aos_mu": float(aos.mu),
            "aos_epsilon": float(aos.epsilon),
            "aos_weight_floor": float(getattr(aos, "weight_floor", 0.0)),
            "utility_bootstrap": bool(utility_mode),
            "utility_bootstrap_steps": int(utility_bootstrap_steps),
            "operator_counts": operator_counts(),
            "solver_context_enabled": _solver_context_enabled(),
            "solver_context_states": int(len(solve_context_cache)),
            "current_solver_context": solve_context_summary(current),
            "current_search_value": current_search_value,
            "current_infeasibility_score": current_infeasibility_score,
            "best_search_value": best_search_value,
            "best_infeasibility_score": best_infeasibility_score,
            "elite_archive": sorted(
                elite_archive.values(),
                key=lambda row: float(row["tac"]),
            ),
            "bridge_archive": sorted(
                bridge_archive.values(),
                key=lambda row: (int(row.get("uses", 0)), int(row["sequence"])),
            ),
        },
    )
    write_checkpoint(completed_iterations, stop_reason)
    return result


def evaluate_hen(
    cases: Sequence[str],
    code_str: str | None = None,
    nt: int = 1000,
    seeds: Sequence[int] | None = None,
    destroy_sizes: Sequence[int] | None = None,
    time_limit_s: float | None = None,
    checkpoint_path: str | Path | None = None,
    checkpoint_interval_s: float = 300.0,
    seed_eval_trials: int = 200,
    state_time_limit_s: float | None = None,
    initial_state_method: str = "constructive",
    initial_state_path: str | Path | None = None,
    move_trace_path: str | Path | None = None,
    move_trace_every: int = 1,
) -> dict[str, Any]:
    effective_seeds = (
        tuple(int(seed) for seed in seeds)
        if seeds
        else (secrets.randbits(63),)
    )
    results = []
    n_runs = len(cases) * len(effective_seeds)
    base_checkpoint = Path(checkpoint_path) if checkpoint_path else None
    base_move_trace = Path(move_trace_path) if move_trace_path else None
    for case in cases:
        for seed in effective_seeds:
            case_checkpoint = base_checkpoint
            if base_checkpoint is not None and n_runs > 1:
                case_checkpoint = base_checkpoint.with_name(
                    f"{base_checkpoint.stem}_{case}_seed{int(seed)}{base_checkpoint.suffix}"
                )
            case_move_trace = base_move_trace
            if base_move_trace is not None and n_runs > 1:
                case_move_trace = base_move_trace.with_name(
                    f"{base_move_trace.stem}_{case}_seed{int(seed)}{base_move_trace.suffix}"
                )
            results.append(
                run_hen_case(
                    case,
                    code_str=code_str,
                    nt=nt,
                    seed=int(seed),
                    destroy_sizes=destroy_sizes,
                    time_limit_s=time_limit_s,
                    checkpoint_path=case_checkpoint,
                    checkpoint_interval_s=checkpoint_interval_s,
                    seed_eval_trials=seed_eval_trials,
                    state_time_limit_s=state_time_limit_s,
                    initial_state_method=initial_state_method,
                    initial_state_path=initial_state_path,
                    move_trace_path=case_move_trace,
                    move_trace_every=move_trace_every,
                )
            )
    case_rows = [r.__dict__ for r in results]
    fitness = mean_relative_improvement(case_rows)
    return {
        "overall": fitness,
        "fitness": fitness,
        "cases": case_rows,
    }


__all__ = (
    "_build_hen_operator_aos",
    "_aos_family_warmup_pair",
    "_coupled_reroute_allowed",
    "run_hen_case",
    "evaluate_hen",
)
