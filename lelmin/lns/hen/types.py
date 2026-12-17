"""Internal HEN types component."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping, Optional, Sequence

from ...problems.hen.instances import example as ExampleData
from ...problems.hen.tac_model import state_template
from ...profiles import HENMatchSet, Match, build_hen_matches_and_qs


from ...scoring_interface import HEN_CALL_SIGNATURE as HEN_SIGNATURE


HEN_PUBLIC_EDGE_FEATURE_NAMES = (
    "heat_load_fraction",
    "residual_heat_fraction",
    "residual_heat_fit",
    "temperature_margin",
    "temperature_overlap",
    "thermal_capacity",
    "coverage_slack",
    "missing_coverage",
    "utility_replacement",
    "destroy_affinity",
    "stage_conflict",
    "network_utility_fraction",
    "actual_q_fraction",
    "actual_stream_load_share",
    "actual_utility_duty_fraction",
    "actual_area_share",
    "actual_area_per_heat",
    "actual_lmtd_margin",
    "low_duty_risk",
    "zero_duty_risk",
    "alternative_capacity",
    "replacement_capacity",
    "fixed_cost_pressure",
    "destroy_shared_both",
    "released_hot_fraction",
    "released_cold_fraction",
    "post_drop_hot_residual_fraction",
    "post_drop_cold_residual_fraction",
    "conditional_capacity_fit",
    "stage_conflict_fraction",
)


PUBLIC_HEN_REPAIRS = (
    "conditional_reroute",
    "split_merge",
    "coupled_reroute",
    "topology_stage",
)

HEN_REPAIR_VARIANTS = PUBLIC_HEN_REPAIRS + ("utility_process_chain",)


def configured_repairs(environment: Mapping[str, str]) -> tuple[str, ...]:
    """Validate the public HEN configuration before loading or scoring a state."""
    for key in ("LELMIN_HEN_REGION_MILP", "LELMIN_HEN_GLOBAL_BOOTSTRAP", "LELMIN_HEN_GLOBAL_RESTORATION"):
        if str(environment.get(key, "")).strip().lower() in {"1", "true", "yes", "on"}:
            raise ValueError(f"Unsupported HEN option: {key}")
    for key in ("LELMIN_HEN_SEARCH_SOLVERS", "LELMIN_HEN_SOLVER_ORDER"):
        for entry in environment.get(key, "").split(";"):
            requested = entry.split("=", 1)[-1].split(",")
            if any(name.strip() not in {"", "niso_ipopt", "ipopt"} for name in requested):
                raise ValueError(f"Unsupported solver in {key}. Use niso_ipopt.")
    raw = environment.get("LELMIN_HEN_REPAIRS", "").strip()
    names = [item.strip() for item in raw.split(",") if item.strip()] if raw else list(PUBLIC_HEN_REPAIRS)
    if not names or set(names).difference(HEN_REPAIR_VARIANTS):
        raise ValueError(
            f"Unsupported HEN repair selection {raw!r}. "
            f"Choose from {', '.join(HEN_REPAIR_VARIANTS)}."
        )
    bootstrap = str(environment.get("LELMIN_HEN_UTILITY_BOOTSTRAP", "")).strip().lower()
    if bootstrap in {"1", "true", "yes", "on"} and "utility_process_chain" not in names:
        names.append("utility_process_chain")
    return tuple(names)


HEN_ACTION_FEATURE_NAMES = (
    "remove_count",
    "add_count",
    "active_delta",
    "process_delta",
    "utility_delta",
    "source_active_fraction",
    "source_utility_fraction",
    "source_utility_heat_fraction",
    "source_log_tac",
    "source_log_area",
    "source_fixed_cost_pressure",
    "baseline_rank_fraction",
    "baseline_transition_score",
    "duty_risk_rate",
    "removed_log_q",
    "removed_log_area",
    "estimated_reroute_fraction",
    "added_process_fraction",
    "added_hot_utility_fraction",
    "added_cold_utility_fraction",
    "added_same_hot_fraction",
    "added_same_cold_fraction",
    "added_shared_removed_hot_fraction",
    "added_shared_removed_cold_fraction",
    "added_stage_conflict_fraction",
    "added_stage_margin_min",
    "added_stage_margin_mean",
    "added_stage_capacity_fraction",
    "retained_stage_change_fraction",
    "stage_shift_abs_mean",
    "stage_shift_abs_max",
    "stage_shift_direction_mean",
    "source_stage_conflict_fraction",
    "candidate_stage_conflict_fraction",
    "stage_conflict_delta",
    "candidate_stage_margin_min",
    "candidate_stage_margin_mean",
    "candidate_stage_capacity_mean_fraction",
)


FIT_FEATURE_MEAN = [
    0.25392934,
    0.46704506,
    0.82293423,
    0.08094435,
    0.09612142,
    0.48807740,
    0.42312263,
    0.55226864,
    0.08457257,
    0.09912436,
    0.66745874,
    0.69470621,
    0.55457793,
    0.20011242,
    0.68045498,
    0.09105866,
    0.06364408,
]


FIT_FEATURE_STD = [
    0.20180356,
    0.18920428,
    0.38172435,
    0.27274963,
    0.29475768,
    0.30644803,
    0.41144933,
    0.35325909,
    0.04748681,
    0.05735594,
    0.32104784,
    0.29850506,
    0.41515794,
    0.11181746,
    0.31926239,
    0.23527092,
    0.20310734,
]


FIT_RETAIN_COEF = [
    -0.28543766,
    0.05814341,
    -0.03679651,
    -0.13821495,
    -0.03152781,
    0.20816832,
    0.17883038,
    0.26123878,
    -0.01230387,
    0.18638087,
    -0.30359657,
    0.13915563,
    0.06496593,
    -0.06851390,
    0.08894990,
    0.21622046,
    3.43648037,
    0.68645926,
]


FIT_ACTIVE_TARGET_COEF = [0.48296239, 0.78176979, 0.00227479, 0.11346232, -0.36944971, 0.59533225]


@dataclass
class HENCaseResult:
    case: str
    seed: int
    init_tac: Optional[float]
    best_tac: Optional[float]
    best_state: list[int]
    iterations: int
    iteration_limit: int
    elapsed_s: float
    stop_reason: str
    fitness: float
    iterative_information: dict[str, float]
    problem_profile: dict[str, float]
    operator_weights: dict[str, float]
    qs_summary: dict[str, float]
    evaluation_summary: dict[str, Any]
    best_strict_verification: dict[str, Any] | None = None


@dataclass(frozen=True)
class HENStrategyProgram:
    score_fn: Callable
    target_active_count: Callable | None = None
    score_candidate_match: Callable | None = None
    predict_stage: Callable | None = None


def load_case_data(case: str) -> tuple[Any, ...]:
    data = ExampleData().data(case)
    if data is None:
        raise ValueError(f"Unknown HEN case: {case}")
    return data


def get_hen_interface(case: str) -> tuple[tuple[Any, ...], HENMatchSet]:
    data = load_case_data(case)
    tpl = state_template(case)
    return data, build_hen_matches_and_qs(data, tpl["columns"], int(tpl["max_stage"]))


def coverage_counts(data: tuple[Any, ...], state: Sequence[int], matches: Sequence[Match]) -> tuple[dict[str, int], dict[str, int]]:
    hot_counts = {h: 0 for h in data[0]}
    cold_counts = {c: 0 for c in data[4]}
    for flag, (h, c) in zip(state, matches):
        if int(flag) <= 0:
            continue
        if h != "HU":
            hot_counts[h] += 1
        if c != "CU":
            cold_counts[c] += 1
    return hot_counts, cold_counts


__all__ = (
    "HEN_SIGNATURE",
    "HEN_PUBLIC_EDGE_FEATURE_NAMES",
    "PUBLIC_HEN_REPAIRS",
    "HEN_REPAIR_VARIANTS",
    "HEN_ACTION_FEATURE_NAMES",
    "FIT_FEATURE_MEAN",
    "FIT_FEATURE_STD",
    "FIT_RETAIN_COEF",
    "FIT_ACTIVE_TARGET_COEF",
    "HENCaseResult",
    "HENStrategyProgram",
    "load_case_data",
    "get_hen_interface",
    "coverage_counts",
)
