"""Structured prompt summaries that never discard individual or case scores."""
from collections.abc import Mapping
import json


_PROGRAM_FIELDS = ("id", "generation", "parent_id", "fitness", "status", "error")
_CASE_FIELDS = (
    "case", "seed", "initial_tac", "best_tac", "relative_improvement",
    "initial_objective", "best_objective", "fitness", "iterations", "elapsed_s",
    "stop_reason", "initialization", "comparable", "reason", "child_tac",
    "parent_tac", "tac_change_percent", "direction", "fitness_delta",
)
_BEHAVIOR_FIELDS = (
    "status", "protocol", "budget", "decision_count", "unique_actions",
    "unique_candidates", "accepted_decisions", "stage_summary",
)


def _fields(value, names):
    if not isinstance(value, Mapping):
        return {}
    return {key: value[key] for key in names if key in value}


def _scalars(value):
    if not isinstance(value, Mapping):
        return {}
    return {key: val for key, val in value.items()
            if val is None or isinstance(val, (str, int, float, bool))}


def _case_summary(row, details):
    result = _fields(row, _CASE_FIELDS)
    behavior = row.get("behavior_summary")
    if isinstance(behavior, Mapping) and "budget" in behavior:
        result["budget"] = behavior["budget"]
    if not details:
        return result
    for key in ("failure_counters", "iterative_information"):
        if key in row:
            result[key] = _scalars(row[key])
    if isinstance(row.get("behavior_summary"), Mapping):
        result["behavior_summary"] = _fields(row["behavior_summary"], _BEHAVIOR_FIELDS)
    # Paired child/ancestor comparisons contain bounded stage and decision counts,
    # not raw solver witnesses or the full iteration trace.
    for key in ("stage_comparison", "observed_decisions"):
        if key in row:
            result[key] = row[key]
    return result


def _evaluation_summary(value, details):
    if not isinstance(value, Mapping):
        return value
    result = _scalars(value)
    for key in ("cases", "runs"):
        if key in value:
            result[key] = [_case_summary(row, details) for row in value[key]
                           if isinstance(row, Mapping)]
    return result


def _program_summary(value, details):
    if not isinstance(value, Mapping):
        return value
    result = _fields(value, _PROGRAM_FIELDS)
    for key in ("cases", "runs"):
        if key in value:
            result[key] = [_case_summary(row, details) for row in value[key]
                           if isinstance(row, Mapping)]
    if "iterative_information" in value:
        result["iterative_information"] = _scalars(value["iterative_information"])
    if details and "relative_to_parent" in value:
        result["relative_to_parent"] = _evaluation_summary(value["relative_to_parent"], False)
    return result


def compact_comparison_context(context, detail_budget=30000):
    """Retain every program and every case/seed score; shrink optional detail.

    The budget governs optional evidence, never the essential score table.
    Large populations may exceed it; this is reported instead of cutting JSON
    or silently dropping later individuals, cases, or seeds.
    """
    context = context or {}

    def summarize(details):
        result = {key: context[key] for key in (
            "comparison_contract", "best_id", "worst_id", "previous_validation_error"
        ) if key in context}
        if "parent" in context:
            result["parent"] = _program_summary(context["parent"], details)
        if "peers" in context:
            result["peers"] = [_program_summary(peer, details) for peer in context["peers"]]
        result["summary_policy"] = {
            "all_individuals_and_case_seed_scores_retained": True,
            "raw_traces_and_witnesses_omitted": True,
            "case_details_retained": details,
        }
        return result

    result = summarize(True)
    if len(json.dumps(result, ensure_ascii=True, separators=(",", ":"))) > detail_budget:
        result = summarize(False)
    return result


def compact_iteration_information(information, detail_budget=24000):
    """Keep scalar iteration metrics and complete case-level outcomes as JSON."""
    information = information or {}
    result = _scalars(information)
    for key in ("measured_evaluation", "relative_to_parent"):
        if key in information:
            result[key] = _evaluation_summary(information[key], True)
    if "recent_offspring" in information:
        result["recent_offspring"] = [
            {**_scalars(item), **({"relative_to_parent": _evaluation_summary(
                item["relative_to_parent"], False)} if "relative_to_parent" in item else {})}
            for item in information["recent_offspring"] if isinstance(item, Mapping)
        ]
    if len(json.dumps(result, ensure_ascii=True, separators=(",", ":"))) > detail_budget:
        for key in ("measured_evaluation", "relative_to_parent"):
            if key in information:
                result[key] = _evaluation_summary(information[key], False)
    return result
