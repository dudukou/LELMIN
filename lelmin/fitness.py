"""Fitness definition used by LELMIN evolutionary selection."""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Mapping, Sequence


FITNESS_EPSILON = 1e-12


def relative_improvement(initial: Any, best: Any) -> float:
    """Return the relative objective improvement defined by manuscript Eq. (11)."""
    try:
        initial_value = float(initial)
        best_value = float(best)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(initial_value) or not math.isfinite(best_value):
        return 0.0
    return abs(initial_value - best_value) / (abs(initial_value) + FITNESS_EPSILON)


def mean_relative_improvement(
    evaluations: Sequence[Mapping[str, Any]],
) -> float:
    """Average Eq. (11) over runs per instance, then over instances."""
    by_instance: dict[str, list[float]] = defaultdict(list)
    for evaluation in evaluations:
        instance = str(evaluation.get("case", ""))
        by_instance[instance].append(
            relative_improvement(
                evaluation.get("init_tac"),
                evaluation.get("best_tac"),
            )
        )
    if not by_instance:
        return 0.0
    instance_means = [sum(values) / len(values) for values in by_instance.values()]
    return sum(instance_means) / len(instance_means)
