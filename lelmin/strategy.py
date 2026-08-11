from __future__ import annotations

import random
from typing import Iterable, Mapping


MODES = ("Self", "BestCmp", "WorstCmp")


def normalized_fitness(fitness: float, f_min: float, f_max: float, eps: float = 1e-12) -> float:
    """Normalize one individual's fitness within the current population."""
    if f_max <= f_min + eps:
        return 0.5
    value = (float(fitness) - float(f_min)) / (float(f_max) - float(f_min) + eps)
    return max(0.0, min(1.0, value))


def reflection_mode_probabilities(
    fitness: float,
    population_fitness: Iterable[float],
    p_min: float = 0.1,
    lambda_best: float = 0.5,
) -> dict[str, float]:
    """
    Article formula:
      P(Self) = p_min + (1 - p_min) * f_hat
      P(BestCmp) = (1 - P(Self)) * lambda
      P(WorstCmp) = (1 - P(Self)) * (1 - lambda)
    """
    vals = [float(v) for v in population_fitness]
    if not vals:
        vals = [float(fitness)]
    f_hat = normalized_fitness(float(fitness), min(vals), max(vals))
    p_self = p_min + (1.0 - p_min) * f_hat
    p_best = (1.0 - p_self) * lambda_best
    p_worst = (1.0 - p_self) * (1.0 - lambda_best)
    return {"Self": p_self, "BestCmp": p_best, "WorstCmp": p_worst}


def choose_reflection_mode(
    individual: Mapping[str, float],
    population: Iterable[Mapping[str, float]],
    p_min: float = 0.1,
    lambda_best: float = 0.5,
) -> str:
    fitness = float(individual.get("fitness", individual.get("objective", 0.0)))
    pop_fit = [float(x.get("fitness", x.get("objective", 0.0))) for x in population]
    probs = reflection_mode_probabilities(fitness, pop_fit, p_min=p_min, lambda_best=lambda_best)
    return random.choices(MODES, weights=[probs[m] for m in MODES], k=1)[0]
