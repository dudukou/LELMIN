from __future__ import annotations

import math
import os
import random
from dataclasses import dataclass
from typing import Callable, Iterable


@dataclass
class OperatorPairAOS:
    """Adaptive operator-pair selection used by the paper's destroy-repair ALNS."""

    pairs: list[tuple[int, str]]
    mu: float = 0.2
    epsilon: float = 0.05

    def __post_init__(self) -> None:
        try:
            self.weight_floor = max(0.0, float(os.environ.get("LELMIN_HEN_AOS_WEIGHT_FLOOR", "0.0")))
        except ValueError:
            self.weight_floor = 0.0
        self.weights = {pair: max(1.0, self.weight_floor) for pair in self.pairs}
        self.counts = {pair: 0 for pair in self.pairs}

    def select(self, eligible: Iterable[tuple[int, str]] | None = None) -> tuple[int, str]:
        pool = [pair for pair in (eligible if eligible is not None else self.pairs) if pair in self.weights]
        if not pool:
            pool = list(self.pairs)
        if random.random() < self.epsilon:
            pair = random.choice(pool)
        else:
            weights = [self.weights[p] for p in pool]
            pair = random.choices(pool, weights=weights, k=1)[0]
        self.counts[pair] += 1
        return pair

    def update(self, pair: tuple[int, str], reward: float) -> None:
        # A positive floor prevents an early unlucky batch from starving an
        # operator family before it has had a chance to repair the topology.
        # The reference profile uses a zero floor; a custom profile may opt in.
        target = max(self.weight_floor, max(0.0, float(reward)))
        self.weights[pair] = max(
            self.weight_floor,
            (1.0 - self.mu) * self.weights[pair] + self.mu * target,
        )


def sa_accept(current: float | None, candidate: float | None, temperature: float) -> tuple[bool, float]:
    """Minimization SA acceptance. Returns (accepted, delta)."""
    if candidate is None:
        return False, math.inf
    if current is None:
        return True, 0.0
    delta = float(candidate) - float(current)
    if delta <= 0:
        return True, delta
    prob = math.exp(-delta / max(temperature, 1e-12))
    return random.random() < prob, delta


def update_temperature(t0: float, alpha_cool: float, step: int) -> float:
    return max(1e-12, float(t0) * (float(alpha_cool) ** int(step)))


def compile_scoring_namespace(
    code_str: str | None,
    *,
    strict: bool = False,
) -> dict[str, object]:
    if not code_str:
        return {}
    namespace: dict[str, object] = {}
    try:
        exec(code_str, namespace, namespace)
    except Exception as exc:
        if strict:
            raise ValueError("failed to load compute_neighbor_score code") from exc
        return {}
    return namespace


def compile_scoring_function(code_str: str | None, default_fn: Callable) -> Callable:
    namespace = compile_scoring_namespace(code_str)
    if not namespace:
        return default_fn
    fn = namespace.get("compute_neighbor_score")
    return fn if callable(fn) else default_fn


def finite_scores(raw: object, n: int, default: float = 1.0) -> list[float]:
    try:
        vals = list(raw)  # type: ignore[arg-type]
    except Exception:
        vals = []
    out: list[float] = []
    for i in range(n):
        try:
            v = float(vals[i])
            if not math.isfinite(v):
                v = default
        except Exception:
            v = default
        out.append(v)
    return out


def state_key(state: Iterable[int]) -> tuple[int, ...]:
    return tuple(int(v) for v in state)
