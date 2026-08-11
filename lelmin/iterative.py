from __future__ import annotations

from dataclasses import dataclass, field
from statistics import mean
from typing import Optional


@dataclass
class IterationTrace:
    best_values: list[float] = field(default_factory=list)
    candidate_values: list[Optional[float]] = field(default_factory=list)
    accepted: list[bool] = field(default_factory=list)
    improvements: list[float] = field(default_factory=list)
    cache_hits: int = 0
    cache_misses: int = 0
    feasible_count: int = 0
    eval_count: int = 0
    repeated_count: int = 0

    def record(
        self,
        candidate: Optional[float],
        best: Optional[float],
        accepted: bool,
        improvement: float = 0.0,
        cache_hit: bool = False,
        repeated: bool = False,
    ) -> None:
        self.candidate_values.append(candidate)
        if best is not None:
            self.best_values.append(float(best))
        self.accepted.append(bool(accepted))
        if improvement > 0:
            self.improvements.append(float(improvement))
        self.eval_count += 1
        if candidate is not None:
            self.feasible_count += 1
        if cache_hit:
            self.cache_hits += 1
        else:
            self.cache_misses += 1
        if repeated:
            self.repeated_count += 1


@dataclass
class IterationMetrics:
    ds: float
    chr: float
    fr: float
    ai: float
    accept_rate: float
    repeated_exploration_rate: float

    def as_dict(self) -> dict[str, float]:
        return {
            "descent_speed": self.ds,
            "cache_hit_rate": self.chr,
            "feasible_rate": self.fr,
            "average_improvement": self.ai,
            "accept_rate": self.accept_rate,
            "repeated_exploration_rate": self.repeated_exploration_rate,
        }


def summarize_trace(trace: IterationTrace, segment_length: int = 100) -> IterationMetrics:
    """Compute the paper's iterative information tuple pi=(ds, chr, fr, ai)."""
    best_values = trace.best_values
    drops: list[float] = []
    if len(best_values) > 1:
        k = max(1, int(segment_length))
        for start in range(0, len(best_values) - 1, k):
            end = min(start + k, len(best_values) - 1)
            if end > start:
                drops.append(max(0.0, best_values[start] - best_values[end]))
    ds = mean(drops) if drops else 0.0
    cache_total = trace.cache_hits + trace.cache_misses
    chr_ = trace.cache_hits / cache_total if cache_total else 0.0
    fr = trace.feasible_count / trace.eval_count if trace.eval_count else 0.0
    ai = mean(trace.improvements) if trace.improvements else 0.0
    accept_rate = sum(1 for x in trace.accepted if x) / len(trace.accepted) if trace.accepted else 0.0
    rer = trace.repeated_count / trace.eval_count if trace.eval_count else 0.0
    return IterationMetrics(ds=ds, chr=chr_, fr=fr, ai=ai, accept_rate=accept_rate, repeated_exploration_rate=rer)
