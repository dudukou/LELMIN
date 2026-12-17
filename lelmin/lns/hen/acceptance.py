"""Experimental scale-independent acceptance; does not modify SI-G."""

from __future__ import annotations

import math
import random


def relative_sa_accept(
    current: float | None,
    candidate: float | None,
    progress: float,
    *,
    start_temperature: float = 0.02,
    end_temperature: float = 0.0002,
    uphill_limit: float = 0.05,
) -> tuple[bool, float, float]:
    """Return acceptance, absolute delta and relative temperature.

    Progress is elapsed / wall budget, so faster evaluators do not freeze
    earlier merely because they execute more iterations. Only verified
    feasible TAC values enter this function. The incumbent remains separate.
    """
    if not (start_temperature > 0 and end_temperature > 0 and uphill_limit >= 0):
        raise ValueError("Invalid relative annealing parameters")
    fraction = max(0.0, min(1.0, float(progress)))
    temperature = start_temperature * (end_temperature / start_temperature) ** fraction
    if candidate is None or not math.isfinite(candidate):
        return False, math.inf, temperature
    if current is None:
        return True, 0.0, temperature
    delta = candidate - current
    if delta <= 0:
        return True, delta, temperature
    relative_delta = delta / max(abs(current), 1e-12)
    if relative_delta > uphill_limit:
        return False, delta, temperature
    return random.random() < math.exp(-relative_delta / temperature), delta, temperature
