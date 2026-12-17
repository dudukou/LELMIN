"""Shared thermodynamic calculations for the HEN solver kernels."""

from __future__ import annotations

import math
from typing import Any, Tuple


class ThermodynamicDomainError(ValueError):
    """Raised when a thermodynamic expression has no physical real value."""


def countercurrent_deltas(
    hot_in: float,
    hot_out: float,
    cold_in: float,
    cold_out: float,
) -> Tuple[float, float]:
    """Return the two terminal differences of a countercurrent exchanger."""
    return float(hot_in) - float(cold_out), float(hot_out) - float(cold_in)


def lmtd(delta_t_1: float, delta_t_2: float) -> float:
    """Return the strict, numerically stable logarithmic mean temperature.

    The centered-variable series is the analytic limit of the exact logarithmic
    mean. It is used only near equal terminal differences, where direct
    subtraction and division lose precision.
    """
    first = float(delta_t_1)
    second = float(delta_t_2)
    if not math.isfinite(first) or not math.isfinite(second):
        raise ThermodynamicDomainError("LMTD terminal differences must be finite")
    if first <= 0.0 or second <= 0.0:
        raise ThermodynamicDomainError("LMTD terminal differences must be positive")

    mean = 0.5 * (first + second)
    centered = (first - second) / (first + second)
    centered_sq = centered * centered
    if centered_sq <= 1e-12:
        correction = (
            1.0
            - centered_sq / 3.0
            - 4.0 * centered_sq * centered_sq / 45.0
            - 44.0 * centered_sq * centered_sq * centered_sq / 945.0
        )
        return mean * correction

    if centered >= 1.0 or centered <= -1.0:
        # Floating-point rounding can push the centered ratio to exactly +-1
        # even for strictly positive deltas; LMTD is then degenerate (one
        # terminal difference -> 0) and must be flagged, not raise ValueError.
        raise ThermodynamicDomainError("LMTD centered ratio outside valid domain")
    denominator = math.log1p(centered) - math.log1p(-centered)
    value = 2.0 * mean * centered / denominator
    if not math.isfinite(value) or value <= 0.0:
        raise ThermodynamicDomainError("invalid LMTD")
    return value


def lmtd_expression(delta_t_1: Any, delta_t_2: Any, pyo: Any) -> Any:
    """Build a branch-free analytic continuation of strict LMTD for Pyomo.

    A machine-scale smooth absolute value removes the sign and equal-difference
    singularity without a variable-controlled conditional, which is unsupported
    by some ``.nl`` readers. Reported TAC is always recomputed by :func:`lmtd`;
    this expression only drives the NLP.
    """
    mean = 0.5 * (delta_t_1 + delta_t_2)
    centered = (delta_t_1 - delta_t_2) / (delta_t_1 + delta_t_2)
    centered_abs = pyo.sqrt(centered**2 + 1e-16)
    return 2.0 * mean * centered_abs / (
        pyo.log(1.0 + centered_abs)
        - pyo.log(1.0 - centered_abs)
    )
