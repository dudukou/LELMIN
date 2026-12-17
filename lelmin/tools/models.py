"""Evaluate and load the generated autocorrelation polynomials without deep ASTs.

The original generated model files remain byte-for-byte unchanged. Python
compilers on some platforms reject their very long left-associated additions.
The loader fallback groups those same signed monomials with sum(tuple), without
changing coefficients, variable domains, constraints, or objective values.
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from types import ModuleType
from typing import Sequence


def _polynomial_parts(source: str) -> tuple[str, list[str], float]:
    marker = "m.e1 = Constraint(expr="
    prefix, expression = source.split(marker, 1)
    lhs, rhs = expression.rsplit("<=", 1)
    rhs = rhs.strip()
    if not rhs.endswith(")"):
        raise ValueError("unrecognized generated constraint")
    bound = float(rhs[:-1].strip())
    lhs = re.sub(r"\s+", "", lhs)
    terms = [term for term in re.split(r"(?<![eE])(?=[+-])", lhs) if term]
    factor = r"(?:\d+(?:\.\d*)?(?:[eE][+-]?\d+)?|m\.[bx]\d+)"
    if not terms or "".join(terms) != lhs:
        raise ValueError("unrecognized polynomial")
    if any(not re.fullmatch(rf"[+-]?{factor}(?:\*{factor})*", term) for term in terms):
        raise ValueError("only generated signed monomials are supported")
    return prefix + marker, terms, bound


def execute_generated_autocorr(module: ModuleType, path: Path) -> None:
    """Compiler compatibility fallback for declared generated autocorr models."""
    if not path.name.startswith("autocorr_bern"):
        raise ValueError("fallback is limited to bundled autocorr models")
    prefix, terms, bound = _polynomial_parts(path.read_text(encoding="utf-8"))
    expression = ",\n    ".join(terms)
    source = prefix + f"sum((\n    {expression},\n)) <= {bound!r})\n"
    exec(compile(source, str(path), "exec"), module.__dict__)


def evaluate_autocorr_state(path: Path, state: Sequence[int]) -> float:
    """Directly substitute a binary certificate, without an NLP or compiler."""
    if any(value not in (0, 1) for value in state):
        raise ValueError("autocorr certificate must be binary")
    source = path.read_text(encoding="utf-8")
    declared = {int(i) for i in re.findall(r"m\.b(\d+)\s*=\s*Var", source)}
    if declared != set(range(1, len(state) + 1)):
        raise ValueError("certificate length differs from the model")
    _, terms, bound = _polynomial_parts(source)
    values = []
    coefficient = 0.0
    continuous = set()
    for term in terms:
        value = -1.0 if term.startswith("-") else 1.0
        has_continuous = False
        for factor in term.lstrip("+-").split("*"):
            if factor.startswith("m.b"):
                value *= state[int(factor[3:]) - 1]
            elif factor.startswith("m.x"):
                if has_continuous:
                    raise ValueError("nonlinear epigraph is unsupported")
                has_continuous = True
                continuous.add(factor)
            else:
                value *= float(factor)
        if has_continuous:
            coefficient += value
        else:
            values.append(value)
    if coefficient != -1 or len(continuous) != 1:
        raise ValueError("expected a single epigraph variable with coefficient -1")
    return math.fsum(values) - bound
