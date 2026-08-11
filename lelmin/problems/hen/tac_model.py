"""Default HEN standalone solve model used by LELMIN."""

from __future__ import annotations

from typing import Any, Dict

from .standalone_solve import (
    evaluate_state,
    model_info as _solve_model_info,
    state_vector_format,
    state_template,
)

MODEL_NAME = "standalone_solve"


def model_info() -> Dict[str, Any]:
    return _solve_model_info()
