"""Resolve the same assets from a checkout and an installed wheel."""

from importlib.resources import files
from pathlib import Path


def asset_root() -> Path:
    return Path(str(files("lelmin_assets")))


def si_g_path() -> Path:
    return asset_root() / "strategies/hen/si_g.py"


def profile_path(solver: str = "ipopt") -> Path:
    if solver not in ("ipopt", "fast_qopt"):
        raise ValueError(f"Unknown HEN solver: {solver}")
    return asset_root() / "configs" / f"hen_{solver}.json"


def initial_states_path(case: str) -> Path:
    from ..problems.hen.instances import HISTORICAL_CASES

    if case in HISTORICAL_CASES:
        return asset_root() / "benchmarks/hen/historical/initial_states.json"
    return asset_root() / "configs/initial_states.json"
