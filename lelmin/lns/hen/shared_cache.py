"""HEN fixed-state cache identity, verified witnesses and initialization replay."""
from functools import lru_cache
import hashlib
import importlib.metadata
import json
import marshal
import math
import os
from pathlib import Path
import random
import shutil
import sys

from ..state_cache import digest, get_or_compute
from ...problems.hen.standalone_verify import verify_fixed_solution


@lru_cache(maxsize=1)
def source_protocol():
    root = Path(__file__).resolve().parents[2]
    paths = sorted((root / "problems/hen").rglob("*.py"))
    paths += [Path(__file__), root / "lns/hen/initial.py", root / "lns/hen/evaluation.py", root / "scipy_highs.py"]
    sources = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    executables = {}
    executable = shutil.which("ipopt")
    if executable:
        path = Path(executable).resolve()
        executables["ipopt"] = {"path": str(path), "size": path.stat().st_size,
                             "mtime_ns": path.stat().st_mtime_ns}
    return {"source": digest(sources), "python": sys.version,
            "dependencies": {name: importlib.metadata.version(name) for name in ("numpy", "scipy", "pyomo")},
            "executables": executables}


def protocol():
    return {**source_protocol(), "mixing": "niso", "environment": {k: v for k, v in sorted(os.environ.items())
        if (k.startswith("LELMIN_HEN_") or k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"))
        and k not in ("LELMIN_HEN_INITIAL_CACHE",)}}


def enabled():
    return bool(os.environ.get("LELMIN_STATE_CACHE_DIR"))


def verifies(case, state, result):
    if not isinstance(result, dict) or not result.get("feasible") or not result.get("exchangers"):
        return False
    try:
        proof = verify_fixed_solution(case, state=state, q=result.get("q"),
                                      exchangers=result["exchangers"], emat_tol=1e-7)
        return bool(proof.get("feasible") and math.isfinite(float(result["tac"])) and
                    math.isclose(float(proof["tac"]), float(result["tac"]), rel_tol=0., abs_tol=1e-4))
    except (ValueError, KeyError, TypeError, ArithmeticError):
        return False


def initial_cached(case, match_set, method, trials, state_seconds, strategy, compute, counters):
    """Replay an identical constructor call, including its post-call RNG states.

    Strategy-dependent restarts have distinct identities. Only a verified
    successful constructor is shared; failed attempts never become certificates.
    """
    import numpy as np
    from .evaluation import _evaluate_full_state
    functions = []
    if strategy is not None:
        for name in ("score_fn", "target_active_count", "score_candidate_match", "predict_stage"):
            fn = getattr(strategy, name, None)
            if fn is not None:
                # Closures may carry mutable state. Bypass constructor sharing.
                if fn.__closure__:
                    return compute()
                functions.append(hashlib.sha256(marshal.dumps(fn.__code__)).hexdigest())
    np_state = np.random.get_state()
    before = {"random": random.getstate(), "numpy": (np_state[0], np_state[1].tolist(), *np_state[2:])}
    key = {"protocol": protocol(), "case": case, "method": method, "trials": trials,
           "state_seconds": state_seconds, "strategy": functions, "rng": before}

    def solve():
        previous = dict(counters)
        state = compute()
        full = match_set.expand_state(state)
        result = _evaluate_full_state(case, full, state_time_limit_s=state_seconds, counters=counters)
        np_after = np.random.get_state()
        logical = {k: v - previous.get(k, 0) for k, v in counters.items()
                   if k.startswith(("states_", "solver_", "initialization_utility_")) or
                   k in ("state_timeouts", "state_exceptions")}
        return {"state": state, "result": result, "logical_counters": logical, "random_after": random.getstate(),
                "numpy_after": (np_after[0], np_after[1].tolist(), *np_after[2:])}

    def validate(record):
        return isinstance(record, dict) and verifies(case, match_set.expand_state(record["state"]), record["result"])

    record, hit = get_or_compute("hen_initial", key, solve, validate, counters)
    if hit:
        for name, count in record["logical_counters"].items():
            counters[name] = counters.get(name, 0) + count
        counters["initialization_shared_cache_hits"] = counters.get("initialization_shared_cache_hits", 0) + 1
        random.setstate(record["random_after"])
        saved = record["numpy_after"]
        np.random.set_state((saved[0], np.array(saved[1], dtype="uint32"), *saved[2:]))
    return list(record["state"])
