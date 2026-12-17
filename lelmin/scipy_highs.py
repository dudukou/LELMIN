"""Use one consistent HiGHS thread setting before its global scheduler starts."""
import warnings


def _solve(function, *args, **kwargs):
    options = dict(kwargs.pop("options", None) or {})
    options.setdefault("threads", 1)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Unrecognized options detected.*")
        return function(*args, options=options, **kwargs)


def linprog(*args, **kwargs):
    from scipy.optimize import linprog as solve
    return _solve(solve, *args, **kwargs)


def milp(*args, **kwargs):
    from scipy.optimize import milp as solve
    return _solve(solve, *args, **kwargs)
