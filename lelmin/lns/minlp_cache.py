"""Verified shared MINLP results keyed by structure AND continuous warm start."""
from dataclasses import asdict
from functools import lru_cache
import hashlib
import importlib.metadata
import math
import os
from pathlib import Path
import shutil
import sys
import weakref

from pyomo.environ import Constraint, Objective, Param, Var, value
from .state_cache import digest, get_or_compute

_structures = weakref.WeakKeyDictionary()


@lru_cache(maxsize=1)
def runtime_protocol():
    from . import minlp
    return {"python": sys.version,
        "source": hashlib.sha256(Path(minlp.__file__).read_bytes()).hexdigest(),
        "cache_source": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "dependencies": {name: importlib.metadata.version(name) for name in ("numpy", "scipy", "pyomo")}}


def structure(model):
    constraints=list(model.component_data_objects(Constraint, active=True))
    objectives=list(model.component_data_objects(Objective, active=True))
    expressions=[c.expr for c in constraints]+[o.expr for o in objectives]
    signature=tuple(id(x) for x in expressions)
    saved=_structures.get(model)
    if saved is None or saved[0]!=signature:
        fingerprint=digest({"constraints":[(c.name,str(c.expr)) for c in constraints],
            "objectives":[(o.name,str(o.sense),str(o.expr)) for o in objectives]})
        _structures[model]=(signature,fingerprint)
    return _structures[model][1]


def cached_solve(model, variables, state, compute, settings, statistics=None):
    from .minlp import MINLPEvaluation, assigned_discrete_state, _maximum_violations, project_discrete_state
    model_variables=list(model.component_data_objects(Var,active=True))
    continuous=[v for v in model_variables if not v.is_integer()]
    projected=project_discrete_state(state,variables)
    executable=shutil.which(settings["solver_name"])
    solver=None
    if executable:
        path=Path(executable).resolve()
        solver={"path":str(path),"size":path.stat().st_size,"mtime_ns":path.stat().st_mtime_ns}
    key={"runtime":runtime_protocol(),"structure":structure(model),"settings":settings,
        "solver":solver,"state":list(projected),"discrete_order":[v.name for v in variables],
        "variables":[(v.name,str(v.domain),float(value(v.lb)) if v.has_lb() else None,
            float(value(v.ub)) if v.has_ub() else None,v.fixed,
            float(value(v)) if v.fixed and v.value is not None else None) for v in model_variables],
        "parameters":[(p.name,float(value(p))) for p in model.component_data_objects(Param)],
        "continuous_start":[(v.name,None if v.value is None else float(value(v))) for v in continuous],
        "threads":{k:os.environ.get(k) for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS")}}

    def solve():
        if statistics is not None:
            statistics["actual_nlp_calls"]=statistics.get("actual_nlp_calls",0)+1
        result=compute()
        return {"evaluation":asdict(result),"continuous_solution":{
            v.name:float(value(v)) for v in continuous if v.value is not None}}

    def validate(record):
        old=[v.value for v in continuous]
        valid=False
        try:
            evaluation=record["evaluation"]
            if not evaluation["feasible"] or evaluation["objective"] is None:return False
            saved=record["continuous_solution"]
            if set(saved)!={v.name for v in continuous}:return False
            for v in continuous:v.set_value(saved[v.name],skip_validation=True)
            with assigned_discrete_state(model,variables,projected,fix=True):
                violations=_maximum_violations(model)
                objectives=list(model.component_data_objects(Objective,active=True))
                integer_error=max((abs(float(value(v))-round(float(value(v))))
                    for v in model_variables if v.is_integer()),default=0.)
                valid=(len(objectives)==1 and integer_error<=1e-9 and
                    all(math.isfinite(x) and x<=settings["feasibility_tolerance"] for x in violations) and
                    math.isclose(float(value(objectives[0])),float(evaluation["objective"]),rel_tol=1e-9,abs_tol=1e-6))
            return valid
        except (ValueError,TypeError,KeyError,ArithmeticError):return False
        finally:
            if not valid:
                for v,x in zip(continuous,old):v.set_value(x,skip_validation=True)

    record,hit=get_or_compute("minlp_state",key,solve,validate,statistics)
    return MINLPEvaluation(**record["evaluation"])
