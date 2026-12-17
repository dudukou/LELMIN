"""Explicit fixed-state IPOPT diagnostics, kept outside the LNS search paths."""

from __future__ import annotations

import json
import math
import time

from pyomo.environ import Objective, SolverFactory, Var, value
from pyomo.opt import SolverStatus, TerminationCondition

from ..benchmarks import load_benchmark_manifest, load_pyomo_model
from ..lns.minlp import assigned_discrete_state, collect_discrete_variables
from .paths import asset_root
from .verification import verify_minlp_record


def _load_records(source: str, root):
    directory = root / "benchmarks/minlp/waterno2"
    saved = json.loads((directory / "bks.json").read_text(encoding="utf-8"))["records"]
    if source == "saved":
        return saved
    if source != "si":
        raise ValueError("Choose saved or si")
    by_name = {r["instance"]: r for r in saved}
    si = json.loads((root / "configs/si_discrete_states.json").read_text(encoding="utf-8"))
    records = []
    for row in si["waterno2"]:
        r = dict(
            row,
            state_length=len(row["state"]),
            paper_objective=row["objective"],
            objective=row["certificate_objective"],
        )
        if "solution" not in r:
            if r.get("solution_record") != r["instance"]:
                raise ValueError("Unknown SI solution reference")
            other = by_name[r["instance"]]
            if other["state"] != r["state"]:
                raise ValueError("Shared SI witness has different binary decisions")
            r["solution"] = other["solution"]
        records.append(r)
    return records


def _solve_one(record, start, path, cpu_seconds, solutions_dir):
    name = record["instance"]
    state = record["state"]
    target = record["objective"]
    result = dict(
        instance=name,
        start=start,
        discrete_variables=len(state),
        stored_objective=target,
        paper_objective=record.get("paper_objective"),
        feasible=False,
        at_or_below_target=False,
    )
    model = load_pyomo_model(path)
    discrete = collect_discrete_variables(model)
    if start == "full":
        for variable in model.component_data_objects(Var, active=True):
            variable.set_value(record["solution"][variable.name], skip_validation=True)
    solver = SolverFactory("ipopt")
    solver.options.update(
        {
            "max_cpu_time": cpu_seconds,
            "print_level": 0,
            "bound_relax_factor": 0.0,
            "tol": 1e-9,
            "constr_viol_tol": 1e-8,
        }
    )
    with assigned_discrete_state(model, discrete, state, fix=True):
        # A saved primal vector can never be accepted as a fresh solver result.
        begin = time.monotonic()
        solved = solver.solve(model, load_solutions=False, tee=False)
        term = solved.solver.termination_condition
        result.update(termination=str(term), elapsed_seconds=time.monotonic() - begin)
        if (
            not len(solved.solution)
            or solved.solver.status not in (SolverStatus.ok, SolverStatus.warning)
            or term not in (TerminationCondition.optimal, TerminationCondition.locallyOptimal)
        ):
            return result
        model.solutions.load_from(solved)
        objective = float(value(next(model.component_data_objects(Objective, active=True))))
        values = {v.name: float(value(v)) for v in model.component_data_objects(Var, active=True)}
    fresh = dict(
        instance=name, state=state, state_length=len(state), objective=objective, solution=values
    )
    check = verify_minlp_record("waterno2", fresh)
    if not check["passed"]:
        result.update(error="The fresh primal solution failed verification.")
        return result
    comparison = record.get("paper_objective", target)
    result.update(
        feasible=True,
        objective=objective,
        delta_vs_stored=objective - target,
        max_constraint_violation=check["max_constraint_violation"],
        max_bound_violation=check["max_bound_violation"],
        matches_stored_within_1e_6=abs(objective - target) <= 1e-6,
        at_or_below_target=(objective <= comparison + 1e-6),
    )
    if solutions_dir is not None:
        solutions_dir.mkdir(parents=True, exist_ok=True)
        filename = f"{name}_{start}.json"
        (solutions_dir / filename).write_text(
            json.dumps(fresh, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        result["solution_file"] = filename
    return result


def resolve_waterno2(
    *, source="saved", start="both", cases=None, cpu_seconds=180.0, solutions_dir=None
):
    """Resolve saved binaries. A worse local point is reported separately."""
    if (
        start not in ("discrete", "full", "both")
        or not math.isfinite(cpu_seconds)
        or cpu_seconds <= 0
    ):
        raise ValueError("Invalid start mode or CPU time limit")
    root = asset_root()
    records = _load_records(source, root)
    selected = [r["instance"] for r in records] if cases is None else list(cases)
    unknown = set(selected) - {r["instance"] for r in records}
    if unknown or not selected or len(selected) != len(set(selected)):
        raise ValueError(
            f"Select unique cases with {source} records. Unknown cases: {sorted(unknown)}"
        )
    solver = SolverFactory("ipopt")
    if not solver.available(exception_flag=False):
        raise RuntimeError(
            "IPOPT is required to re-solve a state. Use verify for offline substitution."
        )
    manifest = load_benchmark_manifest(root, "waterno2")
    runs = []
    for record in records:
        name = record["instance"]
        if name not in selected:
            continue
        if not verify_minlp_record("waterno2", record, root)["passed"]:
            raise ValueError(f"Invalid stored witness for {name}")
        for mode in ("discrete", "full") if start == "both" else (start,):
            try:
                row = _solve_one(
                    record,
                    mode,
                    manifest.model_path(name),
                    cpu_seconds,
                    solutions_dir / source if solutions_dir is not None else None,
                )
            except (RuntimeError, ValueError, ArithmeticError, OSError) as exc:
                row = dict(
                    instance=name,
                    start=mode,
                    feasible=False,
                    at_or_below_target=False,
                    error=f"{type(exc).__name__}: {exc}",
                )
            runs.append(row)
    achieved = {r["instance"] for r in runs if r["at_or_below_target"]}
    ok = all(r["feasible"] for r in runs) and achieved == set(selected)
    return {
        "scope": "Waterno2 with fixed binary decisions and IPOPT.",
        "source": source,
        "solver": "ipopt",
        "cpu_seconds_per_solve": cpu_seconds,
        "target": "SI reported objective" if source == "si" else "saved objective",
        "objective_tolerance": 1e-6,
        "success_rule": "Every solve feasible and at least one start per case reaches the target or lower.",
        "cases": len(selected),
        "feasible_solves": sum(r["feasible"] for r in runs),
        "cases_reaching_target": len(achieved),
        "runs": runs,
        "status": "verified" if ok else "failed",
    }
