"""Check constraints and objectives for saved HEN and MINLP solutions."""

from __future__ import annotations

import json
import math

from .models import evaluate_autocorr_state
from .paths import asset_root


def verify_minlp_record(problem: str, record: dict, root=None) -> dict:
    """Check the saved objective and full variable witness without a solver."""
    from pyomo.environ import Constraint, Objective, Var, value
    from ..benchmarks import load_pyomo_model
    from ..lns.minlp import collect_discrete_variables

    root = asset_root() if root is None else root
    result = {"instance": record.get("instance"), "passed": False}
    try:
        path = root / "benchmarks/minlp" / problem / "models" / (record["instance"] + ".py")
        state = record["state"]
        if record.get("state_length") != len(state):
            raise ValueError("state_length metadata does not match the saved state")
        objective = float(record["objective"])
        if not math.isfinite(objective):
            raise ValueError("saved objective must be finite")
        if problem == "autocorr_bern":
            actual = evaluate_autocorr_state(path, state)
            result.update(
                stored_objective=objective,
                recomputed_objective=actual,
                passed=abs(actual - objective) <= 1e-8,
            )
            return result
        if problem != "waterno2":
            raise ValueError("unsupported saved-solution family")
        model = load_pyomo_model(path)
        discrete = collect_discrete_variables(model)
        if len(discrete) != len(state) or any(
            not isinstance(raw, int) or not spec.lower <= raw <= spec.upper
            for raw, spec in zip(state, discrete)
        ):
            raise ValueError("saved discrete state violates model domains")
        variables = {v.name: v for v in model.component_data_objects(Var, active=True)}
        solution = record.get("solution")
        if solution is None:
            if record.get("solution_record") != record["instance"]:
                raise ValueError("missing continuous certificate")
            saved = json.loads((root / "benchmarks/minlp" / problem / "bks.json").read_text())
            reference = next(row for row in saved["records"] if row["instance"] == record["instance"])
            if reference["state"] != state:
                raise ValueError("shared certificate has a different discrete state")
            solution = reference["solution"]
        if set(solution) != set(variables):
            raise ValueError("continuous certificate must cover every model variable")
        bound_error = 0.0
        for name, variable in variables.items():
            current = float(solution[name])
            if not math.isfinite(current):
                raise ValueError("nonfinite certificate variable")
            variable.set_value(current, skip_validation=True)
            bound_error = max(
                bound_error,
                float(value(variable.lb)) - current if variable.lb is not None else 0.0,
                current - float(value(variable.ub)) if variable.ub is not None else 0.0,
            )
        if any(abs(float(solution[spec.name]) - raw) > 1e-9 for spec, raw in zip(discrete, state)):
            raise ValueError("certificate and discrete state disagree")
        constraint_error = 0.0
        for constraint in model.component_data_objects(Constraint, active=True):
            body = float(value(constraint.body))
            if not math.isfinite(body):
                raise ValueError("nonfinite constraint body")
            constraint_error = max(
                constraint_error,
                float(value(constraint.lower)) - body if constraint.has_lb() else 0.0,
                body - float(value(constraint.upper)) if constraint.has_ub() else 0.0,
            )
        objectives = list(model.component_data_objects(Objective, active=True))
        if len(objectives) != 1:
            raise ValueError("expected exactly one objective")
        actual = float(value(objectives[0]))
        result.update(
            stored_objective=objective,
            recomputed_objective=actual,
            max_constraint_violation=constraint_error,
            max_bound_violation=bound_error,
            passed=(
                math.isfinite(actual)
                and abs(actual - objective) <= 1e-6
                and constraint_error <= 1e-6
                and bound_error <= 1e-7
            ),
        )
    except (ValueError, KeyError, TypeError, OverflowError, StopIteration) as exc:
        result["error"] = str(exc)
    return result


def _check_hen(directory, starts_path):
    from ..problems.hen.instances import case_dataset
    from ..problems.hen.standalone_verify import (
        UnpackData,
        verify_solution_record,
        verify_fixed_solution,
    )
    from ..lns.hen.types import get_hen_interface

    initial_states = []
    for case, record in json.loads(starts_path.read_text(encoding="utf-8")).items():
        _, matches = get_hen_interface(case)
        verified = verify_fixed_solution(
            case, state=matches.expand_state(record["state"]), q=record["q"]
        )
        initial_states.append(
            {
                "case": case,
                "dataset": case_dataset(case),
                "passed": bool(verified["feasible"])
                and case_dataset(case) == record.get("dataset", "shared")
                and math.isclose(
                    float(verified["tac"]), float(record["tac"]), rel_tol=0, abs_tol=1e-6
                ),
                "recomputed_tac": verified["tac"],
            }
        )
    hen = []
    for path in sorted(directory.glob("*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        verified = verify_solution_record(record)
        cost = verified.get("tac")
        data, matches = get_hen_interface(record["instance"])
        stage_count = UnpackData(data).Stage_Num
        state_valid = record.get("state_length") == len(record["state"]) == len(
            matches.matches
        ) and all(isinstance(raw, int) and 0 <= raw <= stage_count for raw in record["state"])
        details = verified["exchangers"]
        summary = record["physical_summary"]
        summary_expected = {
            "active_exchangers": len(details),
            "total_area": sum(item["area"] for item in details),
            "hot_utility_duty": sum(item["q"] for item in details if item["hot"] == "HU"),
            "cold_utility_duty": sum(item["q"] for item in details if item["cold"] == "CU"),
            "process_heat_duty": sum(
                item["q"] for item in details if item["hot"] != "HU" and item["cold"] != "CU"
            ),
        }
        summary_valid = all(
            math.isclose(float(summary[key]), val, rel_tol=1e-9, abs_tol=1e-6)
            for key, val in summary_expected.items()
        )
        dataset = case_dataset(record["instance"])
        passed = (
            record.get("dataset", "shared") == dataset
            and bool(verified.get("feasible"))
            and bool(verified.get("record_consistent"))
            and cost is not None
            and abs(float(cost) - float(record["objective"])) <= 1e-6
            and (verified.get("max_recorded_stream_temp_diff") or 0.0) <= 1e-5
            and state_valid
            and summary_valid
        )
        hen.append(
            {
                "case": record["instance"],
                "dataset": dataset,
                "stored_tac": record["objective"],
                "recomputed_tac": cost,
                "feasible": verified.get("feasible"),
                "record_consistent": verified.get("record_consistent"),
                "passed": passed,
                "state_valid": state_valid,
                "physical_summary_valid": summary_valid,
            }
        )
    return initial_states, hen


def verify_bundled_solutions() -> dict:
    from .hen_records import check_figure_records
    from ..problems.hen.instances import HISTORICAL_CASES

    root = asset_root()
    directory = root / "benchmarks/hen"
    initial_states, hen = _check_hen(directory / "bks", root / "configs/initial_states.json")
    historical = directory / "historical"
    variant_starts, variant_solutions = _check_hen(
        historical / "bks", historical / "initial_states.json"
    )
    figures = check_figure_records(root)
    certificates = json.loads((root / "configs/si_discrete_states.json").read_text(encoding="utf-8"))
    autocorr = []
    for record in certificates["autocorr_bern"]:
        path = root / "benchmarks/minlp/autocorr_bern/models" / (record["instance"] + ".py")
        objective = evaluate_autocorr_state(path, record["state"])
        autocorr.append(
            {
                "instance": record["instance"],
                "reported_objective": record["objective"],
                "recomputed_objective": objective,
                "passed": abs(objective - record["objective"]) <= 1e-6,
            }
        )
    families = {}
    for family in ("autocorr_bern", "waterno2"):
        directory = root / "benchmarks/minlp" / family
        saved = json.loads((directory / "bks.json").read_text(encoding="utf-8"))
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        rows = [verify_minlp_record(family, row, root) for row in saved["records"]]
        names = [row["instance"] for row in rows]
        families[family] = {
            "records": rows,
            "verified_count": sum(row["passed"] for row in rows),
            "coverage_valid": len(names) == len(set(names))
            and set(names) == set(manifest["bks_instances"]),
        }
    water_si = []
    for record in certificates["waterno2"]:
        candidate = {
            **record,
            "objective": record["certificate_objective"],
            "state_length": len(record["state"]),
        }
        checked = verify_minlp_record("waterno2", candidate, root)
        checked["paper_reported_objective"] = record["objective"]
        checked["reported_objective_supported"] = checked["passed"] and record[
            "certificate_objective"
        ] <= record["objective"] + max(1e-5, abs(record["objective"]) * 1e-6)
        water_si.append(checked)
    all_passed = (
        len(variant_solutions) == len(variant_starts) == len(figures) == 3
        and {row["case"] for row in variant_solutions} == set(HISTORICAL_CASES)
        and {row["case"] for row in variant_starts} == set(HISTORICAL_CASES)
        and all(row["passed"] for row in variant_solutions + variant_starts)
        and len(hen) == 4
        and len(initial_states) == 10
        and {row["case"] for row in initial_states} == {f"example{i}" for i in range(1, 11)}
        and all(row["passed"] for row in initial_states)
        and {row["case"] for row in hen} == {f"example{i}" for i in (7, 8, 9, 10)}
        and len(autocorr) == 5
        and all(row["passed"] for row in hen + autocorr)
        and all(
            data["coverage_valid"] and all(row["passed"] for row in data["records"])
            for data in families.values()
        )
        and len(water_si) == 5
        and all(row["reported_objective_supported"] for row in water_si)
    )
    return {
        "hen_initial_states": initial_states,
        "corrected_figures": figures,
        "historical_hen": variant_solutions,
        "historical_hen_initial_states": variant_starts,
        "all_bundled_checks_passed": all_passed,
        "hen": hen,
        "autocorr_si": autocorr,
        "autocorr_bks": families["autocorr_bern"],
        "waterno2": families["waterno2"],
        "waterno2_si": water_si,
    }
