"""Guarded SCIP/NISO fixed-topology evaluator for LELMIN HEN cases.

This is a temporary wrapper around the CMU-style NISO model.  It keeps the
original model files untouched, but adds physically necessary branch bounds
after the fixed structure is applied:

- hot branch outlet TH must stay within the hot stream temperature range;
- cold branch outlet TC must stay within the cold stream temperature range;
- active split branches get a small positive lower bound on FH/FC.

Those guards remove the previous loophole where SCIP accepted a tiny negative
branch flow and a huge branch outlet temperature to satisfy a heat duty.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Tuple, Union
import logging
import math
import os
import sys

import pyomo.environ as pyo


logging.getLogger("pyomo").setLevel(logging.ERROR)
logging.getLogger("pyomo.core").setLevel(logging.ERROR)
logging.getLogger("pyomo.opt").setLevel(logging.ERROR)

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.append(_THIS_DIR)

from ..instances import example  # noqa: E402
from ..thermodynamics import ThermodynamicDomainError, lmtd  # noqa: E402
from ..synheat_gams_NISO import (  # noqa: E402
    build_cmu_synheat_niso_minlp,
    load_from_compare_example,
)


EncodedState = Union[int, Iterable[int]]


class UnpackData:
    def __init__(self, payload):
        (
            self.thin,
            self.thout,
            self.hh,
            self.fh,
            self.tcin,
            self.tcout,
            self.hc,
            self.fc,
            self.hucost,
            self.hucoeff,
            self.thuin,
            self.thuout,
            self.hhu,
            self.cucost,
            self.cucoeff,
            self.tcuin,
            self.tcuout,
            self.hcu,
            self.unitc,
            self.acoeff,
            self.aexp,
            self.EMAT,
            self.HRAT,
            *other,
        ) = payload
        self.idx_i = list(self.thin)
        self.idx_j = list(self.tcin)
        self.all_matches = (
            [(h, c) for h in self.thin for c in self.tcin]
            + [("HU", c) for c in self.tcin]
            + [(h, "CU") for h in self.thin]
        )
        if isinstance(self.HRAT, tuple):
            self.HRAT_MIN, self.HRAT_MAX = self.HRAT
        else:
            self.HRAT_MIN = self.EMAT
            self.HRAT_MAX = self.HRAT
        if len(other) == 2:
            self.Nmin_max, self.Stage_Num = other
            self.Target_TAC = 0
        else:
            self.Nmin_max, self.Stage_Num, self.Target_TAC = other


def _columns(data: UnpackData) -> List[Tuple[str, str]]:
    def valid(h: str, c: str) -> bool:
        if h != "HU" and c != "CU":
            return data.tcin[c] + data.EMAT < data.thin[h]
        if h == "HU":
            return data.tcin[c] + data.EMAT < data.thuin
        return data.tcuin + data.EMAT < data.thin[h]

    return [(h, c) for h, c in data.all_matches if valid(h, c)]


def _decode_state(encoded: EncodedState, columns: List[Tuple[str, str]], max_stage: int) -> List[int]:
    base = max_stage + 1
    if isinstance(encoded, int):
        vals: List[int] = []
        code = encoded
        for _ in columns:
            vals.append(code % base)
            code //= base
        return vals
    vals = [int(v) for v in encoded]
    if len(vals) != len(columns):
        raise ValueError(f"Expected {len(columns)} values, got {len(vals)}")
    return vals


def _build_struct(values: List[int], columns: List[Tuple[str, str]], max_stage: int) -> Dict[Tuple[str, str], int]:
    struct: Dict[Tuple[str, str], int] = {}
    for val, match in zip(values, columns):
        if val <= 0:
            continue
        struct[match] = min(val, max_stage)
    return struct


def _integrity_check(struct: Dict[Tuple[str, str], int], idx_i: List[str], idx_j: List[str], nmin_max: int) -> int:
    covered = set()
    for h, c in struct:
        if h != "HU":
            covered.add(h)
        if c != "CU":
            covered.add(c)
    need = set(idx_i) | set(idx_j)
    if len(struct) >= nmin_max:
        return 2 if covered == need else 0
    return 1 if covered == need else 0


def state_template(example_id: Union[int, str] = 1) -> Dict[str, Any]:
    data = UnpackData(example().data(example_id))
    cols = _columns(data)
    return {"columns": cols, "max_stage": data.Stage_Num, "length": len(cols)}


def state_vector_format(example_id: Union[int, str] = 1) -> Dict[str, Any]:
    tpl = state_template(example_id)
    max_stage = tpl["max_stage"]
    return {
        "columns": tpl["columns"],
        "length": tpl["length"],
        "value_range": f"0..{max_stage}",
        "description": "align each value with columns[i]; non-positive means unused",
    }


def _set_if_unfixed(var, value: float) -> None:
    if not var.fixed:
        var.set_value(value)


def _apply_structure_and_guards(
    model: pyo.ConcreteModel,
    struct: Dict[Tuple[str, str], int],
    flow_eps: float,
) -> Dict[str, Any]:
    z_fix: List[Tuple[str, str, int]] = []
    zhu_fix: List[str] = []
    zcu_fix: List[str] = []

    for i in model.I:
        for j in model.J:
            for k in model.K:
                active = struct.get((i, j), 0) == int(k)
                model.Z[i, j, k].fix(1 if active else 0)
                if active:
                    z_fix.append((str(i), str(j), int(k)))
                    model.TH[i, j, k].setub(float(pyo.value(model.TIIN[i])))
                    model.TC[i, j, k].setub(float(pyo.value(model.TJOUT[j])))
                    if flow_eps > 0:
                        model.FH[i, j, k].setlb(flow_eps)
                        model.FC[i, j, k].setlb(flow_eps)

    for j in model.J:
        active = ("HU", j) in struct
        model.ZHU[j].fix(1 if active else 0)
        if active:
            zhu_fix.append(str(j))
    for i in model.I:
        active = (i, "CU") in struct
        model.ZCU[i].fix(1 if active else 0)
        if active:
            zcu_fix.append(str(i))

    return {"Z": z_fix, "ZHU": zhu_fix, "ZCU": zcu_fix, "flow_eps": flow_eps}


def _seed_model(model: pyo.ConcreteModel, variant: int = 0) -> None:
    exponents = (1.0, 0.72, 1.38)
    exponent = exponents[int(variant) % len(exponents)]
    for i in model.I:
        span = max(1, len(list(model.K)))
        tiin = float(pyo.value(model.TIIN[i]))
        tiout = float(pyo.value(model.TIOUT[i]))
        for idx, kb in enumerate(model.KB, start=0):
            frac = (idx / max(1, span)) ** exponent
            _set_if_unfixed(model.THB[i, kb], tiin - frac * (tiin - tiout))

    for j in model.J:
        span = max(1, len(list(model.KB)) - 1)
        tjout = float(pyo.value(model.TJOUT[j]))
        tjin = float(pyo.value(model.TJIN[j]))
        for idx, kb in enumerate(model.KB, start=0):
            frac = (idx / max(1, span)) ** exponent
            _set_if_unfixed(model.TCB[j, kb], tjout - frac * (tjout - tjin))

    for i in model.I:
        for k in model.K:
            active_j = [j for j in model.J if pyo.value(model.Z[i, j, k]) > 0.5]
            if active_j:
                share = float(pyo.value(model.FCI[i])) / len(active_j)
                for j in active_j:
                    model.FH[i, j, k].set_value(max(share, model.FH[i, j, k].lb or 0.0))
                model.FH0[i, k].set_value(max(float(pyo.value(model.FCI[i])) - share * len(active_j), 0.0))
            else:
                model.FH0[i, k].set_value(float(pyo.value(model.FCI[i])))

    for j in model.J:
        for k in model.K:
            active_i = [i for i in model.I if pyo.value(model.Z[i, j, k]) > 0.5]
            if active_i:
                share = float(pyo.value(model.FCJ[j])) / len(active_i)
                for i in active_i:
                    model.FC[i, j, k].set_value(max(share, model.FC[i, j, k].lb or 0.0))
                model.FC0[j, k].set_value(max(float(pyo.value(model.FCJ[j])) - share * len(active_i), 0.0))
            else:
                model.FC0[j, k].set_value(float(pyo.value(model.FCJ[j])))


def _capture_warm_start(model: pyo.ConcreteModel) -> Dict[str, float]:
    values: Dict[str, float] = {}
    for variable in model.component_data_objects(pyo.Var, active=True):
        try:
            value = pyo.value(variable, exception=False)
            numeric = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(numeric):
            values[variable.name] = numeric
    return values


def _apply_warm_start(
    model: pyo.ConcreteModel,
    values: Dict[str, float],
) -> None:
    for variable in model.component_data_objects(pyo.Var, active=True):
        if variable.fixed or variable.name not in values:
            continue
        try:
            variable.set_value(values[variable.name], skip_validation=True)
        except (TypeError, ValueError):
            continue


def _area_proxy(q: float, u: float, dt1: float, dt2: float) -> float:
    return q / (u * lmtd(dt1, dt2))


def _lmtd(dt1: float, dt2: float) -> float:
    try:
        return lmtd(dt1, dt2)
    except ThermodynamicDomainError:
        return float("nan")


def _extract_stream_temp(model: pyo.ConcreteModel) -> Dict[str, List[float]]:
    stream_temp: Dict[str, List[float]] = {}
    for i in model.I:
        stream_temp[str(i)] = [float(pyo.value(model.THB[i, kb])) for kb in model.KB]
    for j in model.J:
        stream_temp[str(j)] = [float(pyo.value(model.TCB[j, kb])) for kb in model.KB]
    return stream_temp


def _extract_and_validate(model: pyo.ConcreteModel) -> Tuple[List[Dict[str, Any]], str | None]:
    emat = float(pyo.value(model.TMAPP))
    tol = 1e-5
    exchangers: List[Dict[str, Any]] = []

    for i in model.I:
        for j in model.J:
            for k in model.K:
                if pyo.value(model.Z[i, j, k]) < 0.5:
                    continue
                q = float(pyo.value(model.Q[i, j, k]))
                dt1 = float(pyo.value(model.DT1[i, j, k]))
                dt2 = float(pyo.value(model.DT2[i, j, k]))
                th_in = float(pyo.value(model.THB[i, k]))
                th_out = float(pyo.value(model.TH[i, j, k]))
                tc_in = float(pyo.value(model.TCB[j, k + 1]))
                tc_out = float(pyo.value(model.TC[i, j, k]))
                fh = float(pyo.value(model.FH[i, j, k]))
                fc = float(pyo.value(model.FC[i, j, k]))
                actual_dt1 = th_in - tc_out
                actual_dt2 = th_out - tc_in
                reason = None
                if q < -tol:
                    reason = f"negative Q at {i}-{j}-{k}: {q}"
                elif fh <= tol or fc <= tol:
                    reason = f"nonpositive branch flow at {i}-{j}-{k}: FH={fh}, FC={fc}"
                elif th_out < -tol or th_out > float(pyo.value(model.TIIN[i])) + tol:
                    reason = f"hot branch outlet out of bounds at {i}-{j}-{k}: {th_out}"
                elif tc_out < -tol or tc_out > float(pyo.value(model.TJOUT[j])) + tol:
                    reason = f"cold branch outlet out of bounds at {i}-{j}-{k}: {tc_out}"
                elif actual_dt1 < emat - tol or actual_dt2 < emat - tol:
                    reason = f"actual EMAT violation at {i}-{j}-{k}: {actual_dt1}, {actual_dt2}"
                elif abs(dt1 - actual_dt1) > 1e-3 or abs(dt2 - actual_dt2) > 1e-3:
                    reason = f"DT mismatch at {i}-{j}-{k}: var=({dt1},{dt2}) actual=({actual_dt1},{actual_dt2})"
                if reason:
                    return exchangers, reason

                area = _area_proxy(q, float(pyo.value(model.UHC[i, j])), dt1, dt2)
                exchangers.append(
                    {
                        "type": "process",
                        "hot": str(i),
                        "cold": str(j),
                        "stage": int(k),
                        "Q": q,
                        "area": area,
                        "DT1": dt1,
                        "DT2": dt2,
                        "Th_in": th_in,
                        "Th_out": th_out,
                        "Tc_in": tc_in,
                        "Tc_out": tc_out,
                        "lmtd": _lmtd(dt1, dt2),
                        "emat_violation": False,
                        "FH": fh,
                        "FC": fc,
                    }
                )

    first_boundary = min(model.KB)
    last_boundary = max(model.KB)
    for j in model.J:
        if pyo.value(model.ZHU[j]) > 0.5:
            q = float(pyo.value(model.QH[j]))
            left = float(pyo.value(model.THUIN - model.TJOUT[j]))
            right = float(pyo.value(model.THUOUT - model.TCB[j, first_boundary]))
            if q < -tol or left < emat - tol or right < emat - tol:
                return exchangers, f"invalid HU exchanger HU-{j}: q={q}, dt=({left},{right})"
            exchangers.append(
                {
                    "type": "HU",
                    "hot": "HU",
                    "cold": str(j),
                    "stage": None,
                    "Q": q,
                    "area": _area_proxy(q, float(pyo.value(model.UHU[j])), left, right),
                    "DT1": left,
                    "DT2": right,
                    "Th_in": float(pyo.value(model.THUIN)),
                    "Th_out": float(pyo.value(model.THUOUT)),
                    "Tc_in": float(pyo.value(model.TCB[j, first_boundary])),
                    "Tc_out": float(pyo.value(model.TJOUT[j])),
                    "lmtd": _lmtd(left, right),
                    "emat_violation": False,
                }
            )
    for i in model.I:
        if pyo.value(model.ZCU[i]) > 0.5:
            q = float(pyo.value(model.QC[i]))
            left = float(pyo.value(model.THB[i, last_boundary] - model.TCUOUT))
            right = float(pyo.value(model.TIOUT[i] - model.TCUIN))
            if q < -tol or left < emat - tol or right < emat - tol:
                return exchangers, f"invalid CU exchanger {i}-CU: q={q}, dt=({left},{right})"
            exchangers.append(
                {
                    "type": "CU",
                    "hot": str(i),
                    "cold": "CU",
                    "stage": None,
                    "Q": q,
                    "area": _area_proxy(q, float(pyo.value(model.UCU[i])), left, right),
                    "DT1": left,
                    "DT2": right,
                    "Th_in": float(pyo.value(model.THB[i, last_boundary])),
                    "Th_out": float(pyo.value(model.TIOUT[i])),
                    "Tc_in": float(pyo.value(model.TCUIN)),
                    "Tc_out": float(pyo.value(model.TCUOUT)),
                    "lmtd": _lmtd(left, right),
                    "emat_violation": False,
                }
            )
    return exchangers, None


def _strict_tac(model: pyo.ConcreteModel, exchangers: List[Dict[str, Any]]) -> float:
    tac = 0.0
    exponent = float(pyo.value(model.AEXP))
    for exchanger in exchangers:
        q = float(exchanger.get("Q", 0.0))
        area = float(exchanger.get("area", 0.0))
        if q <= 1e-6 or area <= 1e-6:
            continue
        tac += float(pyo.value(model.UNITC))
        kind = exchanger.get("type")
        if kind == "HU":
            tac += q * float(pyo.value(model.HUCOST))
            coefficient = float(pyo.value(model.HUCOEFF))
        elif kind == "CU":
            tac += q * float(pyo.value(model.CUCOST))
            coefficient = float(pyo.value(model.CUCOEFF))
        else:
            coefficient = float(pyo.value(model.ACOEFF))
        tac += coefficient * area**exponent
    return tac


def _solve_with_niso_ipopt(
    struct: Dict[Tuple[str, str], int],
    example_id: Union[int, str],
    split: int = 3,
    time_limit: float = 60.0,
    return_diag: bool = False,
    flow_eps: float = 0.0,
):
    data = load_from_compare_example(example_id, SPLIT=split)
    try:
        retry_count = max(
            1,
            min(3, int(os.environ.get("LELMIN_HEN_NISO_RETRIES", "2"))),
        )
    except ValueError:
        retry_count = 2
    try:
        scip_threads = max(1, int(os.environ.get("LELMIN_HEN_SCIP_THREADS", "1")))
    except ValueError:
        scip_threads = 1

    warm_start: Dict[str, float] = {}
    attempt_rows: List[Dict[str, Any]] = []
    last_reason = "SCIP did not return a usable solution"
    last_diag: Dict[str, Any] = {}
    # SCIP's explicit infeasible termination is treated as a proof for the
    # fixed discrete topology. Local or ambiguous infeasibility remains
    # retryable and is classified as a numerical failure.
    physical_terms = {pyo.TerminationCondition.infeasible}

    for attempt_index in range(retry_count):
        model = build_cmu_synheat_niso_minlp(data)
        fixed_diag = _apply_structure_and_guards(
            model,
            struct,
            flow_eps=flow_eps,
        )
        _seed_model(model, variant=attempt_index)
        if warm_start:
            _apply_warm_start(model, warm_start)
        opt = pyo.SolverFactory("scip")
        if opt is None:
            res = (None, "numerical_failure: scip solver unavailable")
            return res if not return_diag else (*res, fixed_diag)

        try:
            result = opt.solve(
                model,
                tee=False,
                options={
                    "limits/time": time_limit,
                    "parallel/maxnthreads": scip_threads,
                    "lp/threads": scip_threads,
                },
            )
        except Exception as exc:
            last_reason = f"scip exception: {exc}"
            warm_start = _capture_warm_start(model)
            attempt_rows.append(
                {
                    "attempt": attempt_index + 1,
                    "failure_class": "numerical_failure",
                    "reason": last_reason,
                }
            )
            continue

        term = getattr(result.solver, "termination_condition", None)
        status = getattr(result.solver, "status", None)
        diag = {
            **fixed_diag,
            "termination": str(term),
            "status": str(status),
            "attempt": attempt_index + 1,
        }
        last_diag = diag
        if term in physical_terms:
            last_reason = f"scip termination={term} status={status}"
            attempt_rows.append(
                {
                    "attempt": attempt_index + 1,
                    "failure_class": "physical_infeasible",
                    "reason": last_reason,
                }
            )
            diag["attempts"] = attempt_rows
            return (
                (None, f"physical_infeasible: {last_reason}")
                if not return_diag
                else (None, f"physical_infeasible: {last_reason}", diag)
            )

        acceptable = {
            pyo.TerminationCondition.optimal,
            getattr(pyo.TerminationCondition, "locallyOptimal", None),
            pyo.TerminationCondition.maxTimeLimit,
        }
        if term not in acceptable:
            last_reason = f"scip termination={term} status={status}"
            warm_start = _capture_warm_start(model)
            attempt_rows.append(
                {
                    "attempt": attempt_index + 1,
                    "failure_class": "numerical_failure",
                    "reason": last_reason,
                }
            )
            continue

        try:
            exchangers, invalid = _extract_and_validate(model)
            diag["exchangers"] = exchangers
            diag["stream_temp"] = _extract_stream_temp(model)
        except (TypeError, ValueError) as exc:
            invalid = f"incumbent unavailable: {exc}"
            exchangers = []
        if invalid:
            last_reason = invalid
            warm_start = _capture_warm_start(model)
            attempt_rows.append(
                {
                    "attempt": attempt_index + 1,
                    "failure_class": "numerical_failure",
                    "reason": invalid,
                }
            )
            continue
        tac = _strict_tac(model, exchangers)
        diag["attempts"] = attempt_rows
        return (
            (float(tac), None)
            if not return_diag
            else (float(tac), None, diag)
        )

    last_diag["attempts"] = attempt_rows
    classified_reason = f"numerical_failure: {last_reason}"
    return (
        (None, classified_reason)
        if not return_diag
        else (None, classified_reason, last_diag)
    )


def evaluate_state(encoded: EncodedState, example_id: Union[int, str] = 1, debug: bool = False) -> Dict[str, Any]:
    diag = {} if debug else None
    data = UnpackData(example().data(example_id))
    columns = _columns(data)
    values = _decode_state(encoded, columns, data.Stage_Num)
    struct = _build_struct(values, columns, data.Stage_Num)
    if debug:
        diag["columns"] = columns
        diag["state_vector"] = values
        diag["struct"] = struct

    completeness = _integrity_check(struct, data.idx_i, data.idx_j, data.Nmin_max)
    if completeness == 0:
        return {
            "feasible": False,
            "tac": None,
            "reason": "structure does not cover all streams or Nmin not met",
            "failure_class": "physical_infeasible",
            "columns": columns,
            "state_vector": values,
            "structure": struct,
            "diagnostics": diag if debug else None,
        }

    if debug:
        tac, reason, fixed_diag = _solve_with_niso_ipopt(struct, example_id, split=3, time_limit=60.0, return_diag=True)
        diag = diag or {}
        diag["fixed_binaries"] = fixed_diag
    else:
        tac, reason = _solve_with_niso_ipopt(struct, example_id, split=3, time_limit=60.0, return_diag=False)

    if tac is None:
        if reason and reason.startswith("numerical_failure:"):
            failure_class = "numerical_failure"
        elif reason and reason.startswith("physical_infeasible:"):
            failure_class = "physical_infeasible"
        else:
            failure_class = None
        physical_markers = (
            "infeasible",
            "invalid ",
            "negative ",
            "nonpositive ",
            "out of bounds",
            "EMAT violation",
            "DT mismatch",
        )
        if failure_class is None:
            failure_class = (
                "physical_infeasible"
                if reason
                and any(marker.lower() in reason.lower() for marker in physical_markers)
                else "numerical_failure"
            )
        return {
            "feasible": False,
            "tac": None,
            "reason": reason or "solver returned infeasible network",
            "failure_class": failure_class,
            "columns": columns,
            "state_vector": values,
            "structure": struct,
            "diagnostics": diag if debug else None,
        }
    return {
        "feasible": True,
        "tac": float(tac),
        "structure": struct,
        "state_vector": values,
        "compressed_state": sum(k * ((data.Stage_Num + 1) ** i) for i, k in enumerate(values) if 0 < k <= data.Stage_Num),
        "columns": columns,
        "diagnostics": diag if debug else None,
    }


evaluate_encoded_structure = evaluate_state
