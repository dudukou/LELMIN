"""Substitute corrected S3–S5 networks into the original nonlinear SWS equations."""

from __future__ import annotations

from collections import defaultdict
import math

import pyomo.environ as pyo

from ..problems.hen.synheat_gams_NISO import build_cmu_synheat_niso_minlp, load_from_compare_example
from ..problems.hen.thermodynamics import lmtd


def _put(variable, number):
    variable.set_value(float(number), skip_validation=True)


def build_figure_model(record):
    """Build the NISO model with the actual active stages and assign the full point."""
    params = load_from_compare_example(record["instance"], SPLIT=3)
    params.NOK = record["stages_used"]
    m = build_cmu_synheat_niso_minlp(params)
    units = {}
    duties = defaultdict(float)
    for edge in record["exchangers"]:
        h, c, k = edge["hot"], edge["cold"], edge["stage"] or 0
        if (h, c, k) in units:
            raise ValueError("Duplicate exchanger")
        units[h, c, k] = edge
        if k:
            duties[h, k] += edge["q"]
            duties[c, k] += edge["q"]
    for hot, streams in [(True, m.I), (False, m.J)]:
        for s in streams:
            flow = m.FCI[s] if hot else m.FCJ[s]
            temp = m.TIIN[s] if hot else m.TJIN[s]
            utility = units.get((s, "CU", 0) if hot else ("HU", s, 0))
            _put(m.ZCU[s] if hot else m.ZHU[s], int(bool(utility)))
            _put(m.QC[s] if hot else m.QH[s], utility["q"] if utility else 0)
            order = range(1, params.NOK + 1) if hot else range(params.NOK, 0, -1)
            for k in order:
                q = duties[s, k]
                _put(m.FH0[s, k] if hot else m.FC0[s, k], 0 if q else flow)
                temp += (-1 if hot else 1) * q / flow
                _put(m.THB[s, k + 1] if hot else m.TCB[s, k], temp)
    for key in m.Z:
        h, c, k = key
        edge = units.get(key)
        _put(m.Z[key], int(bool(edge)))
        _put(m.Q[key], edge["q"] if edge else 0)
        _put(m.FH[key], edge["hot_branch_cp"] if edge else 0)
        _put(m.FC[key], edge["cold_branch_cp"] if edge else 0)
        _put(m.TH[key], edge["hot_out"] if edge else m.THB[h, k].value)
        _put(m.TC[key], edge["cold_out"] if edge else m.TCB[c, k + 1].value)
        _put(m.DT1[key], edge["left_delta"] if edge else params.TMAPP)
        _put(m.DT2[key], edge["right_delta"] if edge else params.TMAPP)
    return m


def _residual(obj, raw, lb, ub):
    if raw is None or not math.isfinite(raw):
        raise ValueError(f"Missing or nonfinite value for {obj.name}")
    return max(
        0.0,
        pyo.value(lb) - raw if lb is not None else 0.0,
        raw - pyo.value(ub) if ub is not None else 0.0,
    )


def check_native(record):
    """Validate the NISO equations and strict LMTD cost without solving a search."""
    m = build_figure_model(record)
    max_bound = 0.0
    for var in m.component_data_objects(pyo.Var, active=True):
        if var.is_binary() and var.value not in (0, 1):
            raise ValueError(f"Invalid binary variable {var.name}")
        max_bound = max(max_bound, _residual(var, var.value, var.lb, var.ub))
    max_violation = max(
        _residual(c, pyo.value(c.body), c.lower, c.upper)
        for c in m.component_data_objects(pyo.Constraint, active=True)
    )
    if max(max_bound, max_violation) > 1e-7:
        raise ValueError(f"{record['instance']} violates the SWS equations or bounds")

    # The optimizer uses a smoothed expression. Recompute the reported cost with exact LMTD.
    tac = 0.0
    for edge in record["exchangers"]:
        h, c, k, q = edge["hot"], edge["cold"], edge["stage"], edge["q"]
        if h == "HU":
            d1, d2 = m.THUIN - m.TJOUT[c], m.THUOUT - m.TCB[c, 1].value
            overall = pyo.value(m.UHU[c])
            tac += m.HUCOST * q
        elif c == "CU":
            d1, d2 = m.THB[h, record["stages_used"] + 1].value - m.TCUOUT, m.TIOUT[h] - m.TCUIN
            overall = pyo.value(m.UCU[h])
            tac += m.CUCOST * q
        else:
            d1 = m.THB[h, k].value - m.TC[h, c, k].value
            d2 = m.TH[h, c, k].value - m.TCB[c, k + 1].value
            overall = pyo.value(m.UHC[h, c])
        area = q / (overall * lmtd(d1, d2))
        if abs(area - edge["area"]) > 1e-7:
            raise ValueError("SWS exchanger area mismatch")
        tac += m.UNITC + m.ACOEFF * area**m.AEXP
    if not math.isfinite(tac) or abs(tac - record["objective"]) > 1e-5:
        raise ValueError("Strict SWS cost mismatch")
    return dict(
        constraints=m.nconstraints(),
        variables=m.nvariables(),
        max_bound_error=max_bound,
        max_constraint_error=max_violation,
        strict_tac=tac,
    )
