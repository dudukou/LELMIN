

from __future__ import annotations

from typing import Iterable, List, Tuple, Union, Dict, Any, Optional
from itertools import chain
import math
import os
import sys
import warnings
import logging

import numpy as np

# allow running as a script without package context
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.append(_THIS_DIR)

from ..instances import example
from ..thermodynamics import (
    ThermodynamicDomainError,
    countercurrent_deltas,
    lmtd,
    lmtd_expression,
)

# quiet pyomo/ipopt logging by default
logging.getLogger("pyomo").setLevel(logging.ERROR)
logging.getLogger("pyomo.core").setLevel(logging.ERROR)
logging.getLogger("pyomo.opt").setLevel(logging.ERROR)

try:
    import pyomo.environ as pyo  # type: ignore

    _HAVE_PYOMO = True
except Exception:  # pragma: no cover - optional dependency
    _HAVE_PYOMO = False


EncodedState = Union[int, Iterable[int]]


class Numeric:
    """Kept for backward compatibility with older helpers."""

    def __init__(self, num=0, var=0):
        self.num = num
        self.var = var

    def __repr__(self) -> str:  # pragma: no cover - debugging helper
        if self.var > 0:
            return f"{self.num: .2f} + {self.var}x"
        return f"{self.num:.2f} - {-self.var}x"

    def __add__(self, other):
        if isinstance(other, Numeric):
            if self.var + other.var == 0:
                return self.num + other.num
            return Numeric(self.num + other.num, self.var + other.var)
        return Numeric(self.num + other, self.var)

    __radd__ = __add__

    def __neg__(self):
        return Numeric(-self.num, -self.var)

    def __sub__(self, other):
        return self + (-other)

    def __rsub__(self, other):
        return (-self) + other

    def __mul__(self, other):
        return Numeric(self.num * other, self.var * other)

    __rmul__ = __mul__

    def __truediv__(self, other):
        return self * (1 / other)

    def solve(self):
        if self.var == 0:
            raise ValueError("Numeric has no variable term.")
        st = "r" if self.var < 0 else "l"
        return -self.num / self.var, st

    def value(self, x):
        return float(self.num + self.var * x)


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

        self.all_matches = [
            (h, c) for h in self.thin for c in self.tcin
        ] + [("HU", c) for c in self.tcin] + [(h, "CU") for h in self.thin]

        if isinstance(self.HRAT, tuple):
            self.HRAT_MIN, self.HRAT_MAX = self.HRAT
        else:
            self.HRAT_MIN = self.EMAT
            self.HRAT_MAX = self.HRAT

        self.Target_TAC = 0
        if len(other) == 2:
            self.Nmin_max, self.Stage_Num = other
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


def _build_struct_from_mapping(state: Any, max_stage: int, allowed: set) -> Union[Dict[Tuple[str, str], int], None]:
    def normalize_pair(pair: Any) -> Union[Tuple[str, str], None]:
        if isinstance(pair, tuple) and len(pair) == 2:
            return str(pair[0]), str(pair[1])
        if isinstance(pair, str) and "-" in pair:
            h, c = pair.split("-", 1)
            return h.strip(), c.strip()
        return None

    if isinstance(state, dict):
        items = state.items()
    else:
        try:
            items = list(state)
        except Exception:
            return None

    struct: Dict[Tuple[str, str], int] = {}
    for entry in items:
        if isinstance(entry, tuple) and len(entry) == 3:
            pair, stage_val = entry[:2], entry[2]
        elif isinstance(entry, tuple) and len(entry) == 2:
            pair, stage_val = entry
        else:
            try:
                pair, stage_val = entry
            except Exception:
                continue
        pair_norm = normalize_pair(pair)
        if not pair_norm or pair_norm not in allowed:
            continue
        k = int(stage_val)
        if k <= 0:
            continue
        struct[pair_norm] = min(k, max_stage)
    return struct or None


def _integrity_check(struct: Dict[Tuple[str, str], int], idx_i: List[str], idx_j: List[str], Nmin_max: int) -> int:
    st = set()
    for h, c in struct:
        if h != "HU":
            st.add(h)
        if c != "CU":
            st.add(c)
    if len(struct) >= Nmin_max:
        if len(st) == len(idx_i) + len(idx_j):
            return 2
        return 0
    if len(st) == len(idx_i) + len(idx_j):
        return 1
    return 0


class SynheatNLP(UnpackData):
    """
    Build a synheat-like NLP for a fixed structure and solve with IPOPT.
    The model keeps stage-level balances so non-isothermal mixing and cyclic
    matches are allowed without topological assumptions.
    """

    def __init__(self, data):
        super().__init__(data)
        self.last_reason: str = ""
        self.stream_temp: Dict[str, List[float]] = {}
        self.q: Dict[Tuple[str, str], float] = {}
        self._last_exch_debug: List[Dict[str, float]] = []

    def _bounds_energy(self) -> Tuple[float, float, float, float]:
        # coarse HU/CU bounds; positive to keep solver stable
        qhmax = sum(float(self.fc[j] * (self.tcout[j] - self.tcin[j])) for j in self.tcin)
        qcmax = sum(float(self.fh[i] * (self.thin[i] - self.thout[i])) for i in self.thin)
        return 0.0, max(0.0, qhmax), 0.0, max(0.0, qcmax)

    def _build_model(
        self,
        struct: Dict[Tuple[str, str], int],
        init_variant: int = 0,
        warm_start: Optional[Dict[str, float]] = None,
    ) -> pyo.ConcreteModel:
        if not _HAVE_PYOMO:
            raise ImportError("pyomo is not installed; cannot build NLP.")

        idx_i = list(self.idx_i)
        idx_j = list(self.idx_j)
        idx_k = list(range(1, self.Stage_Num + 1))
        Idx_k = idx_k + [idx_k[-1] + 1]

        ech: Dict[str, float] = {i: float(self.fh[i] * (self.thin[i] - self.thout[i])) for i in idx_i}
        ecc: Dict[str, float] = {j: float(self.fc[j] * (self.tcout[j] - self.tcin[j])) for j in idx_j}
        gammacu: Dict[str, float] = {i: float(self.EMAT + abs(self.thin[i] - self.tcuin)) for i in idx_i}
        gammahu: Dict[str, float] = {j: float(self.EMAT + abs(self.thuin - self.tcin[j])) for j in idx_j}
        gamma: Dict[Tuple[str, str], float] = {}
        for i in idx_i:
            for j in idx_j:
                gamma[i, j] = float(
                    self.EMAT
                    + max(
                        abs(self.tcin[j] - self.thin[i]),
                        abs(self.tcin[j] - self.thout[i]),
                        abs(self.tcout[j] - self.thin[i]),
                        abs(self.tcout[j] - self.thout[i]),
                    )
                )

        model = pyo.ConcreteModel()

        # decision variables (z, zt, zcu, zhu are fixed to structure)
        init_exponents = (1.0, 0.72, 1.38)
        init_exponent = init_exponents[int(init_variant) % len(init_exponents)]

        def _hot_init(i, k):
            frac = (k - 1) / float(self.Stage_Num)
            shaped = frac**init_exponent
            return float(self.thin[i] - (self.thin[i] - self.thout[i]) * shaped)

        def _cold_init(j, k):
            frac = (k - 1) / float(self.Stage_Num)
            shaped = frac**init_exponent
            return float(self.tcout[j] - (self.tcout[j] - self.tcin[j]) * shaped)

        model.th = pyo.Var(
            idx_i,
            Idx_k,
            domain=pyo.NonNegativeReals,
            bounds=lambda m, i, k: (self.thout[i], self.thin[i]),
            initialize=lambda m, i, k: _hot_init(i, k),
        )
        model.tc = pyo.Var(
            idx_j,
            Idx_k,
            domain=pyo.NonNegativeReals,
            bounds=lambda m, j, k: (self.tcin[j], self.tcout[j]),
            initialize=lambda m, j, k: _cold_init(j, k),
        )
        model.q = pyo.Var(idx_i, idx_j, idx_k, domain=pyo.NonNegativeReals)
        model.qc = pyo.Var(idx_i, domain=pyo.NonNegativeReals)
        model.qh = pyo.Var(idx_j, domain=pyo.NonNegativeReals)
        model.dt = pyo.Var(
            idx_i,
            idx_j,
            Idx_k,
            domain=pyo.NonNegativeReals,
            bounds=(float(self.EMAT), float("inf")),
            initialize=float(self.EMAT + 1.0),
        )
        model.dtcu = pyo.Var(
            idx_i,
            domain=pyo.NonNegativeReals,
            bounds=(float(self.EMAT), float("inf")),
            initialize=float(self.EMAT + 1.0),
        )
        model.dthu = pyo.Var(
            idx_j,
            domain=pyo.NonNegativeReals,
            bounds=(float(self.EMAT), float("inf")),
            initialize=float(self.EMAT + 1.0),
        )

        model.z = pyo.Var(idx_i, idx_j, idx_k, within=pyo.Binary)
        model.zt = pyo.Var(idx_i, idx_j, within=pyo.Binary)
        model.zcu = pyo.Var(idx_i, within=pyo.Binary)
        model.zhu = pyo.Var(idx_j, within=pyo.Binary)

        for i in idx_i:
            for j in idx_j:
                for k in idx_k:
                    model.z[i, j, k].fix(1 if struct.get((i, j)) == k else 0)
                model.zt[i, j].fix(1 if (i, j) in struct else 0)
        for j in idx_j:
            model.zhu[j].fix(1 if ("HU", j) in struct else 0)
        for i in idx_i:
            model.zcu[i].fix(1 if (i, "CU") in struct else 0)

        # constraints
        model.teh = pyo.ConstraintList()
        model.tec = pyo.ConstraintList()
        model.eh = pyo.ConstraintList()
        model.ec = pyo.ConstraintList()
        model.eqh = pyo.ConstraintList()
        model.eqc = pyo.ConstraintList()
        model.month = pyo.ConstraintList()
        model.montc = pyo.ConstraintList()
        model.tinh = pyo.ConstraintList()
        model.tinc = pyo.ConstraintList()
        model.logq = pyo.ConstraintList()
        model.logqh = pyo.ConstraintList()
        model.logqc = pyo.ConstraintList()
        model.logdth = pyo.ConstraintList()
        model.logdtc = pyo.ConstraintList()
        model.approach_lb = pyo.ConstraintList()
        model.logdtcu = pyo.ConstraintList()
        model.logdthu = pyo.ConstraintList()

        for i in idx_i:
            model.teh.add((self.thin[i] - self.thout[i]) * self.fh[i] == sum(model.q[i, j, k] for j in idx_j for k in idx_k) + model.qc[i])
            for k in idx_k:
                model.eh.add(self.fh[i] * (model.th[i, k] - model.th[i, k + 1]) == sum(model.q[i, j, k] for j in idx_j))
                model.month.add(model.th[i, k] >= model.th[i, k + 1])
            model.eqc.add(self.fh[i] * (model.th[i, Idx_k[-1]] - self.thout[i]) == model.qc[i])
            model.tinh.add(self.thin[i] == model.th[i, 1])
            model.logqc.add(model.qc[i] <= ech[i] * model.zcu[i])
            model.logdtcu.add(model.dtcu[i] <= model.th[i, Idx_k[-1]] - self.tcuout + (1 - model.zcu[i]) * gammacu[i])

        for j in idx_j:
            model.tec.add((self.tcout[j] - self.tcin[j]) * self.fc[j] == sum(model.q[i, j, k] for i in idx_i for k in idx_k) + model.qh[j])
            for k in idx_k:
                model.ec.add(self.fc[j] * (model.tc[j, k] - model.tc[j, k + 1]) == sum(model.q[i, j, k] for i in idx_i))
                model.montc.add(model.tc[j, k] >= model.tc[j, k + 1])
            model.eqh.add(self.fc[j] * (self.tcout[j] - model.tc[j, 1]) == model.qh[j])
            model.tinc.add(self.tcin[j] == model.tc[j, Idx_k[-1]])
            model.logqh.add(model.qh[j] <= ecc[j] * model.zhu[j])
            model.logdthu.add(model.dthu[j] <= self.thuout - model.tc[j, 1] + (1 - model.zhu[j]) * gammahu[j])
            # enforce HU-cold approach >= EMAT when active
            model.approach_lb.add(self.thuin - self.tcout[j] + gammahu[j] * (1 - model.zhu[j]) >= float(self.EMAT))
            model.approach_lb.add(self.thuout - model.tc[j, 1] + gammahu[j] * (1 - model.zhu[j]) >= float(self.EMAT))

        for i in idx_i:
            for j in idx_j:
                for k in idx_k:
                    model.logq.add(model.q[i, j, k] <= min(ech[i], ecc[j]) * model.z[i, j, k])
                    model.logdth.add(model.dt[i, j, k] <= model.th[i, k] - model.tc[j, k] + gamma[i, j] * (1 - model.z[i, j, k]))
                    model.logdtc.add(model.dt[i, j, k + 1] <= model.th[i, k + 1] - model.tc[j, k + 1] + gamma[i, j] * (1 - model.z[i, j, k]))
                    # enforce hot-cold approach >= EMAT when active
                    model.approach_lb.add(model.th[i, k] - model.tc[j, k] + gamma[i, j] * (1 - model.z[i, j, k]) >= float(self.EMAT))
                    model.approach_lb.add(model.th[i, k + 1] - model.tc[j, k + 1] + gamma[i, j] * (1 - model.z[i, j, k]) >= float(self.EMAT))

        for i in idx_i:
            # enforce hot-CU approach >= EMAT when active
            model.approach_lb.add(model.th[i, Idx_k[-1]] - self.tcuout + gammacu[i] * (1 - model.zcu[i]) >= float(self.EMAT))
            model.approach_lb.add(self.thout[i] - self.tcuin + gammacu[i] * (1 - model.zcu[i]) >= float(self.EMAT))

        qhmin, qhmax, qcmin, qcmax = self._bounds_energy()
        model.HU_limit = pyo.ConstraintList()
        model.HU_limit.add(sum(model.qh[j] for j in idx_j) >= qhmin)
        model.HU_limit.add(sum(model.qh[j] for j in idx_j) <= qhmax + 1e-6)
        model.HU_limit.add(sum(model.qc[i] for i in idx_i) >= qcmin)
        model.HU_limit.add(sum(model.qc[i] for i in idx_i) <= qcmax + 1e-6)

        # The reported TAC uses the exact area expression. A subtractive shift
        # regularizes only the derivative at q=0 and contributes zero cost there.
        EPS_AREA = 1e-6

        def area_cost(area_expr, coefficient):
            return coefficient * (
                (area_expr + EPS_AREA) ** float(self.aexp)
                - EPS_AREA ** float(self.aexp)
            )

        exch_terms = []
        for i in idx_i:
            for j in idx_j:
                k = struct.get((i, j))
                if k is None:
                    continue
                d1 = model.dt[i, j, k]
                d2 = model.dt[i, j, k + 1]
                delta = lmtd_expression(d1, d2, pyo)
                U = 1.0 / float(self.hh[i]) + 1.0 / float(self.hc[j])
                area_expr = U * model.q[i, j, k] / delta
                exch_terms.append(area_cost(area_expr, self.acoeff))
        for j in idx_j:
            if ("HU", j) not in struct:
                continue
            d1 = float(self.thuin) - float(self.tcout[j])
            d2 = model.dthu[j]
            delta = lmtd_expression(d1, d2, pyo)
            U = 1.0 / float(self.hhu) + 1.0 / float(self.hc[j])
            area_expr = U * model.qh[j] / delta
            exch_terms.append(area_cost(area_expr, self.hucoeff))
        for i in idx_i:
            if (i, "CU") not in struct:
                continue
            d1 = model.dtcu[i]
            d2 = float(self.thout[i]) - float(self.tcuin)
            delta = lmtd_expression(d1, d2, pyo)
            U = 1.0 / float(self.hh[i]) + 1.0 / float(self.hcu)
            area_expr = U * model.qc[i] / delta
            exch_terms.append(area_cost(area_expr, self.cucoeff))

        energy_cost = sum(self.hucost * model.qh[j] for j in idx_j) + sum(self.cucost * model.qc[i] for i in idx_i)
        model.obj = pyo.Objective(expr=energy_cost + sum(exch_terms))
        if warm_start:
            for variable in model.component_data_objects(pyo.Var, active=True):
                value = warm_start.get(variable.name)
                if value is None or variable.fixed:
                    continue
                try:
                    variable.set_value(value, skip_validation=True)
                except (TypeError, ValueError):
                    continue
        return model

    def _extract_stream_temps(self, model) -> Dict[str, List[float]]:
        st: Dict[str, List[float]] = {}
        idx_k = list(range(1, self.Stage_Num + 1))
        last_k = self.Stage_Num + 1
        for i in self.idx_i:
            st[i] = [pyo.value(model.th[i, k]) for k in range(1, last_k + 1)]
        for j in self.idx_j:
            st[j] = [pyo.value(model.tc[j, k]) for k in range(1, last_k + 1)]
        return st

    def _calc_TAC(self, struct: Dict[Tuple[str, str], int], model) -> Optional[Tuple[float, List[Dict[str, float]]]]:
        exch: List[Dict[str, float]] = []
        bad = False
        bad_reason = ""

        th = {(i, k): float(pyo.value(model.th[i, k])) for i in self.idx_i for k in range(1, self.Stage_Num + 2)}
        tc = {(j, k): float(pyo.value(model.tc[j, k])) for j in self.idx_j for k in range(1, self.Stage_Num + 2)}

        TAC = 0.0

        q_dict: Dict[Tuple[str, str], float] = {}

        tol = 1e-3  # tolerance for EMAT check to avoid rejecting tiny numerical drift
        q_eps = 1e-6
        area_eps = 1e-6

        for (h, c), stage in struct.items():
            if h == "HU":
                qval = float(pyo.value(model.qh[c]))
                Th_in = float(self.thuin)
                Th_out = float(self.thuout)
                Tc_in = tc[c, 1]
                Tc_out = float(self.tcout[c])
                U = 1.0 / float(self.hhu) + 1.0 / float(self.hc[c])
            elif c == "CU":
                qval = float(pyo.value(model.qc[h]))
                Th_in = th[h, self.Stage_Num + 1]
                Th_out = float(self.thout[h])
                Tc_in = float(self.tcuin)
                Tc_out = float(self.tcuout)
                U = 1.0 / float(self.hh[h]) + 1.0 / float(self.hcu)
            else:
                qval = float(pyo.value(model.q[h, c, stage]))
                Th_in = th[h, stage]
                Th_out = th[h, stage + 1]
                Tc_in = tc[c, stage + 1]
                Tc_out = tc[c, stage]
                U = 1.0 / float(self.hh[h]) + 1.0 / float(self.hc[c])

            # clamp tiny negative q to zero; flag true negatives
            if qval < 0 and qval > -1e-6:
                qval = 0.0
            elif qval < -1e-6:
                bad = True
                bad_reason = "negative heat load"

            left, right = countercurrent_deltas(Th_in, Th_out, Tc_in, Tc_out)
            emat_violate = left < float(self.EMAT) - tol or right < float(self.EMAT) - tol
            if emat_violate:
                bad = True
                bad_reason = "approach temperature below EMAT"

            try:
                delta_T = lmtd(left, right)
            except ThermodynamicDomainError:
                self.last_reason = "invalid LMTD"
                return None

            area = U * qval / delta_T
            if not np.isfinite(area) or area <= 0:
                area = 0.0

            # Skip exchangers that are effectively unused (q≈0 or area≈0)
            if abs(qval) <= q_eps or area <= area_eps:
                q_dict[(h, c)] = 0.0
                continue

            # Fixed unit cost counted only for active exchangers
            TAC += float(self.unitc)
            # Energy costs (utilities)
            if h == "HU":
                TAC += qval * float(self.hucost)
                area_coefficient = float(self.hucoeff)
            elif c == "CU":
                TAC += qval * float(self.cucost)
                area_coefficient = float(self.cucoeff)
            else:
                area_coefficient = float(self.acoeff)
            TAC += area_coefficient * (area ** float(self.aexp))
            exch.append(
                {
                    "hot": h,
                    "cold": c,
                    "stage": None if h == "HU" or c == "CU" else int(stage),
                    "q": qval,
                    "area": float(area),
                    "left_delta": float(left),
                    "right_delta": float(right),
                    "hot_in": float(Th_in),
                    "hot_out": float(Th_out),
                    "cold_in": float(Tc_in),
                    "cold_out": float(Tc_out),
                    "emat_violation": bool(emat_violate),
                }
            )
            q_dict[(h, c)] = qval

        self.q = q_dict
        self.stream_temp = self._extract_stream_temps(model)
        self._last_exch_debug = exch

        TAC = max(float(TAC), 0.0)
        if bad:
            self.last_reason = bad_reason or "approach temperature below EMAT"
            return None
        return TAC, exch

    @staticmethod
    def _warm_start_values(model) -> Dict[str, float]:
        values: Dict[str, float] = {}
        for variable in model.component_data_objects(pyo.Var, active=True):
            try:
                value = float(pyo.value(variable, exception=False))
            except (TypeError, ValueError):
                continue
            if math.isfinite(value):
                values[variable.name] = value
        return values

    @staticmethod
    def _termination_failure_class(term: Any) -> str:
        del term
        # IPOPT is a local NLP solver. Its infeasible/local-infeasible
        # termination does not prove that the fixed topology has no feasible
        # point, so it remains retryable. Physical rejections are made only by
        # deterministic structure/temperature checks outside this classifier.
        return "numerical_failure"

    def solve_state_nlp(
        self,
        struct: Dict[Tuple[str, str], int],
        solver: str = "ipopt",
        solver_options: Optional[Dict[str, Any]] = None,
        tee: bool = False,
    ) -> Dict[str, Any]:
        if not _HAVE_PYOMO:
            return {
                "feasible": False,
                "tac": None,
                "reason": "pyomo not installed",
                "failure_class": "numerical_failure",
            }
        for h, c in struct:
            if (
                h == "HU"
                and float(self.thuin) - float(self.tcout[c]) < float(self.EMAT)
            ):
                return {
                    "feasible": False,
                    "tac": None,
                    "reason": f"HU-{c} violates the hot-end EMAT",
                    "failure_class": "physical_infeasible",
                }
            if (
                c == "CU"
                and float(self.thout[h]) - float(self.tcuin) < float(self.EMAT)
            ):
                return {
                    "feasible": False,
                    "tac": None,
                    "reason": f"{h}-CU violates the cold-end EMAT",
                    "failure_class": "physical_infeasible",
                }
        self._last_exch_debug = []
        default_opts: Dict[str, Any] = {"tol": 1e-9, "print_level": 0}
        if solver_options:
            default_opts.update(solver_options)

        try:
            opt = pyo.SolverFactory(solver)
        except Exception as exc:  # pragma: no cover - solver import failure
            return {
                "feasible": False,
                "tac": None,
                "reason": f"solver factory failed: {exc}",
                "failure_class": "numerical_failure",
            }
        if opt is None:
            return {
                "feasible": False,
                "tac": None,
                "reason": f"solver {solver} unavailable",
                "failure_class": "numerical_failure",
            }

        try:
            retry_count = max(
                1,
                min(5, int(os.environ.get("LELMIN_HEN_NLP_RETRIES", "3"))),
            )
        except ValueError:
            retry_count = 3
        try:
            total_time_limit = float(
                os.environ.get("LELMIN_HEN_KERNEL_TIMEOUT", "0") or 0.0
            )
        except ValueError:
            total_time_limit = 0.0
        per_attempt_time_limit = (
            max(1.0, 0.85 * total_time_limit / retry_count)
            if total_time_limit > 0.0
            else None
        )
        attempts: List[Dict[str, Any]] = []
        warm_start: Dict[str, float] = {}

        for attempt_index in range(retry_count):
            try:
                model = self._build_model(
                    struct,
                    init_variant=attempt_index,
                    warm_start=warm_start if attempt_index > 0 else None,
                )
            except Exception as exc:
                return {
                    "feasible": False,
                    "tac": None,
                    "reason": f"model build failed: {exc}",
                    "failure_class": "numerical_failure",
                    "attempts": attempts,
                }

            attempt_options = dict(default_opts)
            if per_attempt_time_limit is not None:
                attempt_options.setdefault(
                    "max_cpu_time",
                    per_attempt_time_limit,
                )
            if attempt_index > 0 and warm_start:
                attempt_options.setdefault("warm_start_init_point", "yes")
                attempt_options.setdefault("warm_start_bound_push", 1e-6)
                attempt_options.setdefault("warm_start_mult_bound_push", 1e-6)
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    results = opt.solve(model, tee=tee, options=attempt_options)
            except Exception as exc:
                warm_start = self._warm_start_values(model)
                attempts.append(
                    {
                        "attempt": attempt_index + 1,
                        "failure_class": "numerical_failure",
                        "reason": f"solve failed: {exc}",
                    }
                )
                continue

            status = getattr(results.solver, "status", None)
            term = getattr(results.solver, "termination_condition", None)
            if status != pyo.SolverStatus.ok or term not in (
                pyo.TerminationCondition.optimal,
                pyo.TerminationCondition.locallyOptimal,
            ):
                failure_class = self._termination_failure_class(term)
                attempts.append(
                    {
                        "attempt": attempt_index + 1,
                        "status": str(status),
                        "termination": str(term),
                        "failure_class": failure_class,
                    }
                )
                warm_start = self._warm_start_values(model)
                continue

            tac_calc = self._calc_TAC(struct, model)
            if tac_calc is None:
                warm_start = self._warm_start_values(model)
                attempts.append(
                    {
                        "attempt": attempt_index + 1,
                        "status": str(status),
                        "termination": str(term),
                        "failure_class": "numerical_failure",
                        "reason": getattr(
                            self,
                            "last_reason",
                            "post-solve physical validation failed",
                        ),
                    }
                )
                continue
            tac, exch = tac_calc
            return {
                "feasible": True,
                "tac": float(tac),
                "structure": struct,
                "q": self.q,
                "stream_temp": self.stream_temp,
                "exchangers": exch,
                "attempts": attempts,
            }

        return {
            "feasible": False,
            "tac": None,
            "reason": "solver did not converge after finite retries",
            "failure_class": "numerical_failure",
            "attempts": attempts,
        }


# ---- Public API ----
def state_template(example_id: Union[int, str] = 1) -> Dict[str, Any]:
    data = UnpackData(example().data(example_id))
    cols = _columns(data)
    return {"columns": cols, "max_stage": data.Stage_Num, "length": len(cols)}


def evaluate_state(encoded: EncodedState, example_id: Union[int, str] = 1, solver: str = "ipopt", debug: bool = False) -> Dict[str, Any]:
    diag = {} if debug else None
    data = UnpackData(example().data(example_id))
    columns = _columns(data)
    allowed_pairs = set(columns)

    struct = _build_struct_from_mapping(encoded, data.Stage_Num, allowed_pairs)
    values = None
    if struct is None:
        values = _decode_state(encoded, columns, data.Stage_Num)
        struct = _build_struct(values, columns, data.Stage_Num)

    values_for_columns = [struct.get(col, 0) for col in columns]
    if debug:
        diag["columns"] = columns
        diag["state_vector"] = values_for_columns
        diag["structure_source"] = "mapping" if values is None else "vector"
        diag["struct"] = struct

    completeness = _integrity_check(struct, data.idx_i, data.idx_j, data.Nmin_max)
    if completeness == 0:
        missing = set(data.idx_i) | set(data.idx_j)
        present = set()
        for h, c in struct:
            if h != "HU":
                present.add(h)
            if c != "CU":
                present.add(c)
        resp = {
            "feasible": False,
            "tac": None,
            "reason": "structure does not cover all streams or Nmin not met",
            "failure_class": "physical_infeasible",
            "columns": columns,
            "state_vector": values_for_columns,
        }
        if debug:
            diag["missing_streams"] = sorted(missing - present)
            diag["n_hex"] = len(struct)
            resp["diagnostics"] = diag
        return resp

    solver_obj = SynheatNLP(example().data(example_id))
    result = solver_obj.solve_state_nlp(struct, solver=solver)

    deterministic_info = {
        "columns": columns,
        "max_stage": data.Stage_Num,
        "structure": struct,
    }
    if result.get("feasible"):
        resp = {
            "feasible": True,
            "tac": float(result["tac"]),
            "structure": struct,
            "state_vector": values_for_columns,
            "compressed_state": sum(
                k * ((data.Stage_Num + 1) ** i) for i, k in enumerate(values_for_columns) if 0 < k <= data.Stage_Num
            ),
            "columns": columns,
            "deterministic_info": deterministic_info,
        }
        if debug:
            diag["exchangers"] = result.get("exchangers", [])
            diag["q"] = result.get("q", {})
            diag["stream_temp"] = result.get("stream_temp", {})
            resp["diagnostics"] = diag
        return resp

    resp = {
        "feasible": False,
        "tac": None,
        "reason": result.get("reason", "solver returned infeasible network"),
        "failure_class": result.get("failure_class", "numerical_failure"),
        "columns": columns,
        "state_vector": values_for_columns,
        "structure": struct,
        "deterministic_info": deterministic_info,
    }
    if debug:
        diag["last_reason"] = resp["reason"]
        resp["diagnostics"] = diag
    return resp


# Backward-compatible aliases
evaluate_encoded_structure = evaluate_state
evaluate_fixed_structure = evaluate_state


if __name__ == "__main__":  # simple smoke invocation
    tmpl = state_template("example14")
    columns = tmpl["columns"]
    max_stage = tmpl["max_stage"]
    # demo state from previous experiments (non-isothermal)
    state=[0, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 7, 5, 0, 0, 3, 0, 0, 4, 0, 0, 0, 7, 0, 0, 0, 0, 0, 0, 0, 4, 0, 0, 0, 7, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 1, 0, 0, 1, 6, 0, 0, 0, 5]
    struct = _build_struct(state, columns, max_stage)
    solver = SynheatNLP(example().data("example14"))
    res = solver.solve_state_nlp(struct, solver="ipopt")
    print("feasible:", res.get("feasible"), "tac:", res.get("tac"), "reason:", res.get("reason"))
    print(res)
