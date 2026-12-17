"""Optional heat-duty optimization for networks without split streams."""

from __future__ import annotations

import math
from typing import Any, Iterable, Mapping

import numpy as np

from .instances import example as ExampleData
from .standalone_verify import (
    UnpackData,
    _columns,
    verify_fixed_solution,
)


Pair = tuple[str, str]


def lmtd_vec(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Vectorized strict LMTD matching thermodynamics.lmtd."""
    left = np.asarray(left, dtype=float)
    right = np.asarray(right, dtype=float)
    mean = 0.5 * (left + right)
    centered = (left - right) / (left + right)
    centered_sq = centered * centered
    ok = (centered_sq > 1e-12) & (centered_sq < 1.0)
    out = np.full_like(mean, np.nan)
    corr = (
        1.0
        - centered_sq / 3.0
        - 4.0 * centered_sq * centered_sq / 45.0
        - 44.0 * centered_sq * centered_sq * centered_sq / 945.0
    )
    out[~ok] = mean[~ok] * corr[~ok]
    denom = np.log1p(centered[ok]) - np.log1p(-centered[ok])
    out[ok] = 2.0 * mean[ok] * centered[ok] / denom
    return out


def lmtd_grad(left: np.ndarray, right: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Analytic gradient of LMTD w.r.t. (left, right)."""
    left = np.asarray(left, dtype=float)
    right = np.asarray(right, dtype=float)
    centered = (left - right) / (left + right)
    centered_sq = centered * centered
    ok = (centered_sq > 1e-12) & (centered_sq < 1.0)
    gl = np.full_like(left, 0.5)
    gr = np.full_like(right, 0.5)
    c = centered[ok]
    denom = np.log1p(c) - np.log1p(-c)
    dprime = 2.0 / (1.0 - c * c)
    s = left[ok] + right[ok]
    da = (denom - (left[ok] - right[ok]) * dprime * (2.0 * right[ok]) / (s * s)) / (denom * denom)
    db = (-denom + (left[ok] - right[ok]) * dprime * (2.0 * left[ok]) / (s * s)) / (denom * denom)
    gl[ok] = da
    gr[ok] = db
    return gl, gr


class FixedStructureNLP:
    """Continuous subproblem for a fixed structure, with analytic gradients."""

    def __init__(
        self,
        data: UnpackData,
        structure: Mapping[Pair, int],
        q_min: float = 1e-3,
        emat_margin: float = 1e-6,
    ) -> None:
        self.data = data
        self.structure = dict(structure)
        self.q_min = q_min
        self.emat_margin = emat_margin
        self.emat = float(data.EMAT) + emat_margin

        proc: list[Pair] = []
        hu_colds: list[str] = []
        cu_hots: list[str] = []
        for (h, c), stage in self.structure.items():
            if h == "HU":
                hu_colds.append(c)
            elif c == "CU":
                cu_hots.append(h)
            else:
                proc.append((h, c))
        self.proc = proc
        self.n = len(proc)
        self.hu_colds = sorted(set(hu_colds))
        self.cu_hots = sorted(set(cu_hots))
        self.all_hots = sorted(data.thin)
        self.all_colds = sorted(data.tcin)

        self.duty_h = {
            h: float(data.thin[h] - data.thout[h]) * float(data.fh[h]) for h in self.all_hots
        }
        self.duty_c = {
            c: float(data.tcout[c] - data.tcin[c]) * float(data.fc[c]) for c in self.all_colds
        }
        self.fh = {h: float(data.fh[h]) for h in self.all_hots}
        self.fc = {c: float(data.fc[c]) for c in self.all_colds}

        self.h_stage: dict[Pair, int] = {p: int(structure[p]) for p in proc}
        self.c_stage: dict[Pair, int] = {p: int(structure[p]) for p in proc}
        self._compress()
        self._build_matches()

    # -- cascade compression (mirror FixedHENVerifier.compress) --------------
    def _compress(self) -> None:
        self.h_groups: dict[str, list[int]] = {}
        self.c_groups: dict[str, list[int]] = {}
        for (h, c) in self.proc:
            self.h_groups.setdefault(h, set()).add(self.h_stage[(h, c)])
            self.c_groups.setdefault(c, set()).add(self.c_stage[(h, c)])
        self.h_groups = {h: sorted(s) for h, s in self.h_groups.items()}
        self.c_groups = {c: sorted(s) for c, s in self.c_groups.items()}
        self.zh: dict[Pair, int] = {}
        self.zc: dict[Pair, int] = {}
        for h, stages in self.h_groups.items():
            for idx, stage in enumerate(stages, start=1):
                for (hh, c) in self.proc:
                    if hh == h and self.h_stage[(hh, c)] == stage:
                        self.zh[(hh, c)] = idx
        for c, stages in self.c_groups.items():
            for idx, stage in enumerate(stages, start=1):
                for (h, cc) in self.proc:
                    if cc == c and self.c_stage[(h, cc)] == stage:
                        self.zc[(h, cc)] = idx

    # -- unified match representation -----------------------------------------
    def _build_matches(self) -> None:
        """Each match: q = b + s@qvec, left = bl + A_l@qvec, right = br + A_r@qvec."""
        n = self.n
        self.m_b: list[float] = []
        self.m_s: list[np.ndarray] = []
        self.m_bl: list[float] = []
        self.m_A_l: list[np.ndarray] = []
        self.m_br: list[float] = []
        self.m_A_r: list[np.ndarray] = []
        self.m_R: list[float] = []
        self.m_coef: list[float] = []
        self.m_kind: list[str] = []

        for j, (h, c) in enumerate(self.proc):
            zh = self.zh[(h, c)]
            zc = self.zc[(h, c)]
            A_l = np.zeros(n)
            A_r = np.zeros(n)
            for k, (hk, ck) in enumerate(self.proc):
                if hk == h and self.zh[(hk, ck)] < zh:
                    A_l[k] -= 1.0 / self.fh[h]
                if ck == c and self.zc[(hk, ck)] >= zc:
                    A_l[k] -= 1.0 / self.fc[c]
                if hk == h and self.zh[(hk, ck)] <= zh:
                    A_r[k] -= 1.0 / self.fh[h]
                if ck == c and self.zc[(hk, ck)] >= zc + 1:
                    A_r[k] -= 1.0 / self.fc[c]
            self.m_b.append(0.0)
            self.m_s.append(np.eye(1, n, j).ravel())
            self.m_bl.append(float(self.data.thin[h]) - float(self.data.tcin[c]))
            self.m_A_l.append(A_l)
            self.m_br.append(float(self.data.thin[h]) - float(self.data.tcin[c]))
            self.m_A_r.append(A_r)
            self.m_R.append(1.0 / float(self.data.hh[h]) + 1.0 / float(self.data.hc[c]))
            self.m_coef.append(float(self.data.acoeff))
            self.m_kind.append("proc")

        for c in self.hu_colds:
            s = np.zeros(n)
            for k, (hk, ck) in enumerate(self.proc):
                if ck == c:
                    s[k] = -1.0
            A = np.zeros(n)
            for k, (hk, ck) in enumerate(self.proc):
                if ck == c:
                    A[k] -= 1.0 / self.fc[c]
            # left = thuin - tcout (const), right = thuout - T_c[1]
            self.m_b.append(float(self.duty_c[c]))
            self.m_s.append(s)
            self.m_bl.append(float(self.data.thuin) - float(self.data.tcout[c]))
            self.m_A_l.append(np.zeros(n))
            self.m_br.append(float(self.data.thuout) - float(self.data.tcin[c]))
            self.m_A_r.append(A)
            self.m_R.append(1.0 / float(self.data.hhu) + 1.0 / float(self.data.hc[c]))
            self.m_coef.append(float(self.data.hucoeff))
            self.m_kind.append("hu")

        for h in self.cu_hots:
            s = np.zeros(n)
            for k, (hk, ck) in enumerate(self.proc):
                if hk == h:
                    s[k] = -1.0
            G = len(self.h_groups.get(h, []))
            A = np.zeros(n)
            for k, (hk, ck) in enumerate(self.proc):
                if hk == h:
                    A[k] -= 1.0 / self.fh[h]
            # left = T_h[G] - tcuout, right = thout - tcuin (const)
            self.m_b.append(float(self.duty_h[h]))
            self.m_s.append(s)
            self.m_bl.append(float(self.data.thin[h]) - float(self.data.tcuout))
            self.m_A_l.append(A)
            self.m_br.append(float(self.data.thout[h]) - float(self.data.tcuin))
            self.m_A_r.append(np.zeros(n))
            self.m_R.append(1.0 / float(self.data.hh[h]) + 1.0 / float(self.data.hcu))
            self.m_coef.append(float(self.data.cucoeff))
            self.m_kind.append("cu")

        self.m = len(self.m_kind)
        self.kind_arr = np.array(self.m_kind)
        self.m_s_arr = np.array(self.m_s)           # (m, n)
        self.m_A_l_arr = np.array(self.m_A_l)       # (m, n)
        self.m_A_r_arr = np.array(self.m_A_r)       # (m, n)
        self.m_b_arr = np.array(self.m_b)
        self.m_bl_arr = np.array(self.m_bl)
        self.m_br_arr = np.array(self.m_br)
        self.m_R_arr = np.array(self.m_R)
        self.m_coef_arr = np.array(self.m_coef)

    # -- derived quantities ----------------------------------------------------
    def matches(self, q: np.ndarray) -> dict[str, np.ndarray]:
        qm = self.m_b_arr + self.m_s_arr @ q
        left = self.m_bl_arr + self.m_A_l_arr @ q
        right = self.m_br_arr + self.m_A_r_arr @ q
        lm = lmtd_vec(left, right)
        area = self.m_R_arr * qm / lm
        return {"qm": qm, "left": left, "right": right, "lmtd": lm, "area": area}

    def tac_parts(self, q: np.ndarray) -> dict[str, Any]:
        mt = self.matches(q)
        qm = mt["qm"]
        area = mt["area"]
        n_edges = self.n + len(self.hu_colds) + len(self.cu_hots)
        tac = n_edges * float(self.data.unitc)
        kind = np.array(self.m_kind)
        tac += float(self.data.hucost) * float(np.sum(qm[kind == "hu"]))
        tac += float(self.data.cucost) * float(np.sum(qm[kind == "cu"]))
        tac += float(np.nansum(self.m_coef_arr * (area ** float(self.data.aexp))))
        return {"tac": float(tac), **mt}

    def objective(self, q: np.ndarray) -> float:
        parts = self.tac_parts(q)
        tac = parts["tac"]
        if not math.isfinite(tac):
            return float("inf")
        if np.any(parts["qm"] <= self.q_min) or np.any(parts["left"] <= 0.0) or np.any(parts["right"] <= 0.0):
            return float("inf")
        if np.any(np.abs(self.balance_eq(q)) > 1e-3):
            return float("inf")
        return tac

    def gradient(self, q: np.ndarray) -> np.ndarray:
        mt = self.matches(q)
        qm = mt["qm"]
        left = mt["left"]
        right = mt["right"]
        lm = mt["lmtd"]
        area = mt["area"]
        gl, gr = lmtd_grad(left, right)
        n = self.n
        grad = np.zeros(n)
        kind = np.array(self.m_kind)
        # utility linear costs: HU cost on hu matches, CU cost on cu matches
        for k in range(n):
            # d qm/dq_k for each match
            dqm = self.m_s_arr[:, k]
            dleft = self.m_A_l_arr[:, k]
            dright = self.m_A_r_arr[:, k]
            darea = self.m_R_arr * dqm / lm - self.m_R_arr * qm / (lm * lm) * (gl * dleft + gr * dright)
            area_pow = np.where(area > 0.0, area ** (float(self.data.aexp) - 1.0), 0.0)
            dcost = self.m_coef_arr * float(self.data.aexp) * area_pow * darea
            grad[k] = float(np.nansum(dcost))
            grad[k] += float(self.data.hucost) * float(np.sum(dqm[kind == "hu"]))
            grad[k] += float(self.data.cucost) * float(np.sum(dqm[kind == "cu"]))
        return grad

    # -- constraints ------------------------------------------------------------
    def emat_constraints(self, q: np.ndarray) -> np.ndarray:
        mt = self.matches(q)
        return np.concatenate([mt["left"] - self.emat, mt["right"] - self.emat])

    def emat_jac(self, q: np.ndarray) -> np.ndarray:
        return np.vstack([self.m_A_l_arr, self.m_A_r_arr])

    def balance_ineq(self, q: np.ndarray) -> np.ndarray:
        """Utility loads must stay >= q_min (positive q on every utility edge)."""
        qm = self.m_b_arr + self.m_s_arr @ q
        out = qm[self.kind_arr != "proc"] - self.q_min
        return out

    def balance_ineq_jac(self, q: np.ndarray) -> np.ndarray:
        return self.m_s_arr[self.kind_arr != "proc"]

    def balance_eq(self, q: np.ndarray) -> np.ndarray:
        """Streams without a utility edge must be exactly balanced by process.

        Returns (process duty on stream) - (stream duty); must be 0.
        """
        rows = []
        for h in self.all_hots:
            if h in self.cu_hots:
                continue
            rows.append(sum(float(q[k]) for k, (hk, ck) in enumerate(self.proc) if hk == h) - self.duty_h[h])
        for c in self.all_colds:
            if c in self.hu_colds:
                continue
            rows.append(sum(float(q[k]) for k, (hk, ck) in enumerate(self.proc) if ck == c) - self.duty_c[c])
        return np.array(rows)

    def balance_eq_jac(self, q: np.ndarray) -> np.ndarray:
        n = self.n
        rows = []
        for h in self.all_hots:
            if h in self.cu_hots:
                continue
            row = np.zeros(n)
            for k, (hk, ck) in enumerate(self.proc):
                if hk == h:
                    row[k] = 1.0
            rows.append(row)
        for c in self.all_colds:
            if c in self.hu_colds:
                continue
            row = np.zeros(n)
            for k, (hk, ck) in enumerate(self.proc):
                if ck == c:
                    row[k] = 1.0
            rows.append(row)
        return np.array(rows) if rows else np.zeros((0, n))

    # -- solve -------------------------------------------------------------------
    def balance_eq_rhs(self) -> np.ndarray:
        """Duty vector paired with balance_eq_jac rows (streams without utility edges)."""
        rows = []
        for h in self.all_hots:
            if h not in self.cu_hots:
                rows.append(self.duty_h[h])
        for c in self.all_colds:
            if c not in self.hu_colds:
                rows.append(self.duty_c[c])
        return np.array(rows)

    def feasible(self, q: np.ndarray, tol: float = 1e-4) -> bool:
        mt = self.matches(q)
        if not np.all(np.isfinite(q)) or any(
            not np.all(np.isfinite(mt[name])) for name in ("qm", "left", "right")
        ):
            return False
        if np.any(mt["qm"] <= 0.0):
            return False
        if np.any(mt["left"] < self.emat - tol) or np.any(mt["right"] < self.emat - tol):
            return False
        if np.any(np.abs(self.balance_eq(q)) > tol):
            return False
        if np.any(self.balance_ineq(q) < -tol):
            return False
        return True


    # -- SLP solver (robust for polytope-constrained smooth objective) ---------
    def _linear_constraints(self) -> dict[str, Any]:
        """Return (A_ub, b_ub) for the LP subproblems: A_ub @ d <= b_ub (d = step)."""
        n = self.n
        A_emat = np.vstack([self.m_A_l_arr, self.m_A_r_arr])
        keep_emat = np.any(np.abs(A_emat) > 1e-12, axis=1)
        rows: list[np.ndarray] = []
        ub: list[float] = []
        # EMAT: A_emat @ (q + d) >= lb_emat  ->  -A_emat @ d <= A_emat @ q - lb_emat
        if keep_emat.sum():
            A = -A_emat[keep_emat]
            b = A_emat[keep_emat] @ np.zeros(n)  # placeholder, filled per q
            rows.append((A, "emat"))
        # utility positive: A_util @ (q+d) >= lb_util
        A_util = self.balance_ineq_jac(np.zeros(n))
        keep_util = np.any(np.abs(A_util) > 1e-12, axis=1)
        if keep_util.sum():
            rows.append((-A_util[keep_util], "util"))
        # exact balance: A_eq @ (q+d) = 0 (within tol)
        A_eq = self.balance_eq_jac(np.zeros(n))
        keep_eq = np.any(np.abs(A_eq) > 1e-12, axis=1)
        if keep_eq.sum():
            rows.append((A_eq[keep_eq], "eq"))
            rows.append((-A_eq[keep_eq], "eq"))
        return {"emat": (keep_emat, self.m_A_l_arr, self.m_A_r_arr),
                "util": (keep_util, A_util),
                "eq": (keep_eq, A_eq)}

    def solve_slp(
        self,
        q0: np.ndarray | None = None,
        max_iter: int = 120,
        delta0: float | None = None,
        delta_min: float = 0.05,
        delta_max: float = 500.0,
        tol_step: float = 1e-4,
    ) -> dict[str, Any]:
        from lelmin.scipy_highs import linprog

        n = self.n
        if n == 0:
            q_empty = np.zeros(0)
            mt = self.matches(q_empty)
            if np.any(mt["qm"] <= self.q_min):
                return {"success": False, "q": None, "tac": None, "reason": "utility edge with zero duty"}
            if np.any(mt["left"] <= 0.0) or np.any(mt["right"] <= 0.0):
                return {"success": False, "q": None, "tac": None, "reason": "utility EMAT infeasible"}
            return {"success": True, "q": q_empty, "tac": self.tac_parts(q_empty)["tac"], "iterations": 0}
        if q0 is None:
            q0 = self.redistribute_uniform()
        q = np.clip(np.asarray(q0, dtype=float), self.q_min, None)
        if not self.feasible(q):
            fp = self.feasible_point()
            if fp is None:
                return {"success": False, "q": None, "tac": None, "reason": "structurally infeasible"}
            q = fp

        A_emat = np.vstack([self.m_A_l_arr, self.m_A_r_arr])
        keep_emat = np.any(np.abs(A_emat) > 1e-12, axis=1)
        lb_emat = np.concatenate([self.emat - self.m_bl_arr, self.emat - self.m_br_arr])[keep_emat]
        A_util = self.balance_ineq_jac(q)
        keep_util = np.any(np.abs(A_util) > 1e-12, axis=1)
        lb_util = (self.q_min - self.m_b_arr[self.kind_arr != "proc"])[keep_util]
        A_eq = self.balance_eq_jac(q)
        keep_eq = np.any(np.abs(A_eq) > 1e-12, axis=1)

        def build_lp(qq: np.ndarray, delta: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            A_ub_rows = []
            b_ub_rows = []
            if keep_emat.sum():
                A_ub_rows.append(-A_emat[keep_emat])
                b_ub_rows.append((A_emat[keep_emat] @ qq) - lb_emat)
            if keep_util.sum():
                A_ub_rows.append(-A_util[keep_util])
                b_ub_rows.append((A_util[keep_util] @ qq) - lb_util)
            if keep_eq.sum():
                eq_rhs = self.balance_eq_rhs()[keep_eq] - A_eq[keep_eq] @ qq
                A_ub_rows.append(A_eq[keep_eq])
                b_ub_rows.append(eq_rhs + 1e-4)
                A_ub_rows.append(-A_eq[keep_eq])
                b_ub_rows.append(-eq_rhs + 1e-4)
            A_ub = np.vstack(A_ub_rows) if A_ub_rows else np.zeros((0, n))
            b_ub = np.concatenate(b_ub_rows) if b_ub_rows else np.zeros(0)
            bounds = [(-delta, delta)] * n
            return A_ub, b_ub, bounds

        if delta0 is None:
            delta0 = 0.3 * max(1.0, float(np.max(q)))
        delta = delta0
        obj = self.objective(q)
        history = [obj]
        for it in range(max_iter):
            g = self.gradient(q)
            A_ub, b_ub, bounds = build_lp(q, delta)
            res = linprog(g, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
            if not res.success or res.x is None:
                delta *= 0.5
                if delta < delta_min:
                    break
                continue
            d = res.x
            if np.max(np.abs(d)) < tol_step:
                break
            q_new = q + d
            if not self.feasible(q_new):
                delta *= 0.5
                if delta < delta_min:
                    break
                continue
            obj_new = self.objective(q_new)
            if obj_new < obj - 1e-7:
                q = q_new
                obj = obj_new
                history.append(obj)
                delta = min(delta * 1.25, delta_max)
            else:
                delta *= 0.5
                if delta < delta_min:
                    break
        return {"success": True, "q": q, "tac": float(obj), "iterations": it + 1,
                "history": history}

    def solve(
        self,
        q0: np.ndarray | None = None,
        maxiter: int = 3000,
        gtol: float = 1e-4,
    ) -> dict[str, Any]:
        from scipy.optimize import Bounds, LinearConstraint, minimize

        n = self.n
        if n == 0:
            q_empty = np.zeros(0)
            mt = self.matches(q_empty)
            if np.any(mt["qm"] <= self.q_min):
                return {"success": False, "q": None, "tac": None, "reason": "utility edge with zero duty"}
            if np.any(mt["left"] <= 0.0) or np.any(mt["right"] <= 0.0):
                return {"success": False, "q": None, "tac": None, "reason": "utility EMAT infeasible"}
            return {"success": True, "q": q_empty, "tac": self.tac_parts(q_empty)["tac"], "iterations": 0}
        if q0 is None:
            q0 = self.redistribute_uniform()
        q0 = np.clip(np.asarray(q0, dtype=float), self.q_min, None)

        # EMAT: left >= emat, right >= emat  ->  A @ q >= emat - base
        A_emat = np.vstack([self.m_A_l_arr, self.m_A_r_arr])
        lb_emat = np.concatenate([self.emat - self.m_bl_arr, self.emat - self.m_br_arr])
        keep_emat = np.any(np.abs(A_emat) > 1e-12, axis=1)
        cons = [LinearConstraint(A_emat[keep_emat], lb=lb_emat[keep_emat], ub=np.full(int(keep_emat.sum()), np.inf))]
        # utility positive
        A_util = self.balance_ineq_jac(q0)
        if A_util.shape[0] > 0:
            keep_util = np.any(np.abs(A_util) > 1e-12, axis=1)
            if keep_util.sum() > 0:
                cons.append(LinearConstraint(A_util[keep_util], lb=(self.q_min - self.m_b_arr[self.kind_arr != "proc"])[keep_util], ub=np.full(int(keep_util.sum()), np.inf)))
        # exact balances for streams without utility edges
        A_eq = self.balance_eq_jac(q0)
        if A_eq.shape[0] > 0:
            keep_eq = np.any(np.abs(A_eq) > 1e-12, axis=1)
            if keep_eq.sum() > 0:
                cons.append(LinearConstraint(A_eq[keep_eq], lb=-1e-9, ub=1e-9))
        bounds = Bounds(np.full(n, self.q_min), np.full(n, np.inf))

        starts = [q0]
        uniform = self.redistribute_uniform()
        starts.append(uniform)
        starts.append(0.5 * (q0 + uniform))
        # scale starts
        starts.append(np.clip(2.0 * uniform, self.q_min, None))

        best = None
        for start in starts:
            if not self.feasible(start):
                continue
            try:
                res = minimize(
                    self.objective,
                    start,
                    jac=self.gradient,
                    method="trust-constr",
                    bounds=bounds,
                    constraints=cons,
                    options={"maxiter": maxiter, "gtol": gtol, "verbose": 0},
                )
            except Exception:
                continue
            q = np.clip(res.x, self.q_min, None)
            if not self.feasible(q):
                continue
            tac = self.objective(q)
            if best is None or tac < best["tac"]:
                best = {"q": q, "tac": float(tac), "nit": getattr(res, "nit", 0),
                        "converged": bool(res.success), "message": str(res.message)}
        if best is None:
            return {"success": False, "q": None, "tac": None, "reason": "no feasible iterate"}
        best["success"] = True
        return best


    def solve_best(
        self,
        q0: np.ndarray | None = None,
        max_iter: int = 150,
        n_starts: int = 4,
    ) -> dict[str, Any]:
        """Multi-start SLP: try q0, uniform, feasible point, and perturbations."""
        starts: list[np.ndarray] = []
        if q0 is not None and len(q0) == self.n:
            starts.append(np.clip(np.asarray(q0, dtype=float), self.q_min, None))
        starts.append(self.redistribute_uniform())
        fp = self.feasible_point()
        if fp is not None:
            starts.append(fp)
        base = starts[0] if starts else None
        rng = np.random.default_rng(12345)
        while len(starts) < n_starts and base is not None:
            perturb = base * rng.uniform(0.4, 1.6, size=self.n)
            perturb = np.clip(perturb, self.q_min, None)
            starts.append(perturb)
        best = None
        tried = 0
        for st in starts:
            if st is None or len(st) != self.n:
                continue
            res = self.solve_slp(st, max_iter=max_iter)
            tried += 1
            if res["success"] and (best is None or res["tac"] < best["tac"]):
                best = res
        if best is None:
            return {"success": False, "q": None, "tac": None, "reason": "no feasible start",
                    "tried": tried}
        best["tried"] = tried
        best["success"] = True
        return best

    def feasible_point(self) -> np.ndarray | None:
        """Any feasible q via LP (all constraints linear)."""
        from lelmin.scipy_highs import linprog
        n = self.n
        if n == 0:
            return None
        A_emat = np.vstack([self.m_A_l_arr, self.m_A_r_arr])
        keep_emat = np.any(np.abs(A_emat) > 1e-12, axis=1)
        lb_emat = np.concatenate([self.emat - self.m_bl_arr, self.emat - self.m_br_arr])[keep_emat]
        A_util = self.balance_ineq_jac(np.zeros(n))
        keep_util = np.any(np.abs(A_util) > 1e-12, axis=1)
        lb_util = (self.q_min - self.m_b_arr[self.kind_arr != "proc"])[keep_util]
        A_eq = self.balance_eq_jac(np.zeros(n))
        keep_eq = np.any(np.abs(A_eq) > 1e-12, axis=1)
        A_ub_rows, b_ub_rows = [], []
        if keep_emat.sum():
            A_ub_rows.append(-A_emat[keep_emat])
            b_ub_rows.append(-lb_emat)
        if keep_util.sum():
            A_ub_rows.append(-A_util[keep_util])
            b_ub_rows.append(-lb_util)
        A_ub = np.vstack(A_ub_rows) if A_ub_rows else np.zeros((0, n))
        b_ub = np.concatenate(b_ub_rows) if b_ub_rows else np.zeros(0)
        res = linprog(np.zeros(n), A_ub=A_ub, b_ub=b_ub,
                      A_eq=A_eq[keep_eq] if keep_eq.sum() else None,
                      b_eq=self.balance_eq_rhs()[keep_eq] if keep_eq.sum() else None,
                      bounds=[(self.q_min, None)] * n, method="highs")
        if not res.success or res.x is None:
            return None
        q = np.clip(res.x, self.q_min, None)
        return q if self.feasible(q) else None

    def redistribute_uniform(self) -> np.ndarray:
        """Balance each stream's duty uniformly across its process edges."""
        n = self.n
        q = np.zeros(n)
        if n == 0:
            return q
        counts_h = {h: 0 for h in self.all_hots}
        counts_c = {c: 0 for c in self.all_colds}
        for (h, c) in self.proc:
            counts_h[h] += 1
            counts_c[c] += 1
        for k, (h, c) in enumerate(self.proc):
            share_h = self.duty_h[h] / counts_h[h] if counts_h[h] else 0.0
            share_c = self.duty_c[c] / counts_c[c] if counts_c[c] else 0.0
            q[k] = min(share_h, share_c)
        # fix streams without utility edges: force exact balance via scaling
        q = np.clip(q, self.q_min, None)
        return q


    def structure_q_map(self, q: np.ndarray) -> dict[Pair, float]:
        """Full q map (process + utility) for a q vector, ordered by self.proc."""
        q_map = {pair: float(q[j]) for j, pair in enumerate(self.proc)}
        for c in self.hu_colds:
            q_map[("HU", c)] = self.duty_c[c] - sum(
                float(q[k]) for k, (hk, ck) in enumerate(self.proc) if ck == c
            )
        for h in self.cu_hots:
            q_map[(h, "CU")] = self.duty_h[h] - sum(
                float(q[k]) for k, (hk, ck) in enumerate(self.proc) if hk == h
            )
        return q_map

    def verify(self, q: np.ndarray, case: str) -> dict[str, Any]:
        q_map = {}
        for j, (h, c) in enumerate(self.proc):
            q_map[(h, c)] = float(q[j])
        for c in self.hu_colds:
            q_map[("HU", c)] = float(self.duty_c[c] - sum(float(q[k]) for k, (hk, ck) in enumerate(self.proc) if ck == c))
        for h in self.cu_hots:
            q_map[(h, "CU")] = float(self.duty_h[h] - sum(float(q[k]) for k, (hk, ck) in enumerate(self.proc) if hk == h))
        q_rows = [{"hot": h, "cold": c, "q": v} for (h, c), v in q_map.items() if v > 1e-7]
        return verify_fixed_solution(case, structure=self.structure, q=q_rows)


def structure_from_state(state: Iterable[int], case: str, data: UnpackData | None = None) -> dict[Pair, int]:
    if data is None:
        data = UnpackData(ExampleData().data(case))
    columns = _columns(data)
    out = {}
    for value, pair in zip(state, columns):
        if int(value) > 0:
            out[tuple(pair)] = int(value)
    return out


def state_from_structure(structure: Mapping[Pair, int], case: str, data: UnpackData | None = None) -> list[int]:
    if data is None:
        data = UnpackData(ExampleData().data(case))
    columns = _columns(data)
    index = {tuple(p): i for i, p in enumerate(columns)}
    state = [0] * len(columns)
    for pair, stage in structure.items():
        if stage > 0 and tuple(pair) in index:
            state[index[tuple(pair)]] = int(stage)
    return state
