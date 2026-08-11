"""
12-19 这是确定的ISO的求解,截至12-19-22：47 找到了15和16的两个最优解，都是ISO
Minimal, self-contained evaluator for encoded heat-exchanger network states.

Only external dependency is ``core.example`` (plus stdlib). All other logic
from the original core solver is inlined here so callers can do:

    from interface_evaluator import evaluate_state
    res = evaluate_state([1,2,1,0,1,0,0,1], "example1")
    print(res["tac"])

Accepted encoded state formats:
- List/tuple/array aligned to columns (see ``state_template``)
- Compressed int produced by Status.compress() (base max_stage+1)
"""

from typing import Iterable, List, Tuple, Union, Dict, Any
from itertools import chain
from collections import defaultdict, deque

import os
import sys

# allow running as a script without package context
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.append(_THIS_DIR)

from ..instances import example
from ..thermodynamics import ThermodynamicDomainError, lmtd


"""
Minimal, self-contained evaluator for encoded heat-exchanger network states.

Only external dependency is ``core.example`` (plus stdlib). All other logic
from the original core solver is inlined here so callers can do:

    from interface_evaluator import evaluate_state
    res = evaluate_state([1,2,1,0,1,0,0,1], "example1")
    print(res["tac"])

Accepted encoded state formats:
- List/tuple/array aligned to columns (see ``state_template``)
- Compressed int produced by Status.compress() (base max_stage+1)
"""

EncodedState = Union[int, Iterable[int]]
class Numeric:
    def __init__(self, num=0, var=0):
        self.num = num
        self.var = var

    def __repr__(self) -> str:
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

    def is_right(self):
        return self.var < 0

    def solve(self):
        if self.var == 0:
            raise
        st = "r" if self.var < 0 else "l"
        return - self.num / self.var, st

    def value(self, x):
        return float(self.num + self.var * x)


class UnpackData:
    def __init__(self, payload):
        self.thin: dict; self.tcin: dict; self.thout: dict; self.tcout: dict
        self.fh: dict; self.fc: dict; self.hh: dict; self.hc: dict

        self.thin, self.thout, self.hh, self.fh, self.tcin, self.tcout, self.hc, self.fc, \
        self.hucost, self.hucoeff, self.thuin, self.thuout, self.hhu, self.cucost, self.cucoeff, self.tcuin, self.tcuout, self.hcu, \
        self.unitc, self.acoeff, self.aexp, self.EMAT, self.HRAT, *other = payload

        self.idx_i = list(self.thin)
        self.idx_j = list(self.tcin)

        self.all_matches = [(h, c) for h in self.thin for c in self.tcin] \
            + [("HU", c) for c in self.tcin] + [(h, "CU") for h in self.thin]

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

        self.Max_Energy = -1


# ---- Helpers (from core/tools/myfunctools.py) ----
def toplogical_sort(matches: Dict[str, List], enthepy: dict):
    exist = {st: set(sst) for st, sst in matches.items()}

    hu = enthepy["HU"]
    copy_enthepy = enthepy.copy()
    q = dict()
    start = deque([key for key in exist.keys() if len(exist[key]) == 1])
    while start:
        st = start.popleft()
        if not exist[st]:
            if not isinstance(enthepy[st], Numeric) and abs(enthepy[st]) > 1e-3:
                return None
            continue
        for sst in exist[st]:
            break
        h, c = (st, sst) if st[0] == 'H' else (sst, st)
        q[h, c] = enthepy[st]
        exist[st].discard(sst)
        enthepy[st] = 0
        enthepy[sst] -= q[h, c]
        exist[sst].discard(st)
        if len(exist[sst]) == 1:
            start.append(sst)

    for st in matches.keys():
        if st == "HU" or st == "CU":
            continue
        elif st.startswith("H"):
            try:
                eq = copy_enthepy[st] - sum(q[st, c] for c in matches[st])
            except KeyError:
                return None
        else:
            try:
                eq = copy_enthepy[st] - sum(q[h, st] for h in matches[st])
            except KeyError:
                return None

        if isinstance(eq, Numeric):
            hu, _ = eq.solve()
            break

    if not isinstance(hu, Numeric):
        for k, v in q.items():
            if isinstance(v, Numeric):
                q[k] = v.value(hu)

    return q


# ---- Core solver (trimmed from core/model.py and core/solve_model.py) ----
class HENModel(UnpackData):
    def __init__(self, data):
        super().__init__(data)
        self.golden_cut = (5 ** 0.5 + 1) / 2
        self.matches = dict()
        self.last_reason: str = ""

    # structure utilities
    @staticmethod
    def compress(struct: dict):
        zh, zc, zhu, zcu = dict(), dict(), dict(), dict()
        image_set = defaultdict(set)
        for (h, c), k in struct.items():
            if h == "HU":
                zhu[h, c] = 1
            elif c == "CU":
                zcu[h, c] = 1
            else:
                image_set[h].add(k)
                image_set[c].add(k)
                zh[h, c] = k
                zc[c, h] = k
        for k, v in image_set.items():
            image_set[k] = sorted(v)

        image = dict()
        for st, g in image_set.items():
            for idx, k in enumerate(g, start=1):
                image[st, k] = idx

        for (h, c), k in zh.items():
            zh[h, c] = image[h, k]
        for (c, h), k in zc.items():
            zc[c, h] = image[c, k]

        return zh, zc, zhu, zcu

    def update_struct(self, struct: dict):
        self.zh, self.zc, self.zhu, self.zcu = self.compress(struct)
        self.q_idx = {key: i for i, key in enumerate(chain(self.zh.keys(), self.zhu.keys(), self.zcu.keys()))}
        self.q = {key: None for key in self.q_idx}

        self.heat_match = defaultdict(list)
        for a, b in self.q_idx.keys():
            self.heat_match[a].append(b)
            self.heat_match[b].append(a)

        self.gather_split = self.gather()
        self.stream_temp = dict()
        return self.heat_load_solve()

    def gather(self) -> dict:
        arr: Dict[str, List[list]] = dict()
        for h in self.thin.keys():
            arr[h] = []
        for c in self.tcin.keys():
            arr[c] = []

        for h, c in self.zh.keys():
            if self.zh[h, c] > len(arr[h]):
                arr[h] += [[] for _ in range(self.zh[h, c] - len(arr[h]))]
            if self.zc[c, h] > len(arr[c]):
                arr[c] += [[] for _ in range(self.zc[c, h] - len(arr[c]))]
            arr[h][self.zh[h, c] - 1].append(c)
            arr[c][self.zc[c, h] - 1].append(h)
        return arr

    def stream_temperature(self, q=None):
        if q is None:
            q = self.q
        stream_temperature: Dict[str, List] = dict()
        for h in self.thin.keys():
            stream_temperature[h] = [self.thin[h], self.thin[h]]
            for g in self.gather_split[h]:
                stream_temperature[h].append(stream_temperature[h][-1] - sum(q[h, c] for c in g) / self.fh[h])
            if (h, 'CU') in q:
                stream_temperature[h].append(stream_temperature[h][-1] - q[h, 'CU'] / self.fh[h])
        for c in self.tcout.keys():
            stream_temperature[c] = [self.tcout[c]]
            if ('HU', c) in q:
                stream_temperature[c].append(stream_temperature[c][-1] - q['HU', c] / self.fc[c])
            else:
                stream_temperature[c].append(self.tcout[c])
            for g in self.gather_split[c]:
                stream_temperature[c].append(stream_temperature[c][-1] - sum(q[h, c] for h in g) / self.fc[c])
        return stream_temperature

    def heat_load_solve(self):
        for st in self.heat_match.keys():
            self.heat_match[st].sort()
        if self.heat_match != self.matches:
            self.matches = self.heat_match.copy()
            # Allow HU/CU loads to float as a variable so energy deficit can be balanced
            hu = Numeric(var=1)
            enthepy = {"HU": hu, "CU": hu}
            for h in self.thin.keys():
                enthepy[h] = self.fh[h] * (self.thin[h] - self.thout[h])
                enthepy["CU"] += enthepy[h]
            for c in self.tcin.keys():
                enthepy[c] = self.fc[c] * (self.tcout[c] - self.tcin[c])
                enthepy["CU"] -= enthepy[c]
            self.loadfunc = toplogical_sort(self.matches, enthepy)
            if self.loadfunc is None:
                self.last_reason = "topological sort failed (heat load balance)"
            return self.loadfunc

    def update_and_solve(self, hu):
        for key in self.q_idx.keys():
            if isinstance(self.loadfunc[key], Numeric):
                self.q[key] = self.loadfunc[key].value(hu)
            else:
                self.q[key] = self.loadfunc[key]
        return self.cal_TAC()

    def cal_TAC(self) -> float:
        self.stream_temp = self.stream_temperature()
        TAC = 0.0
        for h, c in self.q:
            q_value = float(self.q[h, c])
            if q_value <= 1e-6:
                continue
            TAC += self.unitc
            if h == 'HU':
                U = 1 / self.hhu + 1 / self.hc[c]
                TAC += q_value * self.hucost
                area_coefficient = self.hucoeff
                left = self.thuin - self.stream_temp[c][0]
                right = self.thuout - self.stream_temp[c][1]
            elif c == 'CU':
                U = 1 / self.hh[h] + 1 / self.hcu
                TAC += q_value * self.cucost
                area_coefficient = self.cucoeff
                left = self.stream_temp[h][-2] - self.tcuout
                right = self.stream_temp[h][-1] - self.tcuin
            else:
                U = 1 / self.hh[h] + 1 / self.hc[c]
                area_coefficient = self.acoeff
                left = self.stream_temp[h][self.zh[h, c]] - self.stream_temp[c][self.zc[c, h]]
                right = self.stream_temp[h][self.zh[h, c] + 1] - self.stream_temp[c][self.zc[c, h] + 1]
            delta_T = lmtd(left, right)
            area = U * q_value / delta_T
            TAC += area_coefficient * (area ** self.aexp)
        return TAC

    def Golden_cut(self, lb, ub):
        func = self.update_and_solve
        if (ub - lb) / (lb + 1e-3) <= 1e-3 or abs(lb - ub) <= 1e-3:
            TAC = func((lb + ub) / 2)
        else:
            stopper_golden_E = 1
            x1, y1 = lb, func(lb)
            x2, y2 = ub, func(ub)
            x3 = x1 + (x2 - x1) / self.golden_cut
            y3 = func(x3)
            min_y123 = min(y1, y2, y3)
            if y1 == min_y123:
                x11 = x1 + 1e-3
                y11 = func(x11)
                if y11 > y1:
                    HU = x1
                    TAC = func(x1)
                    stopper_golden_E = 0
                else:
                    x2, y2 = x3, y3
            elif y2 == min_y123:
                x22 = x2 - 1e-3
                y22 = func(x22)
                if y22 > y2:
                    HU = x2
                    TAC = func(x2)
                    stopper_golden_E = 0
                else:
                    x1, y1 = x3, y3

            altcount_golden_E = 1
            while stopper_golden_E > 0:
                if altcount_golden_E == 1:
                    x3 = x1 + (x2 - x1) / self.golden_cut
                    y3 = func(x3)
                    x4 = x2 - (x2 - x1) / self.golden_cut
                    y4 = func(x4)
                    altcount_golden_E += 1
                elif y4 <= y3:
                    x2, y2 = x3, y3
                    x3, y3 = x4, y4
                    x4 = x2 - (x2 - x1) / self.golden_cut
                    y4 = func(x4)
                else:
                    x1, y1 = x4, y4
                    x4, y4 = x3, y3
                    x3 = x1 + (x2 - x1) / self.golden_cut
                    y3 = func(x3)
                if abs(x2 - x1) / (1e-3 + x1) < 1e-3:
                    stopper_golden_E = 0
                    HU = (x1 + x2) / 2
                    TAC = func(HU)
        return TAC

    def Data_pack(self) -> float:
        return self.cal_TAC()

    def __call__(self, struct):
        return self.run(struct)

    def run(self, struct):
        if not self.update_struct(struct):
            return None
        bounder = self.bounder()
        if not bounder:
            if not self.last_reason:
                self.last_reason = "bounder failed (EMAT/heat-balance)"
            return None
        lb, ub = bounder
        if lb < ub:
            lb += min(ub - lb, 1e-5)
            ub -= min(ub - lb, 1e-5)
        return self.Golden_cut(lb, ub)


class HeatExchangerNetwork(HENModel):
    def update_bound(self, Iterator, bound):
        for val in Iterator:
            if isinstance(val, Numeric):
                value, st = val.solve()
                if st == "r":
                    bound[1] = min(value, bound[1])
                else:
                    bound[0] = max(value, bound[0])
            else:
                if val + 1e-5 < 0:
                    self.last_reason = "approach temperature below EMAT"
                    return False
            if bound[0] - bound[1] > 1e-5:
                self.last_reason = "heat-balance bounds infeasible"
                return False
        return bound

    def bounder(self):
        if "HU" not in self.matches:
            bound = [0, 0]
        else:
            u = sum(self.loadfunc["HU", c] for c in self.matches["HU"])
            if not isinstance(u, Numeric):
                bound = [u, u]
            else:
                bound = [0, sum(self.fc[c] * (self.tcout[c] - self.tcin[c]) for c in self.matches["HU"])]

        bound = self.update_bound([v - 0.1 for v in self.loadfunc.values()], bound)
        if not bound:
            return False

        stream_temp = self.stream_temperature(q=self.loadfunc)
        approach = []
        for h, c in self.loadfunc.keys():
            if h == "HU":
                left = self.thuin - stream_temp[c][0]
                right = self.thuout - stream_temp[c][1]
            elif c == "CU":
                left = stream_temp[h][-2] - self.tcuout
                right = stream_temp[h][-1] - self.tcuin
            else:
                left = stream_temp[h][self.zh[h, c]] - stream_temp[c][self.zc[c, h]]
                right = stream_temp[h][self.zh[h, c] + 1] - stream_temp[c][self.zc[c, h] + 1]
            approach.append(left - self.EMAT)
            approach.append(right - self.EMAT)
        bound = self.update_bound(approach, bound)
        return bound

    # 简单的换热器详情导出，供 debug/diagnostics 使用
    def exchanger_details(self) -> List[Dict[str, float]]:
        if not hasattr(self, "stream_temp") or not self.stream_temp:
            self.stream_temp = self.stream_temperature()
        details: List[Dict[str, float]] = []
        for (h, c), qval in self.q.items():
            if h == "HU":
                left = self.thuin - self.stream_temp[c][0]
                right = self.thuout - self.stream_temp[c][1]
                U = 1 / self.hhu + 1 / self.hc[c]
                hot_in = float(self.thuin)
                hot_out = float(self.thuout)
                cold_in = float(self.stream_temp[c][0])
                cold_out = float(self.stream_temp[c][1])
            elif c == "CU":
                left = self.stream_temp[h][-2] - self.tcuout
                right = self.stream_temp[h][-1] - self.tcuin
                U = 1 / self.hh[h] + 1 / self.hcu
                hot_in = float(self.stream_temp[h][-2])
                hot_out = float(self.stream_temp[h][-1])
                cold_in = float(self.tcuin)
                cold_out = float(self.tcuout)
            else:
                left = self.stream_temp[h][self.zh[h, c]] - self.stream_temp[c][self.zc[c, h]]
                right = self.stream_temp[h][self.zh[h, c] + 1] - self.stream_temp[c][self.zc[c, h] + 1]
                U = 1 / self.hh[h] + 1 / self.hc[c]
                hot_in = float(self.stream_temp[h][self.zh[h, c]])
                hot_out = float(self.stream_temp[h][self.zh[h, c] + 1])
                cold_in = float(self.stream_temp[c][self.zc[c, h]])
                cold_out = float(self.stream_temp[c][self.zc[c, h] + 1])
            delta_T = lmtd(left, right)
            area = U * qval / delta_T
            details.append({
                "hot": h,
                "cold": c,
                "q": float(qval),
                "area": float(area),
                "left_delta": float(left),
                "right_delta": float(right),
                "hot_in": hot_in,
                "hot_out": hot_out,
                "cold_in": cold_in,
                "cold_out": cold_out,
            })
        return details


# ---- State handling helpers ----
def _columns(data: UnpackData) -> List[Tuple[str, str]]:
    def valid(h: str, c: str) -> bool:
        if h != 'HU' and c != 'CU':
            if data.tcin[c] + data.EMAT >= data.thin[h]:
                return False
        elif h == 'HU':
            if data.tcin[c] + data.EMAT >= data.thuin:
                return False
        else:
            if data.tcuin + data.EMAT >= data.thin[h]:
                return False
        return True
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


# ---- Public API ----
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
        "value_range": f"0..{max_stage} (use {max_stage+1} as sentinel/block flag)",
        "description": "align each value with columns[i]; non-positive means unused",
    }


def evaluate_state(encoded: EncodedState, example_id: Union[int, str] = 1, debug: bool = False) -> Dict[str, Any]:
    """
    Evaluate an encoded state. If debug=True, returns extra diagnostics on why a structure
    is deemed infeasible (missing streams, topological/heat-balance failure, EMAT/bounds issues).
    """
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
        missing = set(data.idx_i) | set(data.idx_j)
        present = set()
        for h, c in struct:
            if h != "HU":
                present.add(h)
            if c != "CU":
                present.add(c)
        if debug:
            diag["missing_streams"] = sorted(missing - present)
            diag["n_hex"] = len(struct)
        return {
            "feasible": False,
            "tac": None,
            "reason": "structure does not cover all streams or Nmin not met",
            "failure_class": "physical_infeasible",
            "columns": columns,
            "state_vector": values,
            "diagnostics": diag,
        }

    solver = HeatExchangerNetwork(example().data(example_id))
    try:
        tac_val = solver(struct)
    except ThermodynamicDomainError as exc:
        return {
            "feasible": False,
            "tac": None,
            "reason": str(exc),
            "failure_class": "physical_infeasible",
            "columns": columns,
            "state_vector": values,
            "structure": struct,
        }
    if tac_val is None:
        reason = getattr(solver, "last_reason", "solver returned infeasible network")
        resp = {
            "feasible": False,
            "tac": None,
            "reason": reason,
            "failure_class": "physical_infeasible",
            "columns": columns,
            "state_vector": values,
            "structure": struct,
        }
        if debug:
            diag["last_reason"] = reason
            resp["diagnostics"] = diag
        return resp

    exchangers: List[Dict[str, float]] = []
    if debug:
        try:
            exchangers = solver.exchanger_details()
        except Exception as e:  # pragma: no cover
            exchangers = [{"error": f"exchanger_details failed: {e}"}]

    resp = {
        "feasible": True,
        "tac": float(tac_val),
        "structure": struct,
        "state_vector": values,
        "compressed_state": sum(k * ((data.Stage_Num + 1) ** i) for i, k in enumerate(values) if 0 < k <= data.Stage_Num),
        "columns": columns,
    }
    if debug:
        resp["exchangers"] = exchangers
    if debug:
        resp["diagnostics"] = diag
    return resp


# Backward-compatible alias
evaluate_encoded_structure = evaluate_state


if __name__ == "__main__":

    debug = True


    # known_feasible = [0, 0, 0, 3, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 5, 0, 0, 0, 5, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 9, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 5, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 8, 2, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 5, 0, 0, 7, 4, 4, 9, 0, 0, 1, 0, 0, 0, 0, 0, 6, 0, 7, 10, 0, 0, 0]

    # known_feasible = [
    #     0, 1, 0, 2, 0, 0, 0, 0, 0, 0,
    #     0, 0, 0, 1, 0, 0, 0, 0, 0, 0,
    #     0, 0, 0, 0, 0, 0, 0, 0, 1, 0,
    #     0, 0, 0, 0, 0, 0, 0, 0, 0, 1,
    #     0, 0, 0, 0, 0, 1, 1, 0, 0, 0,
    #     0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    #     2, 0, 0, 0, 0, 0, 0, 1, 0, 0,
    #     0, 0, 1, 0, 1, 0, 0, 0, 0, 0,
    #     1, 0, 0, 0, 0, 0, 2, 0, 0, 0,
    #     0, 0, 1, 0, 0, 0, 0, 0, 0, 0,
    #     0, 1, 1, 0, 1, 0, 0, 1, 0, 0,
    #     0, 0, 0, 1, 0, 1, 1, 1, 0, 0
    # ]

    # state=[2, 1, 1, 0, 0, 1, 0, 1]  #example2
    # state=[1, 0, 2, 2, 0, 1, 1, 0]  #example3

    # state=[0, 0, 2, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 5, 5, 5, 5, 5, 0, 0, 0, 0, 0]


    # state=[1, 2, 2, 0, 1, 0, 0, 1]  # example1 (H1-C1, H1-C2, H2-C1, H2-C2, HU-C1, HU-C2, H1-CU, H2-CU)
    state=[0, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 7, 5, 0, 0, 3, 0, 0, 4, 0, 0, 0, 7, 0, 0, 0, 0, 0, 0, 0, 4, 0, 0, 0, 7, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 1, 0, 0, 1, 6, 0, 0, 0, 5]

    res = evaluate_state(state, "example14", debug=debug)
    # state=[0, 0, 0, 2, 0, 10, 0, 0, 7, 2, 2, 1, 2, 1, 2, 0, 7, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 5, 0, 0, 0, 0, 0, 6, 0, 0, 1, 1, 2, 1, 5]
    # res = evaluate_state(state, "example13", debug=debug)



    print("Known feasible for example:")
    print(f"vector={state} -> feasible={res.get('feasible')}, TAC={res.get('tac')}, reason={res.get('reason')}")
    
    if debug:
        print(res.get("exchangers"))



# if __name__ == "__main__":
#     # 已知可行的 example1 状态（此前枚举得到 TAC≈155413）：
#     known_feasible = [1, 2, 2, 0, 1, 0, 0, 1]  # (H1-C1, H1-C2, H2-C1, H2-C2, HU-C1, HU-C2, H1-CU, H2-CU)
#     res = evaluate_state(known_feasible, "example1", debug=True)
#     print("Known feasible for example1:")
#     print(f"vector={known_feasible} -> feasible={res.get('feasible')}, TAC={res.get('tac')}, reason={res.get('reason')}")
#     print(res)



    # # 随机探测若干解作参考
    # test_arrays = [generate_test_array() for _ in range(10)]
    # print("\nRandom probes:")
    # for i, arr in enumerate(test_arrays, 1):
    #     result = evaluate_state(arr, "example1")
    #     print(f"{i:2d}: {arr} -> feasible={result.get('feasible')}, TAC={result.get('tac')}")
