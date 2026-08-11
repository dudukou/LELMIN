"""Fixed-solution verifier for HEN standalone records.

This module verifies a completed HEN solution instead of re-solving the
continuous subproblem.  It accepts a fixed structure/state plus heat loads,
recomputes stream temperatures, exchanger areas, TAC, and constraint residuals
under the data in `instances.py`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import defaultdict
from itertools import chain
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple, Union


_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.append(_THIS_DIR)

try:
    from .instances import example
    from .thermodynamics import (
        ThermodynamicDomainError,
        countercurrent_deltas,
        lmtd,
    )
except ImportError:  # pragma: no cover - script-style fallback
    from instances import example  # type: ignore
    from thermodynamics import (  # type: ignore
        ThermodynamicDomainError,
        countercurrent_deltas,
        lmtd,
    )


Pair = Tuple[str, str]
EncodedState = Union[int, Iterable[int]]


class UnpackData:
    def __init__(self, payload: tuple):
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
        self.Target_TAC = 0.0
        if len(other) == 2:
            self.Nmin_max, self.Stage_Num = other
        else:
            self.Nmin_max, self.Stage_Num, self.Target_TAC = other


def _columns(data: UnpackData) -> List[Pair]:
    def valid(h: str, c: str) -> bool:
        if h != "HU" and c != "CU":
            return data.tcin[c] + data.EMAT < data.thin[h]
        if h == "HU":
            return data.tcin[c] + data.EMAT < data.thuin
        return data.tcuin + data.EMAT < data.thin[h]

    return [(h, c) for h, c in data.all_matches if valid(h, c)]


def _decode_state(encoded: EncodedState, columns: List[Pair], max_stage: int) -> List[int]:
    base = max_stage + 1
    if isinstance(encoded, int):
        values: List[int] = []
        code = encoded
        for _ in columns:
            values.append(code % base)
            code //= base
        return values

    values = [int(v) for v in encoded]
    if len(values) != len(columns):
        raise ValueError(f"Expected {len(columns)} state values, got {len(values)}")
    return values


def _build_struct(values: List[int], columns: List[Pair], max_stage: int) -> Dict[Pair, int]:
    struct: Dict[Pair, int] = {}
    for value, pair in zip(values, columns):
        if value > 0:
            struct[pair] = min(int(value), max_stage)
    return struct


def _parse_pair(value: Any) -> Pair:
    if isinstance(value, tuple) and len(value) == 2:
        return str(value[0]), str(value[1])
    if isinstance(value, list) and len(value) == 2:
        return str(value[0]), str(value[1])
    if isinstance(value, str):
        text = value.strip()
        for sep in ("->", "|", ",", "-"):
            if sep in text:
                left, right = text.split(sep, 1)
                return left.strip(), right.strip()
    raise ValueError(f"Cannot parse pair from {value!r}")


def _pair_to_key(pair: Pair) -> str:
    return f"{pair[0]}-{pair[1]}"


def _normalize_structure(structure: Any) -> Dict[Pair, int]:
    if structure is None:
        return {}

    out: Dict[Pair, int] = {}
    if isinstance(structure, Mapping):
        for pair_raw, stage_raw in structure.items():
            pair = _parse_pair(pair_raw)
            stage = 1 if stage_raw is None else int(stage_raw)
            if stage > 0:
                out[pair] = stage
        return out

    for item in structure:
        if isinstance(item, Mapping):
            pair = (str(item["hot"]), str(item["cold"]))
            stage_raw = item.get("stage", 1)
            stage = 1 if stage_raw is None else int(stage_raw)
        elif isinstance(item, (tuple, list)) and len(item) == 3:
            pair = (str(item[0]), str(item[1]))
            stage = 1 if item[2] is None else int(item[2])
        else:
            raise ValueError(f"Cannot parse structure item {item!r}")
        if stage > 0:
            out[pair] = stage
    return out


def _normalize_q(q_data: Any) -> Dict[Pair, float]:
    if q_data is None:
        return {}

    out: Dict[Pair, float] = {}
    if isinstance(q_data, Mapping):
        for pair_raw, q_raw in q_data.items():
            out[_parse_pair(pair_raw)] = float(q_raw)
        return out

    for item in q_data:
        if isinstance(item, Mapping):
            pair = (str(item["hot"]), str(item["cold"]))
            if "q" in item:
                q_val = item["q"]
            elif "Q" in item:
                q_val = item["Q"]
            else:
                raise ValueError(f"Missing q/Q in item {item!r}")
        elif isinstance(item, (tuple, list)) and len(item) == 3:
            pair = (str(item[0]), str(item[1]))
            q_val = item[2]
        else:
            raise ValueError(f"Cannot parse q item {item!r}")
        out[pair] = float(q_val)
    return out


def state_template(example_id: Union[int, str]) -> Dict[str, Any]:
    data = UnpackData(example().data(example_id))
    columns = _columns(data)
    return {
        "columns": columns,
        "length": len(columns),
        "max_stage": data.Stage_Num,
    }


def structure_from_state(encoded: EncodedState, example_id: Union[int, str]) -> Dict[Pair, int]:
    data = UnpackData(example().data(example_id))
    columns = _columns(data)
    values = _decode_state(encoded, columns, data.Stage_Num)
    return _build_struct(values, columns, data.Stage_Num)


class FixedHENVerifier:
    def __init__(
        self,
        data: UnpackData,
        structure: Mapping[Pair, int],
        q: Mapping[Pair, float],
        recorded_exchangers: Any = None,
        q_tol: float = 1e-7,
    ) -> None:
        self.data = data
        self.structure = dict(structure)
        self.q = {pair: float(value) for pair, value in q.items()}
        self.recorded_exchangers = list(recorded_exchangers or [])
        self.q_tol = q_tol
        self.zh, self.zc, self.zhu, self.zcu = self.compress(self.structure)
        self.q_idx = {
            pair: idx
            for idx, pair in enumerate(chain(self.zh.keys(), self.zhu.keys(), self.zcu.keys()))
        }
        self.gather_split = self.gather()
        self.stream_temp = self.stream_temperature()
        self.recorded_area_errors: List[float] = []
        self.recorded_delta_errors: List[float] = []
        self.recorded_q_errors: List[float] = []
        self.recorded_endpoint_layout_issues: List[str] = []

    @staticmethod
    def compress(struct: Mapping[Pair, int]) -> Tuple[Dict[Pair, int], Dict[Pair, int], Dict[Pair, int], Dict[Pair, int]]:
        zh: Dict[Pair, int] = {}
        zc: Dict[Pair, int] = {}
        zhu: Dict[Pair, int] = {}
        zcu: Dict[Pair, int] = {}
        image_set: Dict[str, set] = defaultdict(set)

        for (h, c), stage in struct.items():
            if h == "HU":
                zhu[h, c] = 1
            elif c == "CU":
                zcu[h, c] = 1
            else:
                image_set[h].add(stage)
                image_set[c].add(stage)
                zh[h, c] = stage
                zc[c, h] = stage

        image: Dict[Tuple[str, int], int] = {}
        for stream, stages in image_set.items():
            for idx, stage in enumerate(sorted(stages), start=1):
                image[stream, stage] = idx

        for (h, c), stage in list(zh.items()):
            zh[h, c] = image[h, stage]
        for (c, h), stage in list(zc.items()):
            zc[c, h] = image[c, stage]
        return zh, zc, zhu, zcu

    def gather(self) -> Dict[str, List[List[str]]]:
        arr: Dict[str, List[List[str]]] = {h: [] for h in self.data.thin}
        arr.update({c: [] for c in self.data.tcin})
        for h, c in self.zh:
            if self.zh[h, c] > len(arr[h]):
                arr[h] += [[] for _ in range(self.zh[h, c] - len(arr[h]))]
            if self.zc[c, h] > len(arr[c]):
                arr[c] += [[] for _ in range(self.zc[c, h] - len(arr[c]))]
            arr[h][self.zh[h, c] - 1].append(c)
            arr[c][self.zc[c, h] - 1].append(h)
        return arr

    def stream_temperature(self) -> Dict[str, List[float]]:
        st: Dict[str, List[float]] = {}
        for h in self.data.thin:
            st[h] = [float(self.data.thin[h]), float(self.data.thin[h])]
            for group in self.gather_split[h]:
                duty = sum(self.q.get((h, c), 0.0) for c in group)
                st[h].append(st[h][-1] - duty / self.data.fh[h])
            if (h, "CU") in self.structure or abs(self.q.get((h, "CU"), 0.0)) > self.q_tol:
                st[h].append(st[h][-1] - self.q.get((h, "CU"), 0.0) / self.data.fh[h])

        for c in self.data.tcin:
            st[c] = [float(self.data.tcout[c])]
            if ("HU", c) in self.structure or abs(self.q.get(("HU", c), 0.0)) > self.q_tol:
                st[c].append(st[c][-1] - self.q.get(("HU", c), 0.0) / self.data.fc[c])
            else:
                st[c].append(float(self.data.tcout[c]))
            for group in self.gather_split[c]:
                duty = sum(self.q.get((h, c), 0.0) for h in group)
                st[c].append(st[c][-1] - duty / self.data.fc[c])
        return st

    def _delta_and_area(self, pair: Pair, q_val: float) -> Dict[str, float]:
        h, c = pair
        if h == "HU":
            left = self.data.thuin - self.stream_temp[c][0]
            right = self.data.thuout - self.stream_temp[c][1]
            overall_resistance = 1 / self.data.hhu + 1 / self.data.hc[c]
            hot_in = float(self.data.thuin)
            hot_out = float(self.data.thuout)
            cold_in = float(self.stream_temp[c][0])
            cold_out = float(self.stream_temp[c][1])
        elif c == "CU":
            left = self.stream_temp[h][-2] - self.data.tcuout
            right = self.stream_temp[h][-1] - self.data.tcuin
            overall_resistance = 1 / self.data.hh[h] + 1 / self.data.hcu
            hot_in = float(self.stream_temp[h][-2])
            hot_out = float(self.stream_temp[h][-1])
            cold_in = float(self.data.tcuin)
            cold_out = float(self.data.tcuout)
        else:
            left = self.stream_temp[h][self.zh[h, c]] - self.stream_temp[c][self.zc[c, h]]
            right = self.stream_temp[h][self.zh[h, c] + 1] - self.stream_temp[c][self.zc[c, h] + 1]
            overall_resistance = 1 / self.data.hh[h] + 1 / self.data.hc[c]
            hot_in = float(self.stream_temp[h][self.zh[h, c]])
            hot_out = float(self.stream_temp[h][self.zh[h, c] + 1])
            cold_in = float(self.stream_temp[c][self.zc[c, h]])
            cold_out = float(self.stream_temp[c][self.zc[c, h] + 1])

        try:
            delta = lmtd(left, right)
        except ThermodynamicDomainError:
            lmtd_value = float("nan")
            area = float("nan")
        else:
            lmtd_value = delta
            area = overall_resistance * q_val / delta

        return {
            "left_delta": float(left),
            "right_delta": float(right),
            "lmtd": float(lmtd_value),
            "area": float(area),
            "hot_in": hot_in,
            "hot_out": hot_out,
            "cold_in": cold_in,
            "cold_out": cold_out,
        }

    def exchanger_details(self) -> List[Dict[str, Any]]:
        if self.recorded_exchangers:
            self.recorded_area_errors = []
            self.recorded_delta_errors = []
            self.recorded_q_errors = []
            self.recorded_endpoint_layout_issues = []
            details = []
            for item in self.recorded_exchangers:
                if not isinstance(item, Mapping):
                    continue
                h = str(item["hot"])
                c = str(item["cold"])
                pair = (h, c)
                q_val = float(item.get("q", item.get("Q", self.q.get(pair, 0.0))))
                if abs(q_val) <= self.q_tol:
                    continue
                if pair not in self.structure:
                    continue

                endpoint_keys = (
                    ("hot_in", "Th_in"),
                    ("hot_out", "Th_out"),
                    ("cold_in", "Tc_in"),
                    ("cold_out", "Tc_out"),
                )
                endpoints: List[float] = []
                for primary, alternate in endpoint_keys:
                    raw = item.get(primary, item.get(alternate))
                    if raw is None:
                        endpoints = []
                        break
                    endpoints.append(float(raw))
                if endpoints:
                    hot_in, hot_out, cold_in, cold_out = endpoints
                    standard_left, standard_right = countercurrent_deltas(
                        hot_in,
                        hot_out,
                        cold_in,
                        cold_out,
                    )
                    legacy_left = hot_in - cold_in
                    legacy_right = hot_out - cold_out
                    recorded_left = item.get("left_delta", item.get("DT1"))
                    recorded_right = item.get("right_delta", item.get("DT2"))
                    if recorded_left is not None and recorded_right is not None:
                        standard_error = abs(float(recorded_left) - standard_left) + abs(
                            float(recorded_right) - standard_right
                        )
                        legacy_error = abs(float(recorded_left) - legacy_left) + abs(
                            float(recorded_right) - legacy_right
                        )
                    else:
                        standard_error = 0.0
                        legacy_error = float("inf")
                    if legacy_error + 1e-8 < standard_error:
                        left, right = legacy_left, legacy_right
                        cold_in, cold_out = cold_out, cold_in
                        endpoint_layout = "legacy_cold_endpoints_swapped"
                        self.recorded_endpoint_layout_issues.append(_pair_to_key(pair))
                    else:
                        left, right = standard_left, standard_right
                        endpoint_layout = "countercurrent"
                else:
                    physical = self._delta_and_area(pair, q_val)
                    left = physical["left_delta"]
                    right = physical["right_delta"]
                    hot_in = physical["hot_in"]
                    hot_out = physical["hot_out"]
                    cold_in = physical["cold_in"]
                    cold_out = physical["cold_out"]
                    endpoint_layout = "recomputed_from_network"

                if h == "HU":
                    resistance = 1.0 / self.data.hhu + 1.0 / self.data.hc[c]
                elif c == "CU":
                    resistance = 1.0 / self.data.hh[h] + 1.0 / self.data.hcu
                else:
                    resistance = 1.0 / self.data.hh[h] + 1.0 / self.data.hc[c]
                try:
                    delta = lmtd(left, right)
                    area = resistance * q_val / delta
                except ThermodynamicDomainError:
                    delta = float("nan")
                    area = float("nan")

                recorded_left = item.get("left_delta", item.get("DT1"))
                recorded_right = item.get("right_delta", item.get("DT2"))
                if recorded_left is not None:
                    self.recorded_delta_errors.append(abs(float(recorded_left) - left))
                if recorded_right is not None:
                    self.recorded_delta_errors.append(abs(float(recorded_right) - right))
                if item.get("area") is not None and math.isfinite(area):
                    self.recorded_area_errors.append(abs(float(item["area"]) - area))
                if pair in self.q:
                    self.recorded_q_errors.append(abs(float(self.q[pair]) - q_val))

                stage_raw = item.get("stage", self.structure.get(pair))
                stage = None if h == "HU" or c == "CU" else int(stage_raw)
                details.append(
                    {
                        "hot": h,
                        "cold": c,
                        "stage": stage,
                        "q": q_val,
                        "area": area,
                        "left_delta": left,
                        "right_delta": right,
                        "lmtd": float(delta),
                        "hot_in": hot_in,
                        "hot_out": hot_out,
                        "cold_in": cold_in,
                        "cold_out": cold_out,
                        "emat_violation": left + 1e-7 < self.data.EMAT or right + 1e-7 < self.data.EMAT,
                        "source": "recomputed_from_recorded_endpoints",
                        "endpoint_layout": endpoint_layout,
                    }
                )
            details.sort(key=lambda x: (x["hot"] == "HU", x["cold"] == "CU", x["hot"], x["cold"]))
            return details

        details: List[Dict[str, Any]] = []
        for pair, q_val in self.q.items():
            if abs(q_val) <= self.q_tol:
                continue
            if pair not in self.structure:
                continue
            detail = self._delta_and_area(pair, q_val)
            h, c = pair
            details.append(
                {
                    "hot": h,
                    "cold": c,
                    "stage": None if h == "HU" or c == "CU" else int(self.structure[pair]),
                    "q": float(q_val),
                    "area": detail["area"],
                    "left_delta": detail["left_delta"],
                    "right_delta": detail["right_delta"],
                    "lmtd": detail["lmtd"],
                    "hot_in": detail["hot_in"],
                    "hot_out": detail["hot_out"],
                    "cold_in": detail["cold_in"],
                    "cold_out": detail["cold_out"],
                    "emat_violation": (
                        detail["left_delta"] + 1e-7 < self.data.EMAT
                        or detail["right_delta"] + 1e-7 < self.data.EMAT
                    ),
                }
            )
        details.sort(key=lambda x: (x["hot"] == "HU", x["cold"] == "CU", x["hot"], x["cold"]))
        return details

    def tac(self, details: Optional[List[Dict[str, Any]]] = None) -> float:
        if details is None:
            details = self.exchanger_details()
        total = len(details) * self.data.unitc
        for item in details:
            h = item["hot"]
            c = item["cold"]
            q_val = float(item["q"])
            if h == "HU":
                total += q_val * self.data.hucost
                area_coefficient = self.data.hucoeff
            elif c == "CU":
                total += q_val * self.data.cucost
                area_coefficient = self.data.cucoeff
            else:
                area_coefficient = self.data.acoeff
            total += area_coefficient * (float(item["area"]) ** self.data.aexp)
        return float(total)

    def heat_balance_errors(self) -> Dict[str, float]:
        errors: Dict[str, float] = {}
        for h in self.data.thin:
            expected = self.data.fh[h] * (self.data.thin[h] - self.data.thout[h])
            actual = sum(q for (hh, _), q in self.q.items() if hh == h)
            errors[h] = float(actual - expected)
        for c in self.data.tcin:
            expected = self.data.fc[c] * (self.data.tcout[c] - self.data.tcin[c])
            actual = sum(q for (_, cc), q in self.q.items() if cc == c)
            errors[c] = float(actual - expected)
        return errors

    def endpoint_errors(self) -> Dict[str, float]:
        errors: Dict[str, float] = {}
        for h in self.data.thin:
            errors[h] = float(self.stream_temp[h][-1] - self.data.thout[h])
        for c in self.data.tcin:
            errors[c] = float(self.stream_temp[c][-1] - self.data.tcin[c])
        return errors

    def verify(
        self,
        expected_tac: Optional[float] = None,
        recorded_stream_temp: Optional[Mapping[str, Iterable[float]]] = None,
    ) -> Dict[str, Any]:
        details = self.exchanger_details()
        tac_value = self.tac(details)
        heat_errors = self.heat_balance_errors()
        endpoint_errors = self.endpoint_errors()
        zero_q_pairs = [
            _pair_to_key(pair)
            for pair, value in self.q.items()
            if pair in self.structure and abs(value) <= self.q_tol
        ]
        missing_q_pairs = [
            _pair_to_key(pair)
            for pair in self.structure
            if pair not in self.q
        ]
        q_not_in_structure = [
            _pair_to_key(pair)
            for pair, value in self.q.items()
            if abs(value) > self.q_tol and pair not in self.structure
        ]
        bad_delta = [
            f"{item['hot']}-{item['cold']}"
            for item in details
            if item["emat_violation"] or item["left_delta"] <= 0 or item["right_delta"] <= 0
        ]

        stream_temp_diff = None
        if recorded_stream_temp is not None:
            max_diff = 0.0
            for stream, values_raw in recorded_stream_temp.items():
                values = [float(v) for v in values_raw]
                calc = self.stream_temp.get(stream)
                if calc is None:
                    max_diff = float("inf")
                    continue
                for idx, value in enumerate(values[: len(calc)]):
                    max_diff = max(max_diff, abs(value - calc[idx]))
            stream_temp_diff = max_diff

        max_heat_balance_error = max((abs(v) for v in heat_errors.values()), default=0.0)
        max_endpoint_error = max((abs(v) for v in endpoint_errors.values()), default=0.0)
        max_recorded_area_error = max(self.recorded_area_errors, default=0.0)
        max_recorded_delta_error = max(self.recorded_delta_errors, default=0.0)
        max_recorded_q_error = max(self.recorded_q_errors, default=0.0)
        nonfinite_areas = [
            f"{item['hot']}-{item['cold']}"
            for item in details
            if not math.isfinite(float(item["area"]))
            or not math.isfinite(float(item["lmtd"]))
            or float(item["area"]) <= 0.0
            or float(item["lmtd"]) <= 0.0
        ]
        tac_error = None if expected_tac is None else float(tac_value - expected_tac)
        feasible = (
            not zero_q_pairs
            and not missing_q_pairs
            and not q_not_in_structure
            and not bad_delta
            and not nonfinite_areas
            and max_heat_balance_error <= 1e-3
            and max_endpoint_error <= 1e-3
        )
        record_consistent = (
            max_recorded_area_error <= 1e-3
            and max_recorded_delta_error <= 1e-5
            and max_recorded_q_error <= 1e-6
        )

        return {
            "feasible": feasible,
            "tac": tac_value,
            "expected_tac": expected_tac,
            "tac_error": tac_error,
            "n_exchangers": len(details),
            "n_structure_edges": len(self.structure),
            "zero_q_pairs": zero_q_pairs,
            "missing_q_pairs": missing_q_pairs,
            "q_not_in_structure": q_not_in_structure,
            "bad_delta_or_emat": bad_delta,
            "nonfinite_area_or_lmtd": nonfinite_areas,
            "max_heat_balance_error": max_heat_balance_error,
            "max_endpoint_error": max_endpoint_error,
            "max_recorded_stream_temp_diff": stream_temp_diff,
            "max_recorded_area_error": max_recorded_area_error,
            "max_recorded_delta_error": max_recorded_delta_error,
            "max_recorded_q_error": max_recorded_q_error,
            "record_consistent": record_consistent,
            "recorded_endpoint_layout_issues": self.recorded_endpoint_layout_issues,
            "heat_balance_errors": heat_errors,
            "endpoint_errors": endpoint_errors,
            "stream_temp": self.stream_temp,
            "exchangers": details,
        }


def verify_fixed_solution(
    example_id: Union[int, str],
    *,
    state: Optional[EncodedState] = None,
    structure: Any = None,
    q: Any = None,
    exchangers: Any = None,
    expected_tac: Optional[float] = None,
    recorded_stream_temp: Optional[Mapping[str, Iterable[float]]] = None,
    q_tol: float = 1e-7,
) -> Dict[str, Any]:
    data = UnpackData(example().data(example_id))
    if structure is None:
        if state is None:
            structure_map = _normalize_structure(exchangers)
        else:
            columns = _columns(data)
            values = _decode_state(state, columns, data.Stage_Num)
            structure_map = _build_struct(values, columns, data.Stage_Num)
    else:
        structure_map = _normalize_structure(structure)

    q_map = _normalize_q(q if q is not None else exchangers)
    verifier = FixedHENVerifier(data, structure_map, q_map, recorded_exchangers=exchangers, q_tol=q_tol)
    result = verifier.verify(expected_tac=expected_tac, recorded_stream_temp=recorded_stream_temp)
    result["example_id"] = str(example_id)
    state_vector = None if state is None else _decode_state(state, _columns(data), data.Stage_Num)
    result["state_vector"] = state_vector
    if state_vector is not None:
        result["canonical_state_vector"] = [
            0
            if pair in structure_map
            and pair in q_map
            and abs(q_map[pair]) <= q_tol
            else int(value)
            for value, pair in zip(state_vector, _columns(data))
        ]
    result["structure"] = [
        {"hot": h, "cold": c, "stage": int(stage)}
        for (h, c), stage in sorted(structure_map.items())
    ]
    result["q"] = [
        {"hot": h, "cold": c, "q": float(value)}
        for (h, c), value in sorted(q_map.items())
    ]
    result["canonical_structure"] = [
        {"hot": h, "cold": c, "stage": int(stage)}
        for (h, c), stage in sorted(structure_map.items())
        if (h, c) not in q_map or abs(q_map[(h, c)]) > q_tol
    ]
    return result


def verify_solution_record(record: Mapping[str, Any]) -> Dict[str, Any]:
    example_id = record.get("example_id", record.get("instance"))
    if example_id is None:
        raise ValueError("solution record is missing example_id/instance")
    expected_tac = record.get("expected_tac")
    if expected_tac is None:
        expected_tac = record.get("objective", record.get("tac"))
    return verify_fixed_solution(
        example_id,
        state=record.get("state_vector") or record.get("state"),
        structure=record.get("structure"),
        q=record.get("q"),
        exchangers=record.get("exchangers"),
        expected_tac=expected_tac,
        recorded_stream_temp=record.get(
            "stream_temp",
            record.get("stream_temperatures"),
        ),
        q_tol=float(record.get("q_tol", 1e-7)),
    )


def _dump_jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _dump_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_dump_jsonable(v) for v in obj]
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return str(obj)
    return obj


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Verify fixed HEN solution JSON files.")
    parser.add_argument("solutions", nargs="+", help="Solution JSON files to verify")
    parser.add_argument("--summary-only", action="store_true", help="Print compact summary")
    args = parser.parse_args(argv)

    outputs = []
    for path in args.solutions:
        with open(path, "r", encoding="utf-8") as fh:
            record = json.load(fh)
        result = verify_solution_record(record)
        outputs.append(
            {
                "path": path,
                "case_name": record.get("case_name"),
                "example_id": result["example_id"],
                "feasible": result["feasible"],
                "tac": result["tac"],
                "expected_tac": result["expected_tac"],
                "tac_error": result["tac_error"],
                "n_exchangers": result["n_exchangers"],
                "zero_q_pairs": result["zero_q_pairs"],
                "max_heat_balance_error": result["max_heat_balance_error"],
                "max_endpoint_error": result["max_endpoint_error"],
                "bad_delta_or_emat": result["bad_delta_or_emat"],
            }
            if args.summary_only
            else result
        )
    print(json.dumps(_dump_jsonable(outputs), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
