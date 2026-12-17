"""Connect independent figure tables to the runnable HEN instances.

Rebuild records from their process data and named matches, never by moving
positions between state vectors. Only the certificate loader reads the figures.
"""

from __future__ import annotations

import json
import math

from ..problems.hen.instances import CORRECTED_CASES, example
from ..problems.hen.standalone_verify import state_template, verify_fixed_solution
from .paths import asset_root


def _encode(case, stages):
    template = state_template(case)
    columns = template["columns"]
    if set(stages).difference(columns):
        raise ValueError(f"Unsupported matches in {case}")
    state = [stages.get(pair, 0) for pair in columns]
    if any(value < 0 or value > template["max_stage"] for value in state):
        raise ValueError(f"Match outside the stage encoding in {case}")
    return state


def corrected_start(case, previous):
    """Project historical process duties, then close each stream at its end."""
    if case not in CORRECTED_CASES:
        raise ValueError("A corrected case is required")
    data = example().data(case)
    old = state_template(case + "_historical")["columns"]
    stage = {
        pair: s
        for pair, s in zip(old, previous["state"], strict=True)
        if s and pair[0] != "HU" and pair[1] != "CU"
    }
    q = {
        (r["hot"], r["cold"]): r["q"] for r in previous["q"] if r["hot"] != "HU" and r["cold"] != "CU"
    }
    if set(q) != set(stage):
        raise ValueError("Historical process matches do not have complete duties")
    for hot, tin in data[0].items():
        remaining = (tin - data[1][hot]) * data[3][hot] - sum(
            duty for (h, _), duty in q.items() if h == hot
        )
        if remaining < -1e-7:
            raise ValueError(f"Excess cooling on {hot}")
        if remaining > 1e-7:
            q[hot, "CU"] = remaining
            stage[hot, "CU"] = data[24]
    for cold, tin in data[4].items():
        remaining = (data[5][cold] - tin) * data[7][cold] - sum(
            duty for (_, c), duty in q.items() if c == cold
        )
        if remaining < -1e-7:
            raise ValueError(f"Excess heating on {cold}")
        if remaining > 1e-7:
            q["HU", cold] = remaining
            stage["HU", cold] = 1
    state = _encode(case, stage)
    rows = [{"hot": h, "cold": c, "q": value} for (h, c), value in sorted(q.items())]
    checked = verify_fixed_solution(case, state=state, q=rows)
    if not checked["feasible"]:
        raise ValueError(f"Cannot verify corrected initial state {case}")
    return dict(dataset="corrected", state=state, q=rows, tac=checked["tac"])


def _check_params(case, net, rows):
    """Cross-check every CSV input with the numbers consumed by SI-G."""
    d = example().data(case)
    shift = 273.2 if case == "example8" else 0.0

    def ensure(actual, expected, label):
        if not math.isclose(actual, float(expected), rel_tol=0, abs_tol=1e-8):
            raise ValueError(f"{case} {label} disagrees with the figure inputs")

    if {row["stream"] for row in rows} != set(d[0]) | set(d[4]) | {"HU", "CU"}:
        raise ValueError(f"{case} stream IDs differ")
    for row in rows:
        stream = row["stream"]
        if stream in ("HU", "CU"):
            k = 8 if stream == "HU" else 13
            ensure(d[k], row["price_USD_per_kW_year"], stream)
            ensure(d[k + 1], net["b"], stream)
            tin, tout, film = d[k + 2 : k + 5]
        else:
            k = 0 if stream.startswith("H") else 4
            tin, tout, film, cp = (d[j][stream] for j in range(k, k + 4))
            ensure(cp, row["CP_kW_per_K"], stream)
        ensure(tin - shift, row["supply_degC"], stream)
        ensure(tout - shift, row["target_degC"], stream)
        ensure(film, row["film_kW_per_m2_K"], stream)
    for j, key in [(18, "a_USD_per_year"), (19, "b"), (20, "n"), (21, "EMAT_K")]:
        ensure(d[j], net[key], key)
    return shift


def _record(net, streams, units):
    case = "example" + net["example"]
    shift = _check_params(case, net, streams)
    stages = {}
    exchangers = []
    slots = example().data(case)[24]
    for row in units:
        h, c = row["hot"], row["cold"]
        if (h, c) in stages:
            raise ValueError("A pair occurring twice needs a different state encoding")
        stage = int(row["stage"])
        stages[h, c] = stage or (1 if h == "HU" else slots)
        edge = dict(
            hot=h,
            cold=c,
            stage=stage or None,
            q=float(row["Q_kW"]),
            area=float(row["area_m2"]),
            lmtd=float(row["LMTD_K"]),
            left_delta=float(row["dT_1_K"]),
            right_delta=float(row["dT_2_K"]),
        )
        for side in ("hot", "cold"):
            for direction in ("in", "out"):
                key = f"{side}_{direction}"
                edge[key] = float(row[key + "_degC"]) + shift
            for name, column in [("fraction", "fraction"), ("branch_cp", "branch_CP_kW_per_K")]:
                value = row[f"{side}_{column}"]
                edge[f"{side}_{name}"] = float(value) if value else None
        exchangers.append(edge)

    state = _encode(case, stages)
    objective = float(net["TAC_USD_per_year"])
    verification = verify_fixed_solution(
        case, state=state, exchangers=exchangers, expected_tac=objective
    )
    if (
        not verification["feasible"]
        or not verification["record_consistent"]
        or abs(verification["tac_error"]) > 1e-6
    ):
        raise ValueError(f"Invalid recorded network {case}")
    summary = dict(
        active_exchangers=len(units),
        total_area=float(net["total_area_m2"]),
        process_heat_duty=sum(e["q"] for e in exchangers if e["stage"]),
        hot_utility_duty=float(net["hot_utility_kW"]),
        cold_utility_duty=float(net["cold_utility_kW"]),
        minimum_terminal_difference=float(net["min_terminal_difference_K"]),
        minimum_lmtd=min(e["lmtd"] for e in exchangers),
    )
    return dict(
        schema_version=2,
        problem="hen",
        dataset="corrected",
        instance=case,
        case_name=net["network"],
        figure=net["figure"],
        objective_sense="minimize",
        objective_name="strict_lmtd_tac",
        objective=objective,
        state=state,
        state_length=len(state),
        physical_summary=summary,
        exchangers=exchangers,
        stream_temperatures=verification["stream_temp"],
        scope="Non-isothermal SWS with terminal utilities.",
        temperature_offset_degC_to_model=shift,
        stages_used=int(net["stages"]),
        emat_K=float(net["EMAT_K"]),
    )


def figure_records(root=None):
    from lelmin_assets.benchmarks.hen.corrected.verify_figures import read_networks, verify_network

    directory = (root or asset_root()) / "benchmarks/hen/corrected"
    records, checks = {}, {}
    for name, triple in read_networks(directory).items():
        checks[name] = verify_network(*triple)
        record = _record(*triple)
        records[record["instance"]] = record
    return records, checks


def check_figure_records(root=None, *, native=False):
    base = (root or asset_root()) / "benchmarks/hen"
    expected, checks = figure_records(root)
    for case, record in expected.items():
        stored = json.loads((base / "bks" / (case + ".json")).read_text(encoding="utf-8"))
        if stored != record:
            raise ValueError(f"Stored {case} differs from corrected CSVs and model data")
        if native:
            from .sws_check import check_native

            checks[record["case_name"]]["sws_model"] = check_native(stored)
    return checks
