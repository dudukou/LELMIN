"""Recompute the corrected, separately optimized S3–S5 networks from CSV.

Use Python 3.10+ with only the standard library.
"""

import csv
import json
import math
from pathlib import Path

DATA = Path(__file__).resolve().parent
TARGETS = {"H10C10": 1705387.47, "H13C7": 1394709.32, "H22C17": 1814511.90}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def close(actual, reference, label, tol=1e-6):
    reference = float(reference)
    check(
        math.isfinite(actual)
        and math.isfinite(reference)
        and math.isclose(actual, reference, rel_tol=1e-10, abs_tol=tol),
        f"{label} expected {reference}, got {actual}",
    )


def number(row, key):
    value = float(row[key])
    check(math.isfinite(value), f"Invalid {key}")
    return value


def read_table(directory, name):
    with (Path(directory) / name).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def verify_network(net, records, units):
    name = net["network"]
    streams = {r["stream"]: r for r in records}
    check(len(streams) == len(records), "Duplicate streams")
    stages = int(net["stages"])
    limits = {"H10C10": (10, 10), "H13C7": (13, 7), "H22C17": (22, 17)}
    nh, nc = limits[name]
    expected = {f"H{n + 1}" for n in range(nh)} | {f"C{n + 1}" for n in range(nc)} | {"HU", "CU"}
    check(streams.keys() == expected, "Missing or unknown streams")
    corrections = {
        "H10C10": [("C10", "CP_kW_per_K", 30)],
        "H13C7": [("H2", "film_kW_per_m2_K", 0.06)],
        "H22C17": [("C1", "supply_degC", 40), ("C2", "CP_kW_per_K", 35)],
    }
    for stream, field, value in corrections[name]:
        close(number(streams[stream], field), value, stream + " " + field)
    close(number(net, "EMAT_K"), 1.0, "EMAT")
    check(len(units) == {"H10C10": 22, "H13C7": 21, "H22C17": 38}[name], "Unexpected unit count")
    check(stages == {"H10C10": 2, "H13C7": 9, "H22C17": 3}[name], "Unexpected stage count")
    pairs = set()
    counts = {"process_units": 0, "heaters": 0, "coolers": 0}
    for u in units:
        h, c, k = u["hot"], u["cold"], int(u["stage"])
        check(
            h in streams and h.startswith("H") and c in streams and c.startswith("C"),
            "Invalid hot/cold pair",
        )
        check((h, c, k) not in pairs, "Duplicated match within stage")
        pairs.add((h, c, k))
        check(number(u, "Q_kW") > 0, "Nonpositive duty")
        utility = h == "HU" or c == "CU"
        check(not (h == "HU" and c == "CU"), "Utility to utility match")
        check(k == 0 if utility else 1 <= k <= stages, "Invalid utility or process stage")
        counts["heaters" if h == "HU" else "coolers" if c == "CU" else "process_units"] += 1
    for field, value in counts.items():
        close(value, net[field], field)
    check(
        {int(u["stage"]) for u in units if int(u["stage"])} == set(range(1, stages + 1)),
        "Stage count disagrees",
    )
    # Each process stream mixes after every stage. Utilities only follow its last stage.
    heat_errors = []
    for stream, r in streams.items():
        if stream in ("HU", "CU"):
            continue
        is_hot = stream.startswith("H")
        side = "hot" if is_hot else "cold"
        sign = -1 if is_hot else 1
        capacity = number(r, "CP_kW_per_K")
        check(capacity > 0, "Nonpositive stream capacity")
        order = range(1, stages + 1) if is_hot else range(stages, 0, -1)
        temp = number(r, "supply_degC")
        for k in [*order, 0]:
            group = [u for u in units if u[side] == stream and int(u["stage"]) == k]
            if not group:
                continue
            check(k != 0 or len(group) == 1, f"Nonterminal utility for {stream}")
            cp_sum, out = 0.0, 0.0
            for u in group:
                cp = number(u, side + "_branch_CP_kW_per_K")
                check(cp > 0, "Nonpositive branch flow")
                close(cp / capacity, u[side + "_fraction"], stream + " fraction")
                close(temp, u[side + "_in_degC"], stream + " branch inlet")
                branch_out = temp + sign * number(u, "Q_kW") / cp
                close(branch_out, u[side + "_out_degC"], stream + " branch outlet")
                cp_sum += cp
                out += cp * branch_out
            close(cp_sum, capacity, stream + " branch sum")
            temp = out / capacity
        close(temp, r["target_degC"], stream + " final temperature")
        heat_errors.append(abs(temp - number(r, "target_degC")) * capacity)
    totals = dict(total_area_m2=0.0, hot_utility_kW=0.0, cold_utility_kW=0.0, TAC_USD_per_year=0.0)
    minimum = math.inf
    for u in units:
        h, c, q = u["hot"], u["cold"], number(u, "Q_kW")
        for side, stream in [("hot", h), ("cold", c)]:
            if stream in ("HU", "CU"):
                close(number(u, side + "_in_degC"), streams[stream]["supply_degC"], stream + " inlet")
                close(
                    number(u, side + "_out_degC"), streams[stream]["target_degC"], stream + " outlet"
                )
                totals[side + "_utility_kW"] += q
        d1 = number(u, "hot_in_degC") - number(u, "cold_out_degC")
        d2 = number(u, "hot_out_degC") - number(u, "cold_in_degC")
        minimum = min(minimum, d1, d2)
        check(minimum >= number(net, "EMAT_K") - 1e-7, "Terminal approach too small")
        lmtd = d1 if d1 == d2 else (d1 - d2) / math.log1p((d1 - d2) / d2)
        films = [number(streams[s], "film_kW_per_m2_K") for s in (h, c)]
        check(min(films) > 0, "Nonpositive film coefficient")
        overall = 1 / sum(1 / x for x in films)
        area = q / (overall * lmtd)
        fixed = number(net, "a_USD_per_year")
        area_charge = number(net, "b") * area ** number(net, "n")
        utility = sum(
            number(streams[s], "price_USD_per_kW_year") * q for s in (h, c) if s in ("HU", "CU")
        )
        tac = fixed + area_charge + utility
        for column, value in [
            ("dT_1_K", d1),
            ("dT_2_K", d2),
            ("U_kW_per_m2_K", overall),
            ("LMTD_K", lmtd),
            ("area_m2", area),
            ("fixed_USD_per_year", fixed),
            ("area_charge_USD_per_year", area_charge),
            ("utility_USD_per_year", utility),
            ("TAC_USD_per_year", tac),
        ]:
            close(value, u[column], h + " " + c + " " + column)
        totals["total_area_m2"] += area
        totals["TAC_USD_per_year"] += tac
    for key, value in totals.items():
        close(value, net[key], name + " " + key)
    close(minimum, net["min_terminal_difference_K"], name + " minimum approach")
    close(totals["TAC_USD_per_year"], TARGETS[name], name + " TAC to cents", 0.005)
    return dict(
        stages=stages,
        exchangers=len(units),
        minimum_approach_K=minimum,
        max_heat_error_kW=max(heat_errors),
        **totals,
    )


def read_networks(data=DATA):
    expected = {"H10C10": ("8", "S3"), "H13C7": ("9", "S4"), "H22C17": ("10", "S5")}
    streams = read_table(data, "streams.csv")
    check({r["network"] for r in streams} == set(expected), "Stream table contains unknown networks")
    networks = {}
    for net in read_table(data, "networks.csv"):
        name = net["network"]
        check(name not in networks, "Duplicate network")
        check(expected.get(name) == (net["example"], net["figure"]), "Wrong figure or example ID")
        rows = [r for r in streams if r["network"] == name]
        check(
            all((r["example"], r["figure"]) == expected[name] for r in rows),
            "Stream rows belong to different examples",
        )
        units = read_table(data, net["figure"] + "_" + name + ".csv")
        networks[name] = (net, rows, units)
    check(networks.keys() == TARGETS.keys(), "Missing or extra networks")
    return networks


def verify_all(data=DATA):
    return {name: verify_network(*triple) for name, triple in read_networks(data).items()}


if __name__ == "__main__":
    print(json.dumps(verify_all(), indent=2, allow_nan=False))
