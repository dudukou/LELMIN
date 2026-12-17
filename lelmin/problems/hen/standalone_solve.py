"""Optimize a fixed stage-wise HEN with non-isothermal mixing and terminal utilities."""

from __future__ import annotations

from collections import defaultdict
import os
import time

import numpy as np
import pyomo.environ as pyo
from scipy.linalg import null_space

from ...scipy_highs import linprog
from .instances import example
from .standalone_verify import UnpackData, _decode_state, state_template, structure_from_state, verify_fixed_solution
from .thermodynamics import lmtd_expression


def has_splits(structure):
    seen = set()
    for (h, c), k in structure.items():
        if h == "HU" or c == "CU":
            continue
        for stream in (h, c):
            if (stream, k) in seen:
                return True
            seen.add((stream, k))
    return False


def _heat_balance(data, pairs):
    """Find a positive heat allocation and coordinates preserving every stream balance."""
    cp = {**data.fh, **data.fc}
    tin = {**data.thin, **data.tcin, "HU": data.thuin, "CU": data.tcuin}
    tout = {**data.thout, **data.tcout}
    loads = {s: cp[s] * abs(tin[s] - tout[s]) for s in cp}
    matrix = np.array([[float(s in pair) for pair in pairs] for s in cp])
    upper = []
    for h, c in pairs:
        margin = tin[h] - tin[c] - data.EMAT
        cap = min(min(loads[s], cp[s] * margin) for s in (h, c) if s in cp)
        if cap <= 0:
            return None
        upper.append((0., cap))
    # Maximize the smallest duty. Mixed outlet temperatures impose no
    # additional linear approach constraint on an individual branch.
    n = len(pairs)
    result = linprog(
        np.r_[np.zeros(n), -1.],
        A_eq=np.c_[matrix, np.zeros(len(cp))], b_eq=list(loads.values()),
        A_ub=np.c_[-np.eye(n), np.ones(n)], b_ub=np.zeros(n),
        bounds=upper + [(0., None)], method="highs",
    )
    if result.status == 2:
        return None
    if not result.success:
        raise ArithmeticError(result.message)
    return result.x[:-1], null_space(matrix)


def _build_model(data, structure, base, basis):
    pairs = list(structure)
    cp = {**data.fh, **data.fc}
    tin = {**data.thin, **data.tcin}
    film = {**data.hh, **data.hc, "HU": data.hhu, "CU": data.hcu}
    model = pyo.ConcreteModel()
    model.move = pyo.Var(range(basis.shape[1]), initialize=0.)
    model.constraints = pyo.ConstraintList()
    model.split = pyo.VarList(bounds=(1e-8, 1.))
    model.delta = pyo.Var(range(len(pairs)), range(2), bounds=(float(data.EMAT), None))
    scale = max(1., float(np.median(base)))
    groups = defaultdict(list)
    duties = []
    for j, (h, c) in enumerate(pairs):
        q = float(base[j]) + scale * sum(
            float(t) * model.move[i] for i, t in enumerate(basis[j]) if abs(t) > 1e-13
        )
        if not pyo.is_constant(q):
            model.constraints.add(q >= 1e-7)
        duties.append(q)
        level = 0 if h == "HU" or c == "CU" else structure[h, c]
        for stream in (h, c):
            if stream in cp:
                groups[stream, level].append(j)

    flows, temps = {}, {}
    for s, total in cp.items():
        hot = s in data.fh
        sign = -1 if hot else 1
        temp = tin[s]
        stages = sorted((k for stream, k in groups if stream == s and k), reverse=not hot)
        for k in stages + [0]:
            indices = groups.get((s, k), [])
            if not indices:
                continue
            fractions = []
            for j in indices:
                fraction = 1.
                if len(indices) > 1:
                    fraction = model.split.add()
                    fraction.value = float(base[j] / sum(base[i] for i in indices))
                    fractions.append(fraction)
                flow = total * fraction
                flows[s, j] = flow
                temps[s, j] = temp, temp + sign * duties[j] / flow
            if fractions:
                model.constraints.add(sum(fractions) == 1)
            # After mixing, the temperature follows the total duty of this stage.
            temp = temp + sign * sum(duties[j] for j in indices) / total

    cost = len(pairs) * data.unitc
    for j, (h, c) in enumerate(pairs):
        hi, ho = temps.get((h, j), (data.thuin, data.thuout))
        ci, co = temps.get((c, j), (data.tcuin, data.tcuout))
        for end, difference in enumerate((hi - co, ho - ci)):
            delta = model.delta[j, end]
            delta.value = max(data.EMAT + 1., pyo.value(difference))
            model.constraints.add(delta == difference)
        mean = lmtd_expression(model.delta[j, 0], model.delta[j, 1], pyo)
        area = duties[j] * (1 / film[h] + 1 / film[c]) / mean
        coefficient = data.hucoeff if h == "HU" else data.cucoeff if c == "CU" else data.acoeff
        price = data.hucost if h == "HU" else data.cucost if c == "CU" else 0.
        cost += price * duties[j] + coefficient * area ** data.aexp
    model.cost = pyo.Objective(expr=cost / 1e5)
    return model, duties, flows


def evaluate_state(encoded, example_id=1, debug=False, solvers=None):
    """Solve one structure and recompute its cost from heat duties and branch flows."""
    if any(name not in {"niso_ipopt", "ipopt"} for name in (solvers or ())):
        raise ValueError("Unsupported HEN solver. Use niso_ipopt.")
    start = time.monotonic()
    data = UnpackData(example().data(example_id))
    template = state_template(example_id)
    columns = template["columns"]
    values = _decode_state(encoded, columns, data.Stage_Num)
    structure = structure_from_state(values, example_id)
    pairs = list(structure)
    attempts = 0

    def finish(feasible, reason=None, failure_class=None, **fields):
        return dict(
            feasible=feasible, reason=reason, failure_class=failure_class,
            solver="niso_ipopt", nlp_attempts=attempts, state_vector=values,
            columns=columns, structure=structure, elapsed_s=time.monotonic() - start,
            tac=fields.pop("tac", None), **fields,
        )

    def prune(inactive):
        return finish(False, "Inactive exchanger", "noncanonical_state",
                      canonical_state_vector=[0 if pair in inactive else v
                                              for pair, v in zip(columns, values)])

    if not pairs or any(v < 0 or v > data.Stage_Num for v in values):
        return finish(False, "Empty structure or invalid stage", "physical_infeasible")
    if not (set(data.fh) | set(data.fc)).issubset({s for pair in pairs for s in pair}):
        return finish(False, "Structure does not cover all streams", "physical_infeasible")
    result = _heat_balance(data, pairs)
    if result is None:
        return finish(False, "Heat-balance or inlet temperature bounds", "physical_infeasible")
    base, basis = result
    if min(base) <= 1e-7:
        return prune({pair for pair, q in zip(pairs, base) if q <= 1e-7})

    duties, flows = base, {}
    if basis.shape[1] or has_splits(structure):
        model, duties, flows = _build_model(data, structure, base, basis)
        solver = pyo.SolverFactory("ipopt")
        options = dict(tol=1e-9, constr_viol_tol=1e-10, bound_relax_factor=0., max_iter=250,
                       acceptable_tol=1e-5, acceptable_iter=2, acceptable_constr_viol_tol=1e-8)
        limit = float(os.environ.get("LELMIN_HEN_KERNEL_TIMEOUT", 0))
        if limit > 0:
            options["max_cpu_time"] = limit
        for _ in range(2):
            attempts += 1
            answer = solver.solve(model, options=options, load_solutions=False)
            if pyo.check_optimal_termination(answer):
                model.solutions.load_from(answer)
                break
            options["hessian_approximation"] = "limited-memory"
        else:
            return finish(False, str(answer.solver.termination_condition), "numerical_failure")

    q_map = {pair: float(pyo.value(q)) for pair, q in zip(pairs, duties)}
    if not all(np.isfinite(q) for q in q_map.values()):
        return finish(False, "Nonfinite heat duty", "numerical_failure")
    inactive = {pair for pair, q in q_map.items() if q < 1e-6}
    if inactive:
        return prune(inactive)
    rows = []
    for j, (h, c) in enumerate(pairs):
        rows.append(dict(
            hot=h, cold=c, q=q_map[h, c],
            hot_branch_cp=pyo.value(flows.get((h, j), data.fh.get(h))),
            cold_branch_cp=pyo.value(flows.get((c, j), data.fc.get(c))),
        ))
    proof = verify_fixed_solution(example_id, state=values, exchangers=rows, emat_tol=1e-7)
    if not proof["feasible"]:
        return finish(False, "Heat balance or approach temperature check failed",
                      "numerical_failure" if attempts else "physical_infeasible")
    return finish(True, tac=proof["tac"], q=q_map, exchangers=proof["exchangers"],
                  stream_temp=proof["stream_temp"])


def state_vector_format(example_id=1):
    template = state_template(example_id)
    return dict(columns=template["columns"], length=template["length"],
                value_range=f"0..{template['max_stage']}",
                description="One stage per match, zero for unused matches.")


def model_info():
    return dict(name="standalone_solve", verification_model=False, solve_arbitrary_state=True,
                kernels={"niso_ipopt": __name__},
                mixing="non-isothermal", utilities="terminal", solver="ipopt")


evaluate_encoded_structure = evaluate_state
