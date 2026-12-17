"""Budgeted fixed-structure multistart inside every feasible state evaluation.

Uses only instance data, current candidate structure, and its actual solution.
No target states, routes, reference TAC or reference heat duties are consulted.
"""
import time
import numpy as np
from scipy.optimize import minimize
from lelmin.scipy_highs import linprog
from scipy.linalg import qr
from ...problems.hen.fast_qopt import FixedStructureNLP, structure_from_state
from ...problems.hen.standalone_verify import verify_fixed_solution, UnpackData
from ...problems.hen.instances import example


def refine_candidate(case, state, source_q, original_verified, seconds=2.0):
    started = time.monotonic()
    deadline = started + seconds
    data = UnpackData(example().data(case))
    best_q, best_verified = source_q, original_verified
    stats = {'attempts': 0, 'verified': 0, 'improvements': 0, 'budget_exhausted': False}
    for margin in (1e-6, 0.0, -1e-5):
        if time.monotonic() >= deadline:
            stats['budget_exhausted'] = True
            break
        nlp = FixedStructureNLP(data, structure_from_state(state, case, data), emat_margin=margin)
        if nlp.n == 0:
            break
        q0 = np.array([source_q.get(p, 0.0) for p in nlp.proc])
        scale = max(1.0, float(np.max(q0)))
        objective_scale = max(1.0, original_verified['tac'])
        zero = np.zeros(nlp.n)
        ai = np.vstack([nlp.emat_jac(zero), nlp.balance_ineq_jac(zero)])
        bi = np.r_[-nlp.emat_constraints(zero), -nlp.balance_ineq(zero)]
        ae = nlp.balance_eq_jac(zero)
        be = nlp.balance_eq_rhs()
        if len(ae):
            _, _, piv = qr(ae.T, pivoting=True, mode='economic')
            idx = piv[:np.linalg.matrix_rank(ae)]
            ae, be = ae[idx], be[idx]
        starts = [q0]
        rng = np.random.default_rng(20261016)
        for _ in range(3):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            lp = linprog(rng.normal(size=nlp.n), A_ub=-ai, b_ub=-bi,
                         A_eq=ae if len(ae) else None, b_eq=be if len(ae) else None,
                         bounds=[(nlp.q_min, None)] * nlp.n, method='highs',
                         options={'time_limit': remaining})
            if lp.success:
                starts.append(lp.x)
        constraints = [{'type': 'ineq', 'fun': lambda x: (ai @ (x * scale) - bi) / scale,
                        'jac': lambda x: ai}]
        if len(ae):
            constraints.append({'type': 'eq', 'fun': lambda x: (ae @ (x * scale) - be) / scale,
                                'jac': lambda x: ae})

        def callback(x):
            if time.monotonic() >= deadline:
                raise TimeoutError('continuous refinement budget')

        for start in starts:
            if time.monotonic() >= deadline:
                stats['budget_exhausted'] = True
                break
            stats['attempts'] += 1
            try:
                sol = minimize(lambda x: nlp.objective(x * scale) / objective_scale, start / scale,
                               jac=lambda x: nlp.gradient(x * scale) * scale / objective_scale,
                               method='SLSQP', callback=callback, constraints=constraints,
                               bounds=[(nlp.q_min / scale, None)] * nlp.n,
                               options={'maxiter': 1000, 'ftol': 1e-12})
                q_map = nlp.structure_q_map(sol.x * scale)
                rows = [{'hot': h, 'cold': c, 'q': float(q)} for (h, c), q in q_map.items()]
                verified = verify_fixed_solution(case, state=list(state), q=rows)
                if not verified.get('feasible') or verified['canonical_state_vector'] != list(state):
                    continue
                stats['verified'] += 1
                if verified['tac'] < best_verified['tac']:
                    best_q, best_verified = q_map, verified
                    stats['improvements'] += 1
            except TimeoutError:
                stats['budget_exhausted'] = True
                break
    stats['seconds'] = time.monotonic() - started
    return best_q, best_verified, stats
