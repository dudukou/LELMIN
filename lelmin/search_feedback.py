"""Measured search feedback. Observational action differences are not causal gains."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
from typing import Any, Mapping


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:24]


class SearchFeedback:
    """Bounded decisions and three budget-relative stages, independent of trace files."""
    def __init__(self, step_limit, time_limit_s, protocol):
        self.step_limit = int(step_limit)
        self.time_limit_s = float(time_limit_s) if time_limit_s and time_limit_s > 0 else None
        self.protocol = protocol
        self.stages = {}
        self.decisions = []

    def observe(self, row, elapsed_s):
        progress = (elapsed_s / self.time_limit_s if self.time_limit_s else
                    (int(row['step']) + 1) / max(1, self.step_limit))
        name = 'early' if progress <= 1/3 else 'middle' if progress <= 2/3 else 'late'
        bucket = self.stages.setdefault(name, {
            'moves': 0, 'iteration_seconds': 0., 'accepted': 0, 'best_improvements': 0,
            'best_gain': 0., 'invalid_selected_candidates': 0, 'repeated': 0,
            'cache_hits': 0, 'source_fallbacks': 0, 'pool_evaluated': 0,
            'pool_feasible': 0, 'scorer_modes': {}, 'repair_counts': {},
            'start_best_tac': row.get('best_tac_before'), 'end_best_tac': None,
            'last_elapsed_s': 0.,
        })
        bucket['moves'] += 1
        bucket['iteration_seconds'] += float(row.get('iteration_elapsed_s') or 0)
        bucket['accepted'] += bool(row.get('accepted'))
        before, after = row.get('best_tac_before'), row.get('best_tac_after')
        gain = max(0., before-after) if finite(before) and finite(after) else 0.
        bucket['best_improvements'] += gain > max(1e-8, abs(before or 0)*1e-12)
        bucket['best_gain'] += gain
        bucket['end_best_tac'] = after
        bucket['last_elapsed_s'] = elapsed_s
        bucket['invalid_selected_candidates'] += not finite(row.get('candidate_tac'))
        bucket['repeated'] += bool(row.get('repeated'))
        bucket['cache_hits'] += bool(row.get('cache_hit'))
        pool = row.get('repair_physical_context') or {}
        bucket['source_fallbacks'] += bool(pool.get('source_fallback'))
        bucket['pool_evaluated'] += int(pool.get('evaluated') or 0)
        bucket['pool_feasible'] += int(pool.get('feasible') or 0)
        for source, target in [('scorer_mode','scorer_modes'),('repair','repair_counts')]:
            key = str(row.get(source))
            bucket[target][key] = bucket[target].get(key, 0) + 1
        step = int(row['step'])
        # Exact early prefix plus a bounded systematic sample, not only successful moves.
        stride = max(1, self.step_limit // 32)
        sample = (step < 16 or (self.time_limit_s is None and step % stride == 0)
                  or (self.time_limit_s is not None and
                      int(progress*32) > int(getattr(self, '_sample_progress', -1))))
        if sample and len(self.decisions) < 64:
            self._sample_progress = int(progress*32)
            self.decisions.append({
                'step': step, 'source': fingerprint(row.get('source_state')),
                'action': fingerprint({'dropped': sorted(row.get('dropped') or []),
                                       'repair': row.get('repair'), 'k': row.get('k')}),
                'candidate': fingerprint(row.get('candidate_state')),
                'scorer_mode': row.get('scorer_mode'), 'repair': row.get('repair'),
                'k': row.get('k'), 'accepted': bool(row.get('accepted')),
                'incumbent_gain': gain,
            })

    def summary(self):
        stages = json.loads(json.dumps(self.stages))
        for stage in stages.values():
            start, end = stage['start_best_tac'], stage['end_best_tac']
            stage['relative_gain'] = ((start-end)/abs(start) if finite(start) and finite(end) and start != 0 else None)
            stage['pool_not_feasible'] = max(0, stage['pool_evaluated']-stage['pool_feasible'])
        return {
            'schema_version': 1, 'protocol': self.protocol,
            'budget': {'steps': self.step_limit, 'seconds': self.time_limit_s},
            'stage_basis': 'allocated_wall_time' if self.time_limit_s else 'allocated_iterations',
            'stages': stages, 'decisions': list(self.decisions),
            'limitations': [
                'Unvisited stages are absent, not zero-improvement observations.',
                'Selected-candidate failure and source fallback do not prove mathematical infeasibility.',
                'Decision samples do not record full history or continuous state; comparison is observational.',
                'Iteration time includes scoring, repair and evaluation; it is not pure NLP time.',
            ],
        }


def evaluation_feedback(result: Mapping[str, Any]):
    """Return bounded, case-level evidence for Analyzer comparisons.

    The raw ``search_feedback`` trace remains available for diagnostics, while
    ``behavior_summary`` exposes the small set of matched, comparable signals
    that an Analyzer can use without reconstructing the full search trace.
    """
    def behavior_summary(measured):
        if not isinstance(measured, Mapping):
            return {"status": "unavailable"}
        stages = measured.get("stages")
        stages = stages if isinstance(stages, Mapping) else {}
        stage_summary = {}
        for name in ("early", "middle", "late"):
            stage = stages.get(name)
            if not isinstance(stage, Mapping):
                continue
            stage_summary[name] = {
                "moves": stage.get("moves", 0),
                "accepted": stage.get("accepted", 0),
                "best_improvements": stage.get("best_improvements", 0),
                "best_gain": stage.get("best_gain", 0.0),
                "relative_gain": stage.get("relative_gain"),
                "invalid_selected_candidates": stage.get(
                    "invalid_selected_candidates", 0
                ),
                "repeated": stage.get("repeated", 0),
                "cache_hits": stage.get("cache_hits", 0),
                "pool_evaluated": stage.get("pool_evaluated", 0),
                "pool_feasible": stage.get("pool_feasible", 0),
                "iteration_seconds": stage.get("iteration_seconds", 0.0),
            }
        decisions = measured.get("decisions")
        decisions = decisions if isinstance(decisions, list) else []
        action_fingerprints = [
            str(row.get("action")) for row in decisions if isinstance(row, Mapping)
        ]
        candidate_fingerprints = [
            str(row.get("candidate"))
            for row in decisions
            if isinstance(row, Mapping)
        ]
        return {
            "status": "available",
            "protocol": measured.get("protocol"),
            "budget": measured.get("budget"),
            "decision_count": len(decisions),
            "unique_actions": len(set(action_fingerprints)),
            "unique_candidates": len(set(candidate_fingerprints)),
            "accepted_decisions": sum(
                bool(row.get("accepted"))
                for row in decisions
                if isinstance(row, Mapping)
            ),
            "stage_summary": stage_summary,
            # Keep a bounded trace of decisions so the Analyzer can identify
            # changed priorities without receiving full state vectors.
            "decision_trace": [
                {
                    "step": row.get("step"),
                    "action": row.get("action"),
                    "candidate": row.get("candidate"),
                    "scorer_mode": row.get("scorer_mode"),
                    "repair": row.get("repair"),
                    "k": row.get("k"),
                    "accepted": bool(row.get("accepted")),
                    "incumbent_gain": row.get("incumbent_gain", 0.0),
                }
                for row in decisions[:32]
                if isinstance(row, Mapping)
            ],
        }

    rows = []
    for case in result.get('cases', []):
        evaluation = case.get('evaluation_summary') or {}
        measured = evaluation.get('search_feedback')
        failures = {k: v for k, v in evaluation.items()
                    if any(s in k for s in ('timeout', 'exception', 'numerical', 'infeasible'))
                    and finite(v)}
        # Never send huge state arrays, witnesses, filenames, or unmatched-case invented data.
        rows.append({'case': case.get('case'), 'seed': case.get('seed'),
                     'initial_tac': case.get('init_tac'), 'best_tac': case.get('best_tac'),
                     'relative_improvement': (
                         (case.get('init_tac') - case.get('best_tac')) /
                         abs(case.get('init_tac'))
                         if finite(case.get('init_tac')) and finite(case.get('best_tac'))
                         and case.get('init_tac') != 0 else None
                     ),
                     'elapsed_s': case.get('elapsed_s'), 'iterations': case.get('iterations'),
                     'initialization': evaluation.get('initial_state_method'),
                     'failure_counters': failures,
                     'behavior_summary': behavior_summary(measured),
                     'measured_search': measured or {'status': 'unavailable_in_this_evaluation'}})
    return {'cases': rows, 'comparison_scope': 'No BKS or random baseline inferred from these measurements.'}


def compare_evaluations(child, parent):
    """Compare matched case/seed/protocol/budget, retaining non-comparable rows."""
    index = {(r.get('case'),r.get('seed')): r for r in parent.get('cases', [])}
    rows = []
    for c in child.get('cases', []):
        row = {'case': c.get('case'), 'seed': c.get('seed')}
        p = index.get((c.get('case'),c.get('seed')))
        cf = (c.get('evaluation_summary') or {}).get('search_feedback')
        pf = (p.get('evaluation_summary') or {}).get('search_feedback') if p else None
        if not p or not cf or not pf:
            rows.append({**row, 'comparable': False, 'reason': 'missing matched parent or measured protocol'})
            continue
        if cf['protocol'] != pf['protocol'] or cf['budget'] != pf['budget']:
            rows.append({**row, 'comparable': False, 'reason': 'different protocol or budget'})
            continue
        cv, pv = c.get('best_tac'), p.get('best_tac')
        if not finite(cv) or not finite(pv) or pv <= 0:
            rows.append({**row, 'comparable': False, 'reason': 'missing valid objective'})
            continue
        ci, pi = c.get('init_tac'), p.get('init_tac')
        if (not finite(ci) or not finite(pi) or
                abs(ci-pi) > max(1e-6, abs(pi)*1e-8)):
            rows.append({**row, 'comparable': False, 'reason': 'different or missing initial objective'})
            continue
        pd = {x['step']: x for x in pf.get('decisions', [])}
        aligned = [(x,pd[x['step']]) for x in cf.get('decisions', []) if x['step'] in pd]
        same_source = [(x,y) for x,y in aligned if x['source']==y['source']]
        row.update(comparable=True, child_tac=cv, parent_tac=pv,
                   tac_change_percent=100*(cv/pv-1),
                   direction='negative means child is better',
                   stage_comparison={name: {'child':cf.get('stages',{}).get(name),
                                            'parent':pf.get('stages',{}).get(name)}
                                     for name in ['early','middle','late']},
                   observed_decisions={
                       'aligned_samples':len(aligned), 'same_discrete_source_samples':len(same_source),
                       'different_actions_same_source':sum(x['action']!=y['action'] for x,y in same_source),
                       'different_candidates_same_source':sum(x['candidate']!=y['candidate'] for x,y in same_source),
                       'child_incumbent_gain_same_source':sum(x['incumbent_gain'] for x,y in same_source),
                       'parent_incumbent_gain_same_source':sum(y['incumbent_gain'] for x,y in same_source),
                       'causal_effect_established':False,
                       'limitation':'Same discrete source does not guarantee equal continuous context, history or RNG.'})
        rows.append(row)
    return {'cases':rows, 'controlled_counterfactual_test':'not performed by this collector'}


def register_offspring_feedback(population, offspring, errors, specs):
    """Retain failed/losing attempts for the next reflection of the same parent."""
    parents = {p.id:p for p in population}
    children = {c.id:c for c in offspring}
    for spec in specs:
        identifier = spec.get('record_id',spec.get('id'))
        parent = parents.get(spec.get('parent_id'))
        if parent is None:
            continue
        child = children.get(identifier)
        attempt = {'child_id':identifier, 'status':'evaluated' if child else 'failed'}
        if child:
            comparison = compare_evaluations(child.evaluation,parent.evaluation)
            child.iterative_information = {**child.iterative_information, 'relative_to_parent':comparison}
            attempt['relative_to_parent'] = {
                'cases': [{k:v for k,v in row.items() if k != 'stage_comparison'}
                          for row in comparison['cases']],
                'controlled_counterfactual_test': 'not performed by this collector',
            }
        else:
            attempt['failure'] = str(errors.get(identifier,'no valid evaluation'))[:500]
        information = dict(parent.iterative_information)
        information['recent_offspring'] = [*information.get('recent_offspring',[]),attempt][-4:]
        parent.iterative_information = information
