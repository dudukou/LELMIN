"""Generic MINLP prompts implementing the same Analyzer--Coder contract as HEN."""
import json
from typing import Any, Mapping

from .prompts import ANALYZER_SCHEMA
from .prompt_feedback import compact_comparison_context, compact_iteration_information


MINLP_SIGNATURE = "def compute_neighbor_score(model, discrete_names, base=1.0):"
MINLP_INTERFACE = """You design only discrete-variable neighborhood priorities for a
generic minimization MINLP. The interface is:
def compute_neighbor_score(model, discrete_names, base=1.0):
Return a list of finite nonnegative numbers aligned with discrete_names. Higher
scores increase the probability of releasing that discrete variable. Uniform
scores are permitted. model is the current Pyomo model, with its current values;
discrete_names lists bounded, unfixed binary/integer variables in their actual
order. Read constraint-variable structure and current values through Pyomo.
Do not modify values, bounds, fixedness, domains, constraints or the objective.
You may compute temporary local quantities without writing to model variables.
Only math, random, pyomo.environ (Constraint, Objective, Var, value) and
pyomo.core.expr.visitor (identify_variables) imports are allowed, inside the
function. No files, network, solver calls, case identifiers, saved solutions,
eval/exec, external helpers or hardcoded per-instance scores.
The fixed framework uses score-weighted destroy fractions1%/5%/10%/20%, at least
one variable, random/greedy finite-domain repair, AOS, simulated annealing and a
continuous-witness cache. None of these operators or their parameters is evolved.
After fixing a candidate discrete vector, IPOPT optimizes the continuous variables.
There are no HEN edge features, thermodynamic data or SI-G code in this interface.
"""


def _json(payload):
    return json.dumps(payload, ensure_ascii=True, separators=(",", ":"), allow_nan=False)


def build_initial_minlp_prompt(*, problem_profile: Mapping[str, Any]) -> str:
    return (
        "You are the initial LELMIN-Coder. Generate one original neighborhood "
        "scoring program from the training structural profile. There is no parent "
        "program, seed heuristic, solver result or historical strategy. Do not "
        "assume that any particular scoring mechanism has been selected.\n"
        + MINLP_INTERFACE + "\n[TRAINING PROFILE]\n" + _json(problem_profile)
        + "\nReturn only the complete executable Python function."
    )


def build_minlp_analyzer_prompt(*, mode, c, f, p, pi, reference_code=None,
                               comparison_context=None):
    return (
        "You are LLM-Analyzer. Analyze the supplied code and measured training "
        "feedback; do not write code. Use Self, BestCmp or WorstCmp as requested. "
        "Distinguish observations from hypotheses. Inspect convergence, actual "
        "NLP feasibility, cache redundancy, score diversity and matched parent/peer "
        "results. A positive fitness or an elite best that does not fall is not "
        "proof that evolution helps. Consider a structural redesign as well as "
        "local refinements. Missing measurements are unknown, not zero.\n"
        + MINLP_INTERFACE + "\n[OUTPUT SCHEMA]\n" + _json(ANALYZER_SCHEMA)
        + "\n[INPUT]\n" + _json({"mode": mode, "c": c, "f": f, "p": p,
                                    "pi": compact_iteration_information(pi), "reference_code": reference_code,
                                    "comparison_context": compact_comparison_context(comparison_context)})
    )


def build_minlp_coder_prompt(*, c, p, pi, eta, signature=MINLP_SIGNATURE):
    # Fitness and peer/comparison records deliberately stay with Analyzer.
    return (
        "You are LLM-Coder. Revise the scoring program according to eta. Your "
        "inputs are exactly(c,p,pi,eta); fitness is excluded. You may redesign "
        "the scoring formula; preserve the fixed interface and framework.\n"
        + MINLP_INTERFACE + "\n[INPUT]\n"
        + _json({"c": c, "p": p, "pi": pi, "eta": eta,
                 "required_signature": signature})
        + "\nReturn only the complete executable Python function."
    )
