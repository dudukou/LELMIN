from __future__ import annotations

import json
from typing import Any, Mapping


ANALYZER_SCHEMA = {
    "mode": "Self | BestCmp | WorstCmp",
    "effectiveness_analysis": "Why is this algorithm effective? What is its physical or engineering significance?",
    "parameter_evaluation": "Are the current parameters or weights reasonable? If not, how should they be adjusted, and what is the rationale?",
    "information_utilization": "Have the current problem profile and iteration information been effectively utilized?",
    "local_optima_avoidance": "Is the algorithm prone to falling into local optima? How can this be mitigated?",
    "evolutionary_strategy": "Is the current algorithm suitable for further refinement, or should it be discarded and redesigned from scratch?",
    "diagnosis": "one concise paragraph summarizing the above analysis",
    "modification_goals": ["goal 1", "goal 2"],
    "risk_controls": ["constraint or robustness guard"],
}


def build_analyzer_prompt(
    *,
    mode: str,
    c: str,
    f: float,
    p: Mapping[str, Any],
    pi: Mapping[str, Any],
    reference_code: str | None = None,
) -> str:
    """
    LLM-Analyzer input is exactly (c, f, p, pi) plus the selected mode.
    For BestCmp/WorstCmp, reference_code is context for the comparison mode,
    not part of the individual tuple.
    """
    payload = {
        "mode": mode,
        "c": c,
        "f": f,
        "p": dict(p),
        "pi": dict(pi),
        "reference_code": reference_code or "",
    }
    return (
        "You are LLM-Analyzer in LELMIN. Analyze one neighborhood-selection code.\n"
        "Input tuple is S=(c,f,p,pi). Do not write new code.\n"
        f"{HEN_INTERFACE_DESCRIPTION}\n"
        "\n"
        "[STANDARDIZED REFLECTION GUIDANCE]\n"
        "Before generating your improvement instructions, systematically evaluate "
        "the following five core dimensions:\n"
        "1. Effectiveness Analysis: Why is this algorithm effective? What is its "
        "physical or engineering significance?\n"
        "2. Parameter Evaluation: Are the current parameters or weights reasonable? "
        "If not, how should they be adjusted, and what is the rationale?\n"
        "3. Information Utilization: Have the current problem profile and iteration "
        "information been effectively utilized?\n"
        "4. Local Optima Avoidance: Is the algorithm prone to falling into local "
        "optima? How can this be mitigated?\n"
        "5. Evolutionary Strategy: Is the current algorithm suitable for further "
        "refinement, or should it be discarded and redesigned from scratch? "
        "Please provide clear instructions.\n"
        "\n"
        "Return structured improvement instruction eta as JSON with this schema:\n"
        f"{json.dumps(ANALYZER_SCHEMA, ensure_ascii=True)}\n"
        "[INPUT]\n"
        f"{json.dumps(payload, ensure_ascii=True, indent=2)}\n"
    )


def build_coder_prompt(
    *,
    c: str,
    p: Mapping[str, Any],
    pi: Mapping[str, Any],
    eta: Mapping[str, Any] | str,
    signature: str,
) -> str:
    """LLM-Coder input is exactly (c, p, pi, eta); fitness is excluded."""
    payload = {
        "c": c,
        "p": dict(p),
        "pi": dict(pi),
        "eta": eta,
        "required_signature": signature,
    }
    return (
        "You are LLM-Coder in LELMIN. Modify the code according to eta.\n"
        "Input tuple is (c,p,pi,eta). Fitness f is intentionally excluded.\n"
        f"{HEN_INTERFACE_DESCRIPTION}\n"
        "Evolve only the compact scoring formula, numeric weights, and a few physical thresholds. "
        "Do not import or call private lelmin/HEN helpers, use case names, read files, or add lookup tables. "
        "Keep exactly one self-contained function and use only the 30 documented physical features, "
        "and keep the complete response below 70 lines. Preserve the required arguments and do not "
        "delete an argument that is referenced later. Make one to three targeted relative-weight or "
        "threshold changes that can alter edge rankings; do not merely scale all weights together.\n"
        "Return only a Python function with the required signature. No markdown.\n"
        "[INPUT]\n"
        f"{json.dumps(payload, ensure_ascii=True, indent=2)}\n"
    )


def build_full_function_coder_prompt(
    *,
    c: str,
    p: Mapping[str, Any],
    pi: Mapping[str, Any],
    eta: Mapping[str, Any] | str,
    signature: str,
) -> str:
    """Build the constrained Coder prompt for complete physical-rule evolution."""
    payload = {
        "c": c,
        "p": dict(p),
        "pi": dict(pi),
        "eta": eta,
        "required_signature": signature,
    }
    return (
        "You are LLM-Coder in LELMIN. Evolve the complete HEN scoring function "
        "according to eta. Input tuple is (c,p,pi,eta); fitness is excluded.\n"
        f"{HEN_INTERFACE_DESCRIPTION}\n"
        "Preserve one self-contained compute_neighbor_score function and the unified "
        "physical_feature interface. Read named edge quantities only from "
        "physical_feature[\"edge_quantities\"] and destroy context only from "
        "physical_feature[\"destroy_context\"]. You may revise physical rule "
        "composition, thresholds, branch logic, and numeric coefficients. Active-edge "
        "scores must estimate safe removal or rerouting value using actual duty, "
        "area-per-heat, coverage slack, temperature margin, utility replaceability, "
        "and post-drop residuals. Inactive-edge scores must estimate repair value "
        "conditional on released hot/cold duty, shared-stream affinity, residual fit, "
        "thermal capacity, and stage conflict. Preserve separate active/inactive "
        "min-max normalization so destroy and repair rankings remain comparable within "
        "their own candidate pools. Prefer short monotone ramps and clipped physical "
        "rules; do not introduce regression coefficient arrays or decision-stump tables. "
        "Make one to three targeted changes per offspring. "
        "exploration_history and restart_counter may be used defensively to form bounded "
        "stagnation or diversification multipliers that alter rankings; do not memorize "
        "states, objectives, examples, or historical actions. Never delete an argument "
        "before reading it: if exploration_history or restart_counter is used, remove it "
        "from any del statement and handle None or missing keys. Do not use case names, "
        "lookup tables, file access, private helpers, eval/exec, or nonstandard imports. "
        "Only the standard math and random modules may be imported. Any random "
        "perturbation must remain below 0.01 in normalized score units. "
        "Keep every dynamic multiplier finite and within [0.70, 1.40]. Preserve the "
        "required signature. Keep the response below 320 lines. Return only executable "
        "Python source containing the function, without markdown.\n"
        "[INPUT]\n"
        f"{json.dumps(payload, ensure_ascii=True, indent=2)}\n"
    )


HEN_SIGNATURE = (
    "def compute_neighbor_score(data, state, matches, base=1.0, qs=None, "
    "exploration_history=None, restart_counter=None, "
    "physical_feature=None, **kwargs):"
)


HEN_INTERFACE_DESCRIPTION = """
HEN-specific scoring interface:
- data: original HEN case tuple.
- state: integer vector aligned with filtered matches; state[i] > 0 means active.
- matches: filtered candidate edges with strictly positive true heat load.
- qs: true heat-load upper bounds aligned with matches; no zero-load edges are exposed.
- exploration_history: runtime search context. Public stable fields include
  exploration_history["_reference"]["stagnation_steps"], reference status/TAC,
  exploration_history["_recent_events"] (up to 50 dictionaries containing
  improvement, accepted, repeated, cache_hit, repair, and k), and
  exploration_history["_current_repair_name"]. Read all fields defensively.
- restart_counter: a dictionary with nonnegative "count" and positive
  "threshold" values describing diversity restarts.
- physical_feature: the unified public physical input. It contains
  physical_feature["edge_quantities"], one name-to-value mapping per edge,
  and physical_feature["destroy_context"], including source_state, destroyed_state,
  and dropped indices when available.

Physical-feature notation:
- qU_i is the nominal heat-load upper bound of edge i; q_i, A_i, and LMTD_i
  are its duty, area, and LMTD from a valid fixed-topology solve.
- L_h and L_c are incident process-stream duties; R_h and R_c are their
  current process-heat residuals. For a process edge, S_i=min(L_h,L_c);
  for a utility edge, S_i is the incident process-stream duty.
- n_h and n_c are current active-match incidence counts. n_active is the
  active-edge count, n_min is the instance minimum exchanger count, and
  dTmin is the specified minimum approach temperature.
- clip[a,b](x) means truncation of x to [a,b]. Values based on solved duty,
  area, LMTD, or released duty are zero when no valid source-state solve is
  available. Every value is recomputed for the current state and destroy set.

The 30 named edge quantities have the following operational meanings:
- heat_load_fraction [0,1]: qU_i divided by the largest qU over all candidate
  edges; larger values indicate high nominal heat-transfer capacity.
- residual_heat_fraction [0,2]: unmet process heat normalized by stream load;
  it is the mean of R_h/L_h and R_c/L_c for a process edge and the incident
  process-stream residual fraction for a utility edge.
- residual_heat_fit [-2.5,1]: logarithmic agreement between qU_i and the
  relevant residual target min(R_h,R_c), R_c, or R_h; 1 is the best match,
  and the value is -1 when the target is zero.
- temperature_margin [-2,4]: selected-stage minimum terminal-temperature
  surplus above dTmin, normalized by max(10,abs(dTmin)); positive is safer,
  zero is the proxy feasibility boundary, and negative indicates a violation.
- temperature_overlap [0,4]: normalized overlap width of the selected-stage
  hot and cold temperature windows; larger values indicate more thermal room.
- thermal_capacity [0,1.5]: selected-stage heat-load upper bound divided by
  the best-stage upper bound for the same edge.
- coverage_slack [-2,+inf): active-stream redundancy minus coverage guards.
  Positive values indicate removable redundancy; negative values identify
  streams at risk of losing their last active match.
- missing_coverage {0,1,2}: number of incident process streams currently
  having no active match.
- utility_replacement [0,1]: for an active utility edge, whether process heat
  can replace it; for an inactive process edge, the fraction of its two
  incident streams that currently depend on utility.
- destroy_affinity {0,0.5,1}: fraction of incident process streams shared with
  the current dropped-edge set.
- stage_conflict [0,4]: clipped count of same-stage active edges sharing the
  candidate's hot or cold process stream.
- network_utility_fraction [0,1]: active hot- and cold-utility edge count
  divided by total active-edge count; this is a topology fraction, not duty.
- actual_q_fraction [0,2]: solved q_i divided by S_i for an active edge.
- actual_stream_load_share [0,2]: solved q_i divided by the mean of the two
  runtime load scales; the absent utility-side scale is represented by 1.
- actual_utility_duty_fraction [0,2]: normalized utility duty associated with
  the incident streams; for a utility edge it is q_i/S_i, and for a process
  edge it is the mean utility-duty fraction of its hot and cold streams.
- actual_area_share [0,1]: A_i divided by total solved exchanger area.
- actual_area_per_heat [0,1]: A_i/q_i normalized by the largest solved A/q;
  larger values identify relatively area-intensive heat transfer.
- actual_lmtd_margin [0,4]: LMTD_i divided by max(1,dTmin).
- low_duty_risk {0,1}: indicator that a solved active edge has q_i/S_i<=0.03.
- zero_duty_risk {0,1}: indicator that a solved active edge has
  q_i<=1e-8*S_i.
- alternative_capacity [0,2]: best-stage heat-load upper bound divided by S_i;
  it measures the edge's capacity if activated or restaged.
- replacement_capacity [0,2]: residual-compatible capacity for replacing or
  rerouting duty through the edge; for a utility edge it equals
  utility_replacement.
- fixed_cost_pressure [0,3]: max(0,n_active-n_min)/max(1,n_min), shared by all
  edge rows; larger values indicate pressure to remove exchangers.
- destroy_shared_both {0,1}: indicator that both incident process streams are
  represented in the current dropped-edge set.
- released_hot_fraction [0,2]: duty released by dropped edges on the
  candidate's hot process stream, divided by L_h.
- released_cold_fraction [0,2]: duty released by dropped edges on the
  candidate's cold process stream, divided by L_c.
- post_drop_hot_residual_fraction [0,2]: hot-stream process residual after
  adding released dropped-edge duty, divided by L_h.
- post_drop_cold_residual_fraction [0,2]: cold-stream process residual after
  adding released dropped-edge duty, divided by L_c.
- conditional_capacity_fit [0,1]: fraction of the relevant post-drop residual
  target that the edge's best-stage upper bound can absorb; the target is
  min(post-hot,post-cold) for a process edge and the incident residual for a
  utility edge.
- stage_conflict_fraction [0,1]: raw same-stage conflict count divided by
  max(1,n_h+n_c).

Read physical_feature and every named value defensively. Do not infer missing
values, TAC targets, case identities, or reference solutions from the feature
interface.
Return one finite score per edge. For active edges, larger means higher destroy
priority. For inactive edges, larger means higher repair-add priority. The
returned scores are used directly as the complete edge-ranking model.
"""
