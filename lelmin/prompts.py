from __future__ import annotations

import json
from typing import Any, Mapping

from .prompt_feedback import compact_comparison_context, compact_iteration_information


ANALYZER_SCHEMA = {
    "mode": "Self | BestCmp | WorstCmp",
    "effectiveness_analysis": "What do the supplied observations support or contradict about this algorithm? Separate evidence, hypotheses, and unknowns; do not assume effectiveness.",
    "parameter_evaluation": "Are the current parameters or weights reasonable? If not, how should they be adjusted, and what is the rationale?",
    "information_utilization": "Have the current problem profile and iteration information been effectively utilized?",
    "local_optima_avoidance": "Is the algorithm prone to falling into local optima? How can this be mitigated?",
    "evolutionary_strategy": "Is the current algorithm suitable for further refinement, or should it be discarded and redesigned from scratch?",
    "diagnosis": "one concise paragraph summarizing the above analysis",
    "modification_goals": ["goal 1", "goal 2"],
    "risk_controls": ["constraint or robustness guard"],
    "evidence_limits": ["What cannot be inferred from the supplied evaluation or code"],
    "search_alternatives": [
        {
            "scope": "local_refinement | rule_recombination | structural_redesign",
            "mechanism": "a concrete scoring mechanism, not a slogan",
            "expected_decision_change": "which eligible edges should exchange priority, under which conditions, and why",
            "tradeoff": "where this alternative could lose useful behavior",
        }
    ],
    "selected_change_scope": "local_refinement | rule_recombination | structural_redesign",
    "change_plan": {
        "retain": ["interface obligations or empirically supported mechanisms"],
        "remove_or_replace": ["rules or architecture to replace; may include the whole scoring formula"],
        "replacement_mechanism": "one coherent plan for Coder, including normalization and feature interactions",
        "selection_reason": "why this plan is more informative or promising than the alternatives",
    },
    "decision_change_checks": [
        {
            "condition": "a concrete input situation that a later check can construct",
            "parent_behavior": "the behavior implied by the supplied code, or unknown",
            "expected_child_behavior": "a falsifiable change in within-pool ranking or selection probability",
            "failure_signal": "what would show that the intended change did not take effect",
        }
    ],
}


def _compact_prompt_value(value: Any, limit: int = 24000) -> str:
    """Keep rich runtime feedback bounded before embedding it in an LLM prompt."""
    if isinstance(value, str):
        text = value
    else:
        try:
            text = json.dumps(value, ensure_ascii=True, indent=2, default=str)
        except Exception:
            text = str(value)
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 80)] + "\n...[feedback truncated for context size]..."


def build_analyzer_prompt(
    *,
    mode: str,
    c: str,
    f: float,
    p: Mapping[str, Any],
    pi: Mapping[str, Any],
    reference_code: str | None = None,
    comparison_context: Mapping[str, Any] | None = None,
) -> str:
    """
    LLM-Analyzer input is exactly (c, f, p, pi) plus the selected mode.
    For BestCmp/WorstCmp, reference_code is context for the comparison mode,
    not part of the individual tuple.
    """
    interface = (
        REQUEST_INTERFACE_DESCRIPTION
        if "def compute_neighbor_score(request" in c
        else HEN_INTERFACE_DESCRIPTION
    )
    payload = {
        "mode": mode,
        "c": c,
        "f": f,
        "p": dict(p),
        "pi": compact_iteration_information(pi),
        "reference_code": reference_code or "",
        "comparison_context": compact_comparison_context(comparison_context),
    }
    return (
        "You are LLM-Analyzer in LELMIN. Analyze one neighborhood-selection code.\n"
        "Input tuple is S=(c,f,p,pi); measured comparison_context is supplied "
        "alongside it. Do not write new code.\n"
        f"{interface}\n"
        "\n"
        "[STANDARDIZED REFLECTION GUIDANCE]\n"
        "Before generating your improvement instructions, systematically evaluate "
        "the following five core dimensions:\n"
        "1. Evidence Assessment: What is supported or contradicted by the supplied "
        "code and measurements? Do not assume that the algorithm is effective. "
        "A positive relative-improvement fitness does not establish superiority "
        "over random search or isolate the contribution of the scoring rule.\n"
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
        "[MECHANISM SEARCH AND FALSIFIABLE REFLECTION]\n"
        "When present, pi.measured_evaluation contains actual per-case search "
        "measurements; pi.relative_to_parent compares this individual with its "
        "parent under matched evaluation conditions; pi.recent_offspring records "
        "its own recent successful, losing or failed revision attempts. Inspect "
        "all cases and early/middle/late stages, failure counters, repetitions and "
        "time costs. Negative tac_change_percent means a lower child cost. "
        "Do not describe these observational action comparisons as controlled "
        "causal tests: discrete state equality does not establish identical "
        "continuous solutions, histories or random numbers. An absent stage or "
        "unavailable comparison is missing evidence, not zero improvement. "
        "Separate changed actions from improved outcomes. Do not copy case IDs "
        "or memorize evaluation costs in generated scoring code.\n"
        "Treat the parent as a baseline, not a structure that must be preserved. "
        "Consider materially different mechanisms, including at least one structural "
        "redesign alternative even in Self mode or when the parent has high fitness. "
        "Alternatives may change the scoring decomposition, feature interactions, "
        "conditional branches, or the distinction between removal and repair. "
        "A new coefficient on the same formula is not a structural alternative. "
        "Select one coherent plan; its scope may range from refinement to replacing "
        "the scoring architecture. There is no limit on the number of edits.\n"
        "Where supplied history actually shows stagnation, repeated decisions, or "
        "failed local revisions, prefer rule recombination or structural redesign "
        "unless there is a concrete reason for another local revision. Do not invent "
        "a fitness trajectory, case-level failures, or counterfactual outcomes when "
        "only aggregate statistics or one fitness value are supplied. State missing "
        "evidence explicitly; proposed explanations remain hypotheses until tested.\n"
        "Audit whether features are read from their documented locations, whether "
        "conditions can activate, and whether normalization preserves the intended "
        "effect. A common positive multiplier preserves within-pool order; shared "
        "offsets also preserve order absent clipping or other interactions. Do not "
        "claim improved exploration just because score magnitudes change. Describe "
        "downstream-dependent effects as uncertain unless supported.\n"
        "For each important mechanism change, specify a concrete situation, expected "
        "parent-to-child priority change, and a failure signal. These are proposed "
        "checks, not checks you have executed. Novelty or a larger edit is not itself "
        "evidence of better performance. Keep the supplied scoring interface and "
        "leave feasibility enforcement to the existing model and verification.\n"
        "Use comparison_context as the primary evidence for peer comparison. It "
        "contains complete matched case/seed/budget scores for every supplied "
        "individual. summary_policy identifies optional detail that was omitted; "
        "omitted detail is unknown, not zero. The summaries describe the parent and other "
        "population members, including TAC, early/middle/late gains, failures, "
        "sampled action/candidate diversity counts. Explicitly identify which "
        "cases and stages differ, whether the observed action changed, and whether "
        "that change coincided with a gain. If a peer has no comparable evidence, "
        "mark it as missing rather than treating it as zero. Do not claim that an "
        "observed association is causal.\n"
        "\n"
        "Return structured improvement instruction eta as JSON with this schema:\n"
        f"{json.dumps(ANALYZER_SCHEMA, ensure_ascii=True)}\n"
        "[INPUT]\n"
        f"{json.dumps(payload, ensure_ascii=True, separators=(',', ':'))}\n"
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
    interface = (
        REQUEST_INTERFACE_DESCRIPTION
        if "compute_neighbor_score(request)" in signature
        else HEN_INTERFACE_DESCRIPTION
    )
    payload = {
        "c": c,
        "p": dict(p),
        "pi": dict(pi),
        "eta": eta,
        "required_signature": signature,
    }
    if "compute_neighbor_score(request)" in signature:
        return (
            "You are LLM-Coder in LELMIN. Evolve exactly one public function "
            "according to eta. Your input tuple is (c,p,pi,eta): parent code, "
            "problem profile, iteration information, and Analyzer instructions. "
            "Read all four inputs. Fitness f is excluded from the input.\n"
            f"{REQUEST_INTERFACE_DESCRIPTION}\n"
            "Use exactly: def compute_neighbor_score(request):\n"
            "request is always a dictionary. First read nested objects defensively: "
            "physical_feature = request.get('physical_feature') or {}; then check "
            "isinstance(physical_feature, dict) before calling .get. "
            "edge_quantities is a list of edge dictionaries, never a dictionary with "
            "list methods. action_features is a list of dictionaries and matches is "
            "a list of pairs. Never call .get on a list or index a missing row.\n"
            "Return exactly one dictionary with neighbor_scores, repair_scores, and "
            "joint_scores. Keep one finite value per edge/action, preserve the "
            "active/inactive physical distinction, and leave candidate generation, "
            "feasibility, solvers, AOS, acceptance, and archive outside the function. "
            "You may define private helpers, but do not add another public function. "
            "Use only math and random; no kwargs, file access, case names, solver calls, "
            "eval, or exec. Return only Python source without markdown.\n"
            "[INPUT]\n"
            f"{json.dumps(payload, ensure_ascii=True, separators=(',', ':'))}\n"
        )
    return (
        "You are LLM-Coder in LELMIN. Modify the code according to eta.\n"
        "Input tuple is (c,p,pi,eta). Fitness f is intentionally excluded.\n"
        f"{interface}\n"
        "Implement the selected change_plan in eta. You may recombine rules or replace "
        "the scoring formula, feature interactions, and conditional structure; the "
        "parent formula is not mandatory. There is no limit on the number of edits. "
        "Implement one coherent selected plan rather than merging all alternatives. "
        "Do not import or call private lelmin/HEN helpers, use case names, read files, or add lookup tables. "
        "Keep exactly one self-contained function and use only the documented explicit inputs, "
        "and keep the complete response below 320 lines. Preserve the required arguments and do not "
        "delete an argument that is referenced later. Changes intended to affect selection "
        "must alter the relevant within-pool ranking or probability, not merely apply "
        "a common positive scale. Read edge quantities from physical_feature[\"edge_quantities\"] "
        "and normalize active/inactive candidate pools separately. Treat missing or "
        "malformed runtime fields defensively. Do not claim unexecuted tests passed.\n"
        "Return only a Python function with the required signature. No markdown.\n"
        "[INPUT]\n"
        f"{json.dumps(payload, ensure_ascii=True, separators=(',', ':'))}\n"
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
    if "compute_neighbor_score(request)" in signature:
        return build_coder_prompt(c=c, p=p, pi=pi, eta=eta, signature=signature)
    interface = (
        REQUEST_INTERFACE_DESCRIPTION
        if "compute_neighbor_score(request)" in signature
        else HEN_INTERFACE_DESCRIPTION
    )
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
        f"{interface}\n"
        "Preserve one self-contained compute_neighbor_score function and the unified "
        "physical_feature interface. Read named edge quantities from "
        "physical_feature[\"edge_quantities\"] and destroy context only from "
        "physical_feature[\"destroy_context\"]. The complete unified function receives "
        "the optional action_features, action_feature_names, action_states, and "
        "candidate_bundle inputs in the same call. Always compute the edge scores and "
        "repair-action scores that are available, then return a dictionary with the "
        "keys neighbor_scores, repair_scores, and joint_scores; use an empty list when "
        "a candidate pool is empty. joint_scores should combine the supplied destroy "
        "and repair information without replacing either base score. Implement the "
        "selected change_plan in eta. "
        "The parent is a baseline, not a mandatory architecture: you may replace "
        "the whole scoring formula, recombine physical rules, introduce feature "
        "interactions, or redesign conditional branches, thresholds and coefficients. "
        "There is no limit on the number of edits. Implement one coherent selected "
        "plan rather than merging all alternatives. Active-edge "
        "scores must estimate safe removal or rerouting value using actual duty, "
        "area-per-heat, coverage slack, temperature margin, utility replaceability, "
        "and post-drop residuals. Inactive-edge scores must estimate repair value "
        "conditional on released hot/cold duty, shared-stream affinity, residual fit, "
        "thermal capacity, and stage conflict. Preserve separate active/inactive "
        "min-max normalization so destroy and repair rankings remain comparable within "
        "their own candidate pools. Prefer interpretable physical rules; the parent "
        "weighted-sum form need not be preserved. Apply each group's normalization "
        "only to indices in that group and handle empty or constant-score groups. "
        "For intended selection changes, reason through whether the relevant "
        "within-pool ranking or probability actually changes after normalization. "
        "A common positive multiplier alone does not change ranking. Do not claim "
        "that any proposed decision_change_checks have been executed. "
        "exploration_history and restart_counter may be used defensively to form bounded "
        "stagnation or diversification multipliers that alter rankings; do not memorize "
        "states, objectives, examples, or historical actions. Never delete an argument "
        "before reading it: if exploration_history or restart_counter is used, remove it "
        "from any del statement and handle None or missing keys. Do not use case names, "
        "lookup tables, file access, private helpers, eval/exec, or nonstandard imports. "
        "Only the standard math and random modules may be imported. Any random "
        "perturbation must remain below 0.01 in normalized score units. "
        "Keep every dynamic multiplier finite and within [0.70, 1.40]. Preserve the "
        "required legacy or unified signature. Keep the response below 2048 lines. Return only executable "
        "Python source containing the function, without markdown.\n"
        "[INPUT]\n"
        f"{json.dumps(payload, ensure_ascii=True, separators=(',', ':'))}\n"
    )


def build_initial_unified_coder_prompt(*, signature: str) -> str:
    """Ask Coder to create the first unified scorer without a parent seed."""
    scaffold = f"""
Required executable pattern (copy this pattern and change only the scoring terms):
{signature}
    import math
    def num(value, default=0.0):
        try:
            value = float(value)
            return value if math.isfinite(value) else default
        except Exception:
            return default
    rows = (physical_feature or {{}}).get("edge_quantities", [])
    if not isinstance(rows, (list, tuple)):
        rows = []
    neighbor_scores = []
    for i, match in enumerate(matches or []):
        row = rows[i] if i < len(rows) and isinstance(rows[i], dict) else {{}}
        active = i < len(state or []) and num(state[i]) > 0.0
        heat = num(row.get("heat_load_fraction"))
        residual = num(row.get("residual_heat_fraction"))
        margin = num(row.get("temperature_margin"))
        capacity = num(row.get("thermal_capacity"))
        score = heat + residual + margin + capacity
        neighbor_scores.append(float(base) + score + (0.1 if active else 0.2))
    repair_scores = []
    features = action_features if isinstance(action_features, (list, tuple)) else []
    for feature in features:
        feature = feature if isinstance(feature, dict) else {{}}
        repair_scores.append(num(feature.get("added_stage_capacity_fraction")))
    joint_scores = []
    bundle = candidate_bundle if isinstance(candidate_bundle, dict) else {{}}
    destroy_scores = {{}}
    for pos, action in enumerate(bundle.get("destroy_actions") or []):
        if not isinstance(action, dict):
            continue
        key = action.get("destroy_id", action.get("id", pos))
        values = [neighbor_scores[i] for i in (action.get("dropped") or [])
                  if isinstance(i, int) and 0 <= i < len(neighbor_scores)]
        destroy_scores[key] = sum(values) / len(values) if values else 0.0
    repairs = bundle.get("repair_actions", [])
    if isinstance(repairs, list):
        for index, repair in enumerate(repairs):
            repair = repair if isinstance(repair, dict) else {{}}
            destroy_id = repair.get("destroy_id", index)
            d = destroy_scores.get(destroy_id, 0.0)
            r = repair_scores[index] if index < len(repair_scores) else 0.0
            joint_scores.append({{"destroy_id": destroy_id, "repair_index": index,
                                 "destroy_score": d, "repair_score": r, "score": 0.5 * (d + r)}})
    return {{"neighbor_scores": neighbor_scores, "repair_scores": repair_scores, "joint_scores": joint_scores}}
"""
    return (
        "You are the initial LELMIN-Coder for a heat-exchanger-network (HEN) "
        "neighborhood scorer. Generate one executable Python function from the "
        "public contract below. There is no parent code and no case-specific "
        "target to memorize.\n"
        f"{HEN_INTERFACE_DESCRIPTION}\n"
        "Use exactly this unified signature:\n"
        f"{signature}\n"
        "The function must perform one call that computes every available pool. "
        "Return exactly a dictionary with the keys neighbor_scores, repair_scores, "
        "and joint_scores. Return one finite numeric value per edge in "
        "neighbor_scores, one finite numeric value per supplied repair action in "
        "repair_scores, and paired records in joint_scores when both destroy and "
        "repair actions are supplied; use [] for empty pools. Read only the explicit "
        "arguments and the documented nested dictionaries. The runtime shapes are "
        "explicit: physical_feature is a dict whose edge_quantities is an edge-aligned "
        "list of dicts; action_states is a list of full state vectors; action_features "
        "is a same-length list of dicts (or None); action_feature_names is a list of "
        "column names; candidate_bundle is a dict with destroy_actions and "
        "repair_actions lists. A repair action is a dict and may contain destroy_id, "
        "state, and features. Define every helper before calling it; never call an "
        "undefined helper or invent a field accessor. Do not return an empty neighbor "
        "list merely because optional context is absent: for nonempty matches return "
        "exactly len(matches) finite values using zero defaults. Keep active and inactive "
        "edge logic distinct, use bounded physical terms, and handle None, empty, "
        "and malformed fields defensively. Do not call a solver, read files, use case "
        "names, use kwargs, or import anything except math and random. Keep the code "
        "self-contained and below 500 lines. Return only Python source beginning with "
        "the function definition, with no markdown or explanation. If the formula is "
        "uncertain, copy the executable pattern below and alter only its coefficients. "
        "Do not omit the return keys or change the output record types.\n"
        "[EXECUTABLE PATTERN]\n"
        f"{scaffold}\n"
    )


def build_initial_request_coder_prompt(
    *, signature: str, problem_profile: Mapping[str, Any] | None = None
) -> str:
    """Initial Coder prompt for the one-request/one-result contract."""
    return (
        "You are the initial LELMIN-Coder for a heat-exchanger-network "
        "neighborhood scorer. Generate one executable Python function from the "
        "fixed request contract below. There is no parent code.\n"
        f"{REQUEST_INTERFACE_DESCRIPTION}\n"
        "[TRAINING PROBLEM PROFILE]\n"
        f"{_compact_prompt_value(dict(problem_profile or {}), 12000)}\n"
        f"Use exactly this signature: {signature}\n"
        "The function must return exactly one dictionary with keys "
        "neighbor_scores, repair_scores, and joint_scores. Read every value only "
        "from request.get(...) using the documented field names. For a nonempty "
        "matches list return exactly len(matches) finite neighbor scores. For each "
        "supplied action state return one repair score. Use [] for empty pools. "
        "Keep active and inactive edges physically distinct, use bounded terms, and "
        "treat missing fields defensively. Candidate generation, feasibility, NLP, "
        "AOS, acceptance, and archive remain outside this function. You may define "
        "private helpers, but there must be exactly one public function named "
        "compute_neighbor_score. Do not use case names, file access, solver calls, "
        "kwargs, eval/exec, or imports other than math and random. Return only "
        "Python source with no markdown.\n"
        "[INPUT]\n"
        "The request schema and output schema are part of the contract above; do "
        "not rename fields or change output record types.\n"
    )


from .scoring_interface import HEN_FUNCTION_HEADER as HEN_SIGNATURE


HEN_INTERFACE_DESCRIPTION = """
HEN-specific scoring interface:
- data: original HEN case tuple.
- state: integer vector aligned with filtered matches; state[i] > 0 means active.
- matches: filtered candidate edges with strictly positive true heat load.
- hot_counts, cold_counts: active incident-match counts for the local state.
- source_state: discrete source topology before destruction/partial repair;
  during destruction this equals state. It is aligned with matches.
- solver_context: None or the validated continuous solution for source_state,
  never a future candidate solution. Stable fields: state_key, tac, actual_q,
  actual_area, actual_lmtd, actual_dt_min (edge-aligned arrays),
  hot_process_q, cold_process_q, hot_process_residual, cold_process_residual,
  hot_utility_duty, cold_utility_duty (stream-keyed dictionaries),
  total_process_q, total_utility_q, total_area, active_count, fixed_cost_pressure.
  state may differ from source_state during repair; do not treat these duties
  as the continuous solution of a damaged or partly repaired state.
- No **kwargs, private match_set, solver calls, or extra undocumented top-level
  inputs are permitted. The complete unified signature may include
  action_features, action_feature_names, action_states, and candidate_bundle.
  One call always computes every supplied candidate pool and returns a dictionary
  with neighbor_scores, repair_scores, and joint_scores. Each list contains one
  finite value per supplied candidate; an empty pool produces an empty list.
  joint_scores are paired destroy/repair priorities when candidate_bundle provides
  both action types, and otherwise are an empty list.
- qs: true heat-load upper bounds aligned with matches; no zero-load edges are exposed.
- exploration_history: runtime search context. Public stable fields include
  exploration_history["_reference"]["stagnation_steps"], reference status/TAC,
  exploration_history["_recent_events"] (up to 50 dictionaries containing
  improvement (numeric), accepted/repeated/cache_hit (booleans), repair (an
  operator-name string, not a numeric count), and k (an integer)), and
  exploration_history["_current_repair_name"]. Read all fields defensively.
- restart_counter: a dictionary with nonnegative "count" and positive
  "threshold" values describing diversity restarts.
- physical_feature: the unified public physical input. It contains
  physical_feature["edge_quantities"], one name-to-value mapping per edge,
  and physical_feature["destroy_context"], including source_state, destroyed_state,
  and dropped indices when available.
- n_min, dTmin, n_h and n_c in the notation below explain feature construction;
  they are not documented top-level keys of physical_feature. Read the named
  edge quantities from their per-edge mapping instead of silently substituting
  top-level defaults. A variable in a formula is not automatically an API key.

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


REQUEST_INTERFACE_DESCRIPTION = """
One-request public contract:
- request is one dictionary and compute_neighbor_score(request) is the only public
  function. Stable top-level keys are data, state, matches, base, qs,
  exploration_history, restart_counter, physical_feature, solver_context,
  source_state, action_features, action_feature_names, action_states, and
  candidate_bundle.
- data is the original HEN case tuple; state, source_state, and action_states are
  integer vectors aligned with matches. matches is a list of (hot_id, cold_id)
  pairs. qs is an edge-aligned list of heat-load upper bounds.
- physical_feature is a dictionary with edge_quantities (one dictionary per edge)
  and optional destroy_context. The named, normalized edge quantities and their
  units are defined below. Use exactly those public field names. Raw actual_q,
  actual_area, actual_lmtd and actual_dt_min are source-solution arrays in
  solver_context, not keys of the per-edge quantity dictionaries. Do not invent
  remaining_capacity, utility_saving or capital_cost edge fields.
- solver_context is None or a dictionary containing validated source-state context,
  such as tac, actual_q, actual_area, total_process_q, total_utility_q,
  total_area, active_count, and residual duties. It is never a future candidate
  solution.
- exploration_history and restart_counter contain search status; read them
  defensively and use only bounded corrections. action_features is a list of
  feature dictionaries aligned with action_states. Available action fields include
  added_stage_capacity_fraction, added_stage_margin_min and stage_conflict_delta.
  Handle missing fields and empty feature dictionaries. candidate_bundle may contain
  destroy_actions and repair_actions; each repair action may contain destroy_id,
  state, and features. Resolve each destroy_id through the matching destroy action
  (destroy_id, id, or list position if the ID is absent). Only the dropped list
  contains edge indices. Average scores for the dropped edges and use zero for
  an empty list. Keep repair_index aligned with the original repair position.
  Reordering and consistently renumbering destroy actions must preserve scores.
- Return {neighbor_scores: list[finite numbers], repair_scores: list[finite
  numbers], joint_scores: list[dict]}. joint records contain destroy_id,
  repair_index, destroy_score, repair_score, and score. Use integer IDs and
  include one joint record per repair or an empty list for repair-only
  scoring. Do not return TAC, feasibility decisions, solver objects, or hidden state.
""" + "\nPhysical-feature notation:\n" + HEN_INTERFACE_DESCRIPTION.split("Physical-feature notation:\n", 1)[1]
