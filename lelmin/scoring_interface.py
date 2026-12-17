"""Single public contract for evolved HEN edge scorers."""
import inspect

HEN_ARGUMENTS = ['data', 'state', 'matches', 'base', 'hot_counts', 'cold_counts', 'qs', 'exploration_history', 'restart_counter', 'physical_feature', 'solver_context', 'source_state']
# Historical one-function merged SI-G policies expose the three candidate
# inputs but predate ``candidate_bundle``.  Keep this as a compatibility
# contract so their physical formula can be used as an evolution parent while
# the framework supplies the bundle through the adapter layer.
HEN_MERGED_ARGUMENTS = HEN_ARGUMENTS + [
    'action_features', 'action_feature_names', 'action_states',
]
HEN_UNIFIED_ARGUMENTS = HEN_ARGUMENTS + [
    'action_features', 'action_feature_names', 'action_states', 'candidate_bundle',
]
HEN_REQUEST_ARGUMENTS = ['request']
HEN_CALL_SIGNATURE = 'compute_neighbor_score(data, state, matches, base=1.0, hot_counts=None, cold_counts=None, qs=None, exploration_history=None, restart_counter=None, physical_feature=None, solver_context=None, source_state=None)'
HEN_UNIFIED_CALL_SIGNATURE = 'compute_neighbor_score(data, state, matches, base=1.0, hot_counts=None, cold_counts=None, qs=None, exploration_history=None, restart_counter=None, physical_feature=None, solver_context=None, source_state=None, action_features=None, action_feature_names=None, action_states=None, candidate_bundle=None)'
HEN_FUNCTION_HEADER = "def " + HEN_CALL_SIGNATURE + ":"
HEN_UNIFIED_FUNCTION_HEADER = "def " + HEN_UNIFIED_CALL_SIGNATURE + ":"
HEN_REQUEST_CALL_SIGNATURE = 'compute_neighbor_score(request)'
HEN_REQUEST_FUNCTION_HEADER = "def " + HEN_REQUEST_CALL_SIGNATURE + ":"


def check_hen_score_signature(fn):
    parameters = list(inspect.signature(fn).parameters.values())
    names = [p.name for p in parameters]
    if names == HEN_REQUEST_ARGUMENTS:
        parameter = parameters[0]
        if parameter.kind != inspect.Parameter.POSITIONAL_OR_KEYWORD:
            raise ValueError("request scorer must use compute_neighbor_score(request)")
        return
    allowed = (HEN_ARGUMENTS, HEN_MERGED_ARGUMENTS, HEN_UNIFIED_ARGUMENTS)
    if (names not in allowed
            or any(p.kind != inspect.Parameter.POSITIONAL_OR_KEYWORD for p in parameters)
            or any(p.default is not inspect.Parameter.empty for p in parameters[:3])
            or parameters[3].default != 1.0
            or any(p.default is not None for p in parameters[4:])):
        raise ValueError(
            "HEN edge scorer must use the legacy, merged, or unified contract: "
            + HEN_FUNCTION_HEADER
        )
