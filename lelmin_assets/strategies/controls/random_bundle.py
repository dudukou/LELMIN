"""Random-score control for the unified bundle contract."""

def compute_neighbor_score(
    data, state, matches, base=1.0,
    hot_counts=None, cold_counts=None, qs=None,
    exploration_history=None, restart_counter=None,
    physical_feature=None, solver_context=None, source_state=None,
    action_features=None, action_feature_names=None, action_states=None,
    candidate_bundle=None,
):
    """Return random edge/repair priorities with historical bundle joining.

    The random values are the only random component.  Candidate joining uses
    the same dropped-edge mean and destroy-plus-repair score as the ablation.
    """
    import random

    neighbor_scores = [float(base) + random.random() for _ in (matches or [])]
    bundle = candidate_bundle if isinstance(candidate_bundle, dict) else {}
    repairs = bundle.get("repair_actions", [])
    repairs = list(repairs) if isinstance(repairs, (list, tuple)) else []
    if not repairs and isinstance(action_states, (list, tuple)):
        repairs = []
        for index, item in enumerate(action_states):
            feature = {}
            if isinstance(action_features, (list, tuple)) and index < len(action_features):
                if isinstance(action_features[index], dict):
                    feature = dict(action_features[index])
            repairs.append({"destroy_id": feature.get("destroy_id", index), "state": item, "features": feature})

    repair_scores = [float(base) + random.random() for _ in repairs]
    destroys = bundle.get("destroy_actions", [])
    destroys = list(destroys) if isinstance(destroys, (list, tuple)) else []
    destroy_scores = []
    for destroy in destroys:
        dropped = destroy.get("dropped", ()) if isinstance(destroy, dict) else ()
        values = []
        for edge in dropped if isinstance(dropped, (list, tuple)) else ():
            try:
                edge = int(edge)
            except (TypeError, ValueError):
                continue
            if 0 <= edge < len(neighbor_scores):
                values.append(float(neighbor_scores[edge]))
        destroy_scores.append(sum(values) / len(values) if values else float(base))

    joint_scores = []
    for index, repair_score in enumerate(repair_scores):
        row = repairs[index] if index < len(repairs) else {}
        destroy_id = row.get("destroy_id", index) if isinstance(row, dict) else index
        try:
            dindex = int(destroy_id)
        except (TypeError, ValueError):
            dindex = -1
        destroy_score = destroy_scores[dindex] if 0 <= dindex < len(destroy_scores) else float(base)
        joint_scores.append({
            "destroy_id": destroy_id,
            "repair_index": index,
            "destroy_score": destroy_score,
            "repair_score": repair_score,
            "score": destroy_score + repair_score,
        })
    joint_scores.sort(key=lambda row: (-float(row["score"]), int(row.get("destroy_id", 0) or 0), int(row["repair_index"])))
    return {"neighbor_scores": neighbor_scores, "repair_scores": repair_scores, "destroy_scores": destroy_scores, "joint_scores": joint_scores}
