def compute_neighbor_score(
    data,
    state,
    matches,
    base=1.0,
    qs=None,
    exploration_history=None,
    restart_counter=None,
    physical_feature=None,
    **kwargs,
):
    """Unified edge importance with source-solved conditional reroute value."""
    del data, exploration_history, restart_counter
    rows = physical_feature.get("edge_quantities") if isinstance(physical_feature, dict) else None
    if not isinstance(rows, list) or len(rows) != len(matches):
        rows = [[0.0] * 30 for _ in matches]
        qmax = max(qs or [1.0])
        for i, value in enumerate(qs or []):
            rows[i][0] = float(value) / max(float(qmax), 1e-12)
    has_solver_context = isinstance(kwargs.get("solver_context"), dict)
    add_weights = (-0.277, -0.197, -0.234, 0.078, 0.074, 0.133, -0.005, 0.148, 0.05, 0.153, -0.011, -0.089, 0.29, -0.117)
    drop_weights = (0.065, -2.559, 0.816, 0.008, -0.013, -0.119, 0.16, -0.007, 0.067, 0.066, -0.049, 0.861, -0.09, -0.076)
    add_rules = ((3, -0.041, -0.032, 0.019), (3, -0.996, 0.043, -0.012), (0, 0.078, 0.045, -0.002), (3, -0.044, -0.033, 0.015))
    drop_rules = ((6, -0.447, -0.136, 0.037), (6, 3.081, 0.014, -0.07), (1, 0.768, -0.125, 0.01), (6, 0.379, -0.036, 0.029))
    scores = []
    for i, (h, c) in enumerate(matches):
        row = [float(value) for value in rows[i][:30]]
        if len(row) < 30:
            row.extend([0.0] * (30 - len(row)))
        model_row = row[:12] + [float(h != "HU" and c != "CU"), float(h == "HU")]
        if int(state[i]) > 0:
            score = 1.885 + sum(weight * value for weight, value in zip(drop_weights, model_row))
            rules = drop_rules
            if has_solver_context:
                score -= 1.88 * row[12] + 0.28 * min(4.0, row[17])
                score += 1.09 * row[18] + 0.24 * row[21] + 0.20 * row[6]
        else:
            score = 0.933 + sum(weight * value for weight, value in zip(add_weights, model_row))
            rules = add_rules
            if h != "HU" and c != "CU" and row[3] <= -0.05:
                score -= 8.0
            if has_solver_context:
                score += 1.35 * row[14] + 0.75 * row[20] + 1.60 * row[21] - 0.65 * row[22]
                score += 0.90 * row[23] + 1.00 * row[24] + 0.50 * row[25]
                score += 0.80 * row[26] + 1.30 * row[27] + 0.15 * row[28]
                score += 0.85 * row[20] + 0.35 * row[3] + 0.35 * row[4]
                score += 0.85 * row[8] - 0.40 * row[29]
        for feature_index, threshold, low_value, high_value in rules:
            score += low_value if model_row[feature_index] <= threshold else high_value
        scores.append(max(-100.0, min(100.0, float(base) + score)))
    return scores
