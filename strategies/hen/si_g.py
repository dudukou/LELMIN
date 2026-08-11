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
    import random

    quantities = (
        physical_feature.get("edge_quantities")
        if isinstance(physical_feature, dict)
        else None
    )
    if not isinstance(quantities, list) or len(quantities) != len(matches):
        raise ValueError(
            "physical_feature['edge_quantities'] must contain one mapping per edge"
        )

    def clip(value, low=0.0, high=1.0):
        return max(float(low), min(float(high), float(value)))

    def ramp(value, low, high):
        if high <= low:
            return float(value >= high)
        return clip((float(value) - float(low)) / (float(high) - float(low)))

    def physical_value(row, name):
        try:
            return float(row.get(name, 0.0))
        except (AttributeError, TypeError, ValueError):
            return 0.0

    raw_scores = []
    context = (
        physical_feature.get("destroy_context")
        if isinstance(physical_feature, dict)
        else None
    )
    dropped = context.get("dropped", []) if isinstance(context, dict) else []
    destroy_scope = clip(max(1, len(dropped)) / 2.0)

    stagnation_multiplier = 1.0
    if exploration_history and isinstance(exploration_history, dict):
        ref = exploration_history.get("_reference", {})
        stagnation_steps = ref.get("stagnation_steps", 0)
        if stagnation_steps > 10:
            stagnation_multiplier = 0.7 + 0.3 * (
                1.0 - min(1.0, stagnation_steps / 50.0)
            )

    restart_count = 0
    restart_threshold = 1
    if restart_counter and isinstance(restart_counter, dict):
        restart_count = restart_counter.get("count", 0)
        restart_threshold = restart_counter.get("threshold", 1)
    diversity_multiplier = 1.0
    if restart_count > 0 and restart_threshold > 0:
        diversity_multiplier = 1.0 + 0.2 * (restart_count / restart_threshold)

    for index, (hot, cold) in enumerate(matches):
        row = quantities[index] if isinstance(quantities[index], dict) else {}
        value = lambda name: physical_value(row, name)
        is_process = float(hot != "HU" and cold != "CU")
        is_utility = float(hot == "HU" or cold == "CU")

        if int(state[index]) > 0:
            repairability = (
                0.45 * clip(value("post_drop_balance"))
                + 0.35 * clip(value("residual_heat_fit"))
                + 0.20 * clip(value("conditional_capacity_fit"))
            )
            weakness = (
                0.35 * (1.0 - clip(value("actual_q_fraction")))
                + 0.25 * (1.0 - clip(value("heat_load_fraction")))
                + 0.20 * value("low_duty_risk")
            )
            redundancy = clip(max(0.0, value("coverage_slack")) / 2.0)
            thermal_risk = 1.0 - clip(value("temperature_margin"))
            utility_pressure = is_utility * (
                0.55 * clip(value("network_utility_fraction"))
                + 0.45 * clip(value("actual_utility_duty_fraction") / 2.0)
            )
            score = -7.6
            score += 6.0 * repairability
            score += 2.2 * weakness
            score += 1.4 * redundancy
            score += 1.2 * thermal_risk
            score += 1.6 * utility_pressure
            score += 1.2 * is_process
            score += 1.0 * destroy_scope
            chain_affinity = 0.0
            neighbors = [
                j
                for j, (h2, c2) in enumerate(matches)
                if j != index
                and int(state[j]) > 0
                and (h2 == hot or c2 == cold)
            ]
            if neighbors:
                chain_affinity = sum(
                    max(0.0, (1.0 - clip(quantities[j].get("actual_q_fraction", 0.0))))
                    for j in neighbors
                ) / float(len(neighbors))
            score += 1.6 * chain_affinity
            # stage conflicts, prefer cleanly-removable edges
            score += 0.8 * (1.0 - clip(value("stage_conflict") / 4.0))
            score += 0.6 * (1.0 - clip(value("stage_conflict_fraction")))
            # targeting when the network is utility-heavy (fixes e10 weakness)
            net_util = clip(value("network_utility_fraction"))
            util_weight = 1.6 + 2.4 * net_util
            score += (util_weight - 1.6) * clip(value("actual_utility_duty_fraction") / 2.0)
            score += 1.8 * net_util * is_process * clip(value("utility_replacement"))

        else:
            # the repair step proposes structurally sound new matches instead of
            # only mirroring what was just destroyed.
            residual = clip(value("residual_heat_fraction") / 2.0)
            residual_fit = clip((value("residual_heat_fit") + 1.0) / 2.0)
            released_hot = clip(value("released_hot_fraction") / 2.0)
            released_cold = clip(value("released_cold_fraction") / 2.0)
            shared = clip(value("destroy_affinity"))
            residual_compatibility = (
                0.45 * residual_fit
                + 0.35 * residual
                + 0.20 * clip(value("heat_load_fraction"))
            )
            thermal_feasibility = (
                0.35 * ramp(value("temperature_margin"), 0.0, 1.0)
                + 0.30 * clip(value("temperature_overlap") / 2.0)
                + 0.35 * clip(value("thermal_capacity"))
            )
            coverage_recovery = (
                0.65 * clip(value("missing_coverage") / 2.0)
                + 0.35 * clip(max(0.0, -value("coverage_slack")) / 2.0)
            )
            utility_displacement = (
                is_process
                * clip(value("utility_replacement"))
                * (0.5 + 0.5 * clip(value("network_utility_fraction")))
            )
            released_duty_affinity = (
                0.45 * shared
                + 0.25 * clip(value("destroy_shared_both"))
                + 0.15 * released_hot
                + 0.15 * released_cold
            )
            conditional_reroute_fit = clip(value("conditional_capacity_fit")) * (
                0.4 + 0.3 * shared + 0.15 * released_hot + 0.15 * released_cold
            )
            replacement_capacity = (
                0.55 * clip(value("replacement_capacity") / 2.0)
                + 0.45 * clip(value("alternative_capacity") / 2.0)
            )
            stage_feasibility = -(
                0.55 * clip(value("stage_conflict") / 4.0)
                + 0.45 * clip(value("stage_conflict_fraction"))
            )
            utility_backup = is_utility * (
                0.55 * clip(value("missing_coverage") / 2.0) + 0.45 * residual
            )
            score = -2.3
            score += 1.6 * residual_compatibility
            score += 1.8 * thermal_feasibility
            score += 0.4 * coverage_recovery
            score += 1.8 * utility_displacement
            score += 3.2 * released_duty_affinity
            score += 1.5 * conditional_reroute_fit
            score += 1.8 * replacement_capacity
            score += 0.4 * stage_feasibility
            score += 0.7 * utility_backup


        raw_scores.append(max(-50.0, min(50.0, float(score))))

    normalized_scores = [0.5] * len(matches)
    for active in (True, False):
        indices = [
            index
            for index, state_value in enumerate(state)
            if (int(state_value) > 0) is active
        ]
        if not indices:
            continue
        low = min(raw_scores[index] for index in indices)
        high = max(raw_scores[index] for index in indices)
        span = high - low
        if span <= 1e-12:
            continue
        for index in indices:
            normalized_scores[index] = (raw_scores[index] - low) / span

    visit_counts = [0] * len(matches)
    recent_events = (
        exploration_history.get("_recent_events", [])
        if isinstance(exploration_history, dict)
        else []
    )
    if isinstance(recent_events, list):
        for event in recent_events[-50:]:
            if not isinstance(event, dict):
                continue
            touched = set()
            for field in ("dropped", "removed", "added", "stage_changed"):
                values = event.get(field, [])
                if not isinstance(values, (list, tuple, set)):
                    continue
                for v in values:
                    if isinstance(v, int) and 0 <= v < len(matches):
                        touched.add(v)
            for index in touched:
                visit_counts[index] += 1

    max_visit = max(visit_counts, default=0)
    scores = []
    for index, normalized_score in enumerate(normalized_scores):
        dynamic_score = (
            float(normalized_score) * stagnation_multiplier * diversity_multiplier
        )
        visit_bonus = 0.0
        if max_visit > 0:
            visit_bonus = 0.03 * (1.0 - visit_counts[index] / float(max_visit))
        noise = random.uniform(-0.005, 0.005)
        scores.append(float(base) + dynamic_score + visit_bonus + noise)

    return scores

