def compute_neighbor_score(request):
    """Score destruction edges and repair candidates from one explicit request.

    The public interface is intentionally small: ``request`` is a dictionary
    containing the HENS state and optional repair candidate bundle.  The
    returned dictionary always has neighbor_scores, repair_scores, and
    joint_scores.  Edge and candidate physics are kept in this one function;
    joint_scores are an audit view and are not the primary ranking.
    """
    if not isinstance(request, dict):
        raise TypeError("request must be a dictionary")
    data = request.get("data")
    state = request.get("state")
    matches = request.get("matches") or []
    base = request.get("base", 1.0)
    hot_counts = request.get("hot_counts")
    cold_counts = request.get("cold_counts")
    qs = request.get("qs")
    exploration_history = request.get("exploration_history")
    restart_counter = request.get("restart_counter")
    physical_feature = request.get("physical_feature")
    solver_context = request.get("solver_context")
    source_state = request.get("source_state")
    action_features = request.get("action_features")
    action_feature_names = request.get("action_feature_names")
    action_states = request.get("action_states")
    candidate_bundle = request.get("candidate_bundle")

    # A complete bundle is projected into the same explicit candidate arrays
    # used by the physical potential calculation.
    bundle = candidate_bundle if isinstance(candidate_bundle, dict) else {}
    repairs = bundle.get("repair_actions", [])
    if not isinstance(repairs, (list, tuple)):
        repairs = []
    if action_states is None and repairs:
        action_states = [row.get("state", []) for row in repairs
                         if isinstance(row, dict)]
    if action_features is None and repairs:
        action_features = []
        for index, row in enumerate(repairs):
            item = {}
            if isinstance(row, dict) and isinstance(row.get("features"), dict):
                item.update(row["features"])
            if isinstance(row, dict):
                item["destroy_id"] = row.get("destroy_id", index)
            action_features.append(item)
    if action_states is not None:
        action_states = list(action_states)
        if not isinstance(action_features, (list, tuple)) or len(action_features) != len(action_states):
            action_features = list(action_features) if isinstance(action_features, (list, tuple)) else []
            action_features = list(action_features[:len(action_states)])
            action_features.extend({} for _ in range(len(action_states)-len(action_features)))

    import math


    thin, thout, hh, fh = data[0:4]
    tcin, tcout, hc, fc = data[4:8]
    hot_load = {h: (thin[h] - thout[h]) * fh[h] for h in thin}
    cold_load = {c: (tcout[c] - tcin[c]) * fc[c] for c in tcin}
    scale = max(1.0, data[13] * sum(hot_load.values()) + data[8] * sum(cold_load.values()))

    def lmtd(a, b):
        a, b = max(0.1, a), max(0.1, b)
        return 0.5 * (a + b) if abs(a - b) < 0.1 else (a - b) / math.log(a / b)

    rows = (physical_feature or {}).get('edge_quantities', [])
    quantities = solver_context or {}
    actual_q = quantities.get('actual_q', [0.0] * len(matches))
    actual_area = quantities.get('actual_area', [0.0] * len(matches))
    source = source_state if source_state is not None else quantities.get('state_key', state)
    pending = [j for j, (h, c) in enumerate(matches)
               if state[j] > 0 and source[j] == 0 and h != 'HU' and c != 'CU']
    hot_pending = {h: sum(matches[j][0] == h for j in pending) for h in thin}
    cold_pending = {c: sum(matches[j][1] == c for j in pending) for c in tcin}
    reserved_h = dict.fromkeys(thin, 0.0)
    reserved_c = dict.fromkeys(tcin, 0.0)
    for j in pending:
        h, c = matches[j]
        f = rows[j] if j < len(rows) else {}
        supply = hot_load[h] * max(0.0, float(f.get('post_drop_hot_residual_fraction', 1.0)))
        demand = cold_load[c] * max(0.0, float(f.get('post_drop_cold_residual_fraction', 1.0)))
        q = min(supply / hot_pending[h], demand / cold_pending[c],
                min(fh[h], fc[c]) * max(0.0, thin[h] - tcin[c] - data[21]))
        reserved_h[h] += q
        reserved_c[c] += q
    recovery = {}
    for i, (h, c) in enumerate(matches):
        if h == 'HU' or c == 'CU':
            continue
        f = rows[i] if i < len(rows) else {}
        remaining_h = hot_load[h] * max(0.0, float(f.get('post_drop_hot_residual_fraction', 1.0)))
        remaining_c = cold_load[c] * max(0.0, float(f.get('post_drop_cold_residual_fraction', 1.0)))
        remaining_h = max(0.0, remaining_h - reserved_h[h])
        remaining_c = max(0.0, remaining_c - reserved_c[c])
        driving = max(0.0, thin[h] - tcin[c] - data[21])
        q = min(remaining_h, remaining_c, min(fh[h], fc[c]) * driving)
        dt = lmtd(thin[h] - tcin[c] - q / fc[c], thin[h] - tcin[c] - q / fh[h])
        conductance = 1.0 / (1.0 / hh[h] + 1.0 / hc[c])
        area = q / (conductance * dt)
        capital = data[18] + data[19] * area ** data[20]
        efficiency = max(0.0, (data[8] + data[13]) * q - capital) / scale
        efficiency /= (1.0 + dt / max(1.0, data[21])) ** 0.5
        close_h = q / max(1.0, remaining_h)
        close_c = q / max(1.0, remaining_c)
        recovery[i] = (efficiency, close_h, close_c)
    # Allocate remaining heat by shifted temperature intervals. Higher-grade
    # cold demand is served first; competing matches share finite hot capacity.
    # This is a virtual allocation for ranking, not the NLP's heat solution.
    hot_remaining = dict.fromkeys(thin, 0.0)
    cold_remaining = dict.fromkeys(tcin, 0.0)
    heat_capacity = {}
    for i, (h, c) in enumerate(matches):
        if h == 'HU' or c == 'CU':
            continue
        f = rows[i] if i < len(rows) else {}
        rh = hot_load[h] * max(0.0, float(f.get('post_drop_hot_residual_fraction', 1.0)))
        rc = cold_load[c] * max(0.0, float(f.get('post_drop_cold_residual_fraction', 1.0)))
        rh = max(0.0, rh - reserved_h[h])
        rc = max(0.0, rc - reserved_c[c])
        hot_remaining[h] = max(hot_remaining[h], rh)
        cold_remaining[c] = max(cold_remaining[c], rc)
        heat_capacity[i] = min(rh, rc, min(fh[h], fc[c]) * max(0.0, thin[h] - tcin[c] - data[21]))
    shift = 0.5 * data[21]
    hot_intervals = {h: (thout[h] + hot_remaining[h] / fh[h] - shift, thout[h] - shift)
                     for h in thin}
    cold_intervals = {c: (tcout[c] + shift, tcout[c] - cold_remaining[c] / fc[c] + shift)
                      for c in tcin}
    levels = sorted({t for a, b in list(hot_intervals.values()) + list(cold_intervals.values())
                     for t in (a, b)}, reverse=True)
    inventory = dict.fromkeys(thin, 0.0)
    virtual_heat = dict.fromkeys(heat_capacity, 0.0)
    eligible_pairs = [(i, h, c) for i, (h, c) in enumerate(matches)
                      if i in heat_capacity and state[i] == 0 and heat_capacity[i] > 0.0]
    for upper, lower in zip(levels, levels[1:]):
        mid = 0.5 * (upper + lower)
        width = upper - lower
        for h, (a, b) in hot_intervals.items():
            if b < mid < a:
                inventory[h] += fh[h] * width
        demand = {c: fc[c] * width if b < mid < a else 0.0
                  for c, (a, b) in cold_intervals.items()}
        for sweep in range(3):
            weights = {}
            totals = dict.fromkeys(thin, 0.0)
            for i, h, c in eligible_pairs:
                if inventory[h] <= 0.0 or demand[c] <= 0.0 or virtual_heat[i] >= heat_capacity[i]:
                    continue
                # Reusing a virtual match approximates the fixed installation cost.
                reuse = 1.0 + 4.0 * virtual_heat[i] / max(0.1, heat_capacity[i])
                weights[i] = demand[c] * reuse
                totals[h] += weights[i]
            proposals = {i: min(heat_capacity[i] - virtual_heat[i],
                         inventory[h] * weights[i] / max(0.1, totals[h]))
                         for i, h, c in eligible_pairs if i in weights}
            incoming = dict.fromkeys(tcin, 0.0)
            for i, h, c in eligible_pairs:
                incoming[c] += proposals.get(i, 0.0)
            transfer = 0.0
            for i, h, c in eligible_pairs:
                q = proposals.get(i, 0.0) * min(1.0, demand[c] / max(0.1, incoming[c]))
                # Demand scaling is fixed within a simultaneous allocation sweep.
                virtual_heat[i] += q
                inventory[h] = max(0.0, inventory[h] - q)
                transfer += q
            for c in demand:
                demand[c] = max(0.0, demand[c] - min(demand[c], incoming[c]))
            if transfer <= 0.0:
                break
    hot_served = {h: sum(virtual_heat[i] for i, hh_, c in eligible_pairs if hh_ == h) for h in thin}
    cold_served = {c: sum(virtual_heat[i] for i, h, cc in eligible_pairs if cc == c) for c in tcin}

    scores = []
    for i, (h, c) in enumerate(matches):
        if h != 'HU' and c != 'CU':
            efficiency, close_h, close_c = recovery[i]
            if state[i] == 0:
                score = efficiency * (close_h ** 1.0 + close_c ** 1.0)
                f = rows[i] if i < len(rows) else {}
                gap = max(0.0, float(f.get('missing_coverage', 0.0)))
                gap += max(0.0, float(f.get('released_hot_fraction', 0.0)))
                gap += max(0.0, float(f.get('released_cold_fraction', 0.0)))
                score *= 1.0 + 10.0 * gap
                # Fraction of this match's capacity supported by shared heat supply.
                support = virtual_heat.get(i, 0.0) / max(0.1, heat_capacity.get(i, 0.0))
                score *= (0.1 + support) ** 2.0
            else:
                f = rows[i] if i < len(rows) else {}
                q = max(actual_q[i] if i < len(actual_q) else 0.0,
                        min(hot_load[h], cold_load[c]) * max(0.0, float(f.get('actual_q_fraction', 0.0))))
                area = actual_area[i] if i < len(actual_area) else 0.0
                if area <= 0.0:
                    conductance = 1.0 / (1.0 / hh[h] + 1.0 / hc[c])
                    area = q / (conductance * lmtd(thin[h] - tcin[c] - q / fc[c], thin[h] - tcin[c] - q / fh[h]))
                annual_capital = data[18] + data[19] * area ** data[20]
                avoided_utility = (data[8] + data[13]) * q
                score = (annual_capital - avoided_utility) / max(1.0, annual_capital + avoided_utility)
        elif state[i] > 0:
            values = [efficiency * (close_c if h == 'HU' else close_h) ** 1.0
                      for j, (efficiency, close_h, close_c) in recovery.items()
                      if state[j] == 0 and (matches[j][1] == c if h == 'HU' else matches[j][0] == h)]
            score = max(values, default=0.0)
            recoverable = (cold_served[c] / max(0.1, cold_remaining[c]) if h == 'HU'
                           else hot_served[h] / max(0.1, hot_remaining[h]))
            score *= (0.1 + min(1.0, recoverable)) ** 4.0
        else:
            score = 0.0
        scores.append(float(base) + score)

    # Action-priority layer: bounded, local corrections to the physical SI-G.
    # It uses only public context already passed by the frozen framework.
    history = exploration_history if isinstance(exploration_history, dict) else {}
    reference = history.get("_reference", {})
    stagnant = max(0.0, float(reference.get("stagnation_steps", 0.0)))
    restart = max(0.0, float((restart_counter or {}).get("count", 0.0)))
    recent = history.get("_recent_events", [])
    repeated = [0.0] * len(scores)
    failures = [0.0] * len(scores)
    for event in recent[-12:]:
        if not isinstance(event, dict):
            continue
        is_failure = bool(event.get("repeated")) or bool(event.get("cache_hit"))
        for edge in event.get("dropped", []):
            if isinstance(edge, int) and 0 <= edge < len(scores):
                repeated[edge] += 1.0
                failures[edge] += float(is_failure)
    lo = min(scores, default=float(base))
    span = max(max(scores, default=float(base)) - lo, 1.0)
    phase = int(stagnant) + 13 * int(restart)

    def clip(value, low=0.0, high=1.0):
        return max(low, min(high, float(value)))

    def deterministic_jitter(index):
        key = (index + 1) * 1103515245 + (phase + 1) * 12345
        key = (key ^ (key >> 16)) & 0x7fffffff
        return (key % 1000) / 1000.0

    stage = clip(max((stagnant - 6.0) / 12.0, restart / 2.0))
    corrections = []
    for i, (h, c) in enumerate(matches):
        if h == "HU" or c == "CU":
            corrections.append(0.0)
            continue
        f = rows[i] if i < len(rows) else {}
        coverage_gap = clip(
            max(0.0, float(f.get("missing_coverage", 0.0)))
            + max(0.0, float(f.get("released_hot_fraction", 0.0)))
            + max(0.0, float(f.get("released_cold_fraction", 0.0)))
        )
        driving = max(0.0, thin[h] - tcin[c] - data[21])
        temperature_margin = clip(driving / max(1.0, 2.0 * data[21]))
        capacity = clip(heat_capacity.get(i, 0.0) / max(1.0, min(hot_load[h], cold_load[c])))
        economic = clip(recovery.get(i, (0.0, 0.0, 0.0))[0])
        novelty = 1.0 / (1.0 + repeated[i])
        failure_penalty = clip(failures[i] / 2.0)
        urgency = (0.35 * coverage_gap + 0.25 * temperature_margin
                   + 0.20 * capacity + 0.20 * economic)
        priority = clip(urgency + 0.15 * novelty - 0.20 * failure_penalty, -1.0, 1.0)
        exploratory = 0.05 * stage * (2.0 * deterministic_jitter(i) - 1.0)
        corrections.append(span * (0.12 * priority + exploratory))
    # The correction is deliberately bounded; it cannot replace the physical score.
    scores = [value + max(-0.20 * span, min(0.20 * span, delta))
              for value, delta in zip(scores, corrections)]
    neighbor_scores = scores
    # The candidate scorer is kept private so this module exposes one public
    # SI-G function while preserving the early-morning physical logic.
    import math

    thin, thout, hh, fh = data[0:4]
    tcin, tcout, hc, fc = data[4:8]
    hot_load = {h: (thin[h] - thout[h]) * fh[h] for h in thin}
    cold_load = {c: (tcout[c] - tcin[c]) * fc[c] for c in tcin}
    scale = max(1.0, data[13] * sum(hot_load.values()) + data[8] * sum(cold_load.values()))
    cache = {}

    def residual_heating(used_h, used_c):
        # Empirical future-heat estimate: remaining stream-end intervals.
        # Future stage rearrangement can invalidate this approximation;
        # it is not a feasibility constraint or a certified global bound.
        shift = 0.5 * data[21]
        hot = [(max(thout[h], thin[h] - used_h.get(h, 0.0) / fh[h]) - shift,
                thout[h] - shift, fh[h]) for h in thin]
        cold = [(tcout[c] + shift,
                 min(tcout[c], tcin[c] + used_c.get(c, 0.0) / fc[c]) + shift, fc[c])
                for c in tcin]
        levels = sorted({t for a, b, cp in hot + cold for t in (a, b)}, reverse=True)
        carry = minimum = 0.0
        for upper, lower in zip(levels, levels[1:]):
            mid = 0.5 * (upper + lower)
            capacity = sum(cp for a, b, cp in hot if b < mid < a)
            capacity -= sum(cp for a, b, cp in cold if b < mid < a)
            carry += capacity * (upper - lower)
            minimum = min(minimum, carry)
        return -minimum

    heating_floor = residual_heating({}, {})
    current_q = (solver_context or {}).get('actual_q', [])
    source_h = {h: sum(current_q[i] for i, (hh_, c) in enumerate(matches)
                      if i < len(current_q) and hh_ == h and c != 'CU') for h in thin}
    source_c = {c: sum(current_q[i] for i, (h, cc) in enumerate(matches)
                      if i < len(current_q) and cc == c and h != 'HU') for c in tcin}
    source_opportunity_loss = (data[8] + data[13]) * max(
        0.0, residual_heating(source_h, source_c) - heating_floor)

    def lmtd(a, b):
        a, b = max(0.1, a), max(0.1, b)
        return 0.5 * (a + b) if abs(a - b) < 0.1 else (a - b) / math.log(a / b)

    def potential(local):
        key = tuple(local)
        if key in cache:
            return cache[key]
        edges = [(i, h, c) for i, (h, c) in enumerate(matches)
                 if local[i] > 0 and h != 'HU' and c != 'CU']
        heat = {i: 0.0 for i, h, c in edges}
        hot_rows = {h: [(i, c) for i, hh_, c in edges if hh_ == h] for h in thin}
        cold_rows = {c: [(i, h) for i, h, cc in edges if cc == c] for c in tcin}

        def temperatures(i, h, c):
            hot_in = thin[h] - sum(heat[j] for j, _ in hot_rows[h]
                                  if local[j] < local[i]) / fh[h]
            cold_in = tcin[c] + sum(heat[j] for j, _ in cold_rows[c]
                                   if local[j] > local[i]) / fc[c]
            hot_out = hot_in - sum(heat[j] for j, _ in hot_rows[h]
                                  if local[j] == local[i]) / fh[h]
            cold_out = cold_in + sum(heat[j] for j, _ in cold_rows[c]
                                    if local[j] == local[i]) / fc[c]
            return hot_in, hot_out, cold_in, cold_out

        hu = {c for i, (h, c) in enumerate(matches) if h == 'HU' and local[i] > 0}
        cu = {h for i, (h, c) in enumerate(matches) if c == 'CU' and local[i] > 0}
        groups = [(hot_load[h], [i for i, _ in hot_rows[h]], h not in cu)
                  for h in thin]
        groups += [(cold_load[c], [i for i, _ in cold_rows[c]], c not in hu)
                   for c in tcin]
        lower = {i: 0.0 for i, h, c in edges}
        upper = {i: min(hot_load[h], cold_load[c],
                       min(fh[h], fc[c]) * max(0.0, thin[h] - tcin[c] - data[21]))
                 for i, h, c in edges}
        # Each endpoint approach is an affine inequality in heat loads:
        # sum(a_i * q_i) <= inlet temperature gap minus EMAT.
        # All a_i are nonnegative. A common-stage group shares stream outlets.
        thermal = []
        for i, h, c in edges:
            for hot_equal, cold_equal in ((False, True), (True, False)):
                coefficients = {}
                for j, _ in hot_rows[h]:
                    if local[j] < local[i] or (hot_equal and local[j] == local[i]):
                        coefficients[j] = coefficients.get(j, 0.0) + 1.0 / fh[h]
                for j, _ in cold_rows[c]:
                    if local[j] > local[i] or (cold_equal and local[j] == local[i]):
                        coefficients[j] = coefficients.get(j, 0.0) + 1.0 / fc[c]
                thermal.append((thin[h] - tcin[c] - data[21], coefficients))
        for h in cu:
            thermal.append((thin[h] - data[16] - data[21],
                            {i: 1.0 / fh[h] for i, _ in hot_rows[h]}))
        for c in hu:
            thermal.append((data[11] - tcin[c] - data[21],
                            {i: 1.0 / fc[c] for i, _ in cold_rows[c]}))
        # Conservation: a stream without utility must transfer its full duty.
        # Each edge inherits the duty that its neighbours cannot carry.
        for sweep in range(6):
            changed = False
            for duty, indices, required in groups:
                total_lo = sum(lower[i] for i in indices)
                total_hi = sum(upper[i] for i in indices)
                for i in indices:
                    lo = max(lower[i], duty - total_hi + upper[i]) if required else lower[i]
                    hi = min(upper[i], max(0.0, duty - total_lo + lower[i]))
                    changed = changed or lo > lower[i] or hi < upper[i]
                    lower[i], upper[i] = lo, hi
            for capacity, coefficients in thermal:
                committed = sum(weight * lower[i] for i, weight in coefficients.items())
                for i, weight in coefficients.items():
                    hi = min(upper[i], max(0.0, lower[i] + (capacity - committed) / weight))
                    changed = changed or hi < upper[i]
                    upper[i] = hi
            if not changed:
                break
        # Necessary balance failures are separated from uncertain cost estimates.
        roundoff = math.ulp(max(1.0, max(hot_load.values()), max(cold_load.values())))
        roundoff *= 6.0 * (1 + len(edges)) ** 2
        impossible = any(lower[i] > upper[i] + roundoff
                         for i in lower)
        impossible = impossible or any(upper[i] <= 0.0 for i in upper)
        for duty, indices, required in groups:
            tolerance = roundoff
            if required and sum(upper[i] for i in indices) < duty - tolerance:
                impossible = True
            if not required and duty - sum(lower[i] for i in indices) <= tolerance:
                impossible = True
        impossible = impossible or any(
            sum(weight * lower[i] for i, weight in coefficients.items())
            > capacity + roundoff for capacity, coefficients in thermal)
        heat = {i: min(upper[i], lower[i]) for i in lower}
        # Fill only uncommitted capacity; leave a small positive estimate for
        # installed utility exchangers. This estimate is not an NLP constraint.
        for sweep in range(4):
            room_h = {h: max(0.0, hot_load[h] - sum(heat[i] for i, _ in hot_rows[h])
                            - (0.1 if h in cu else 0.0)) for h in thin}
            room_c = {c: max(0.0, cold_load[c] - sum(heat[i] for i, _ in cold_rows[c])
                            - (0.1 if c in hu else 0.0)) for c in tcin}
            free = {i: max(0.0, upper[i] - heat[i]) for i in heat}
            total_h = {h: sum(free[i] for i, _ in hot_rows[h]) for h in thin}
            total_c = {c: sum(free[i] for i, _ in cold_rows[c]) for c in tcin}
            increase = {i: min(free[i],
                         room_h[h] * free[i] / max(0.1, total_h[h]),
                         room_c[c] * free[i] / max(0.1, total_c[c])) for i, h, c in edges}
            fractions = dict.fromkeys(heat, 1.0)
            for capacity, coefficients in thermal:
                available = max(0.0, capacity - sum(weight * heat[i]
                                for i, weight in coefficients.items()))
                requested = sum(weight * increase[i] for i, weight in coefficients.items())
                fraction = min(1.0, available / requested) if requested > 0.0 else 1.0
                for i in coefficients:
                    fractions[i] = min(fractions[i], fraction)
            heat = {i: heat[i] + increase[i] * fractions[i] for i in heat}

        used_h = {h: sum(heat[i] for i, _ in hot_rows[h]) for h in thin}
        used_c = {c: sum(heat[i] for i, _ in cold_rows[c]) for c in tcin}
        hu = {c for i, (h, c) in enumerate(matches) if h == 'HU' and local[i] > 0}
        cu = {h for i, (h, c) in enumerate(matches) if c == 'CU' and local[i] > 0}
        cost = data[18] * sum(x > 0 for x in local)
        violation = sum(max(0.0, used_h[h] - hot_load[h]) for h in thin)
        violation += sum(max(0.0, used_c[c] - cold_load[c]) for c in tcin)
        for i, h, c in edges:
            a, b, c_in, d = temperatures(i, h, c)
            conductance = 1.0 / (1.0 / hh[h] + 1.0 / hc[c])
            area = heat[i] / (conductance * lmtd(a - d, b - c_in))
            cost += 1.0 * data[19] * area ** data[20]
            violation += max(0.0, data[21] - min(a - d, b - c_in)) * min(fh[h], fc[c])
        for h in thin:
            residual = max(0.0, hot_load[h] - used_h[h])
            cost += data[13] * residual
            if h not in cu:
                violation += residual
            elif residual > 0.0:
                t_in = thin[h] - used_h[h] / fh[h]
                conductance = 1.0 / (1.0 / hh[h] + 1.0 / data[17])
                violation += max(0.0, data[21] - min(t_in - data[16], thout[h] - data[15])) * fh[h]
                area = residual / (conductance * lmtd(t_in - data[16], thout[h] - data[15]))
                cost += 1.0 * data[14] * area ** data[20]
        for c in tcin:
            residual = max(0.0, cold_load[c] - used_c[c])
            cost += data[8] * residual
            if c not in hu:
                violation += residual
            elif residual > 0.0:
                t_in = tcin[c] + used_c[c] / fc[c]
                conductance = 1.0 / (1.0 / data[12] + 1.0 / hc[c])
                violation += max(0.0, data[21] - min(data[10] - tcout[c], data[11] - t_in)) * fc[c]
                area = residual / (conductance * lmtd(data[10] - tcout[c], data[11] - t_in))
                cost += 1.0 * data[9] * area ** data[20]
        burden = max(0.0, cost + 5.0 * (data[8] + data[13]) * violation)
        opportunity_loss = (data[8] + data[13]) * max(
            0.0, residual_heating(used_h, used_c) - heating_floor)
        burden += opportunity_loss
        reference = max(1.0, float((solver_context or {}).get('tac', scale))
                        + source_opportunity_loss)
        installed = max(1, sum(local[i] > 0 and state[i] == 0
                               and h != 'HU' and c != 'CU'
                               for i, (h, c) in enumerate(matches)))
        gain = (reference - burden) / reference
        # Coordinate large changes when little heat has been recovered.
        # As recovery approaches its physical target, prefer smaller refinements.
        recovery_target = max(1.0, sum(cold_load.values()) - heating_floor)
        recovery_fraction = min(1.0, max(0.0, sum(source_h.values()) / recovery_target))
        value = gain / installed ** (recovery_fraction ** 2.0)
        score = value / (1.0 + abs(value)) - 2.0 * float(impossible)
        cache[key] = score
        return score

    if action_states is not None and action_features is not None and len(action_states) == len(action_features):
        repair_scores = [potential(candidate) for candidate in action_states]
    else:
        repair_scores = []

    if action_states is None or len(action_states) == 0:
        repair_scores = []

    # Bundle-owned joint ranking: reproduce the original ablation exactly.
    # A destroy score is the mean SI-G score of its dropped edges; a repair
    # action is joined by destroy_id; paired score is the original sum.
    destroy_actions = bundle.get("destroy_actions", [])
    if not isinstance(destroy_actions, (list, tuple)):
        destroy_actions = []
    destroy_scores = []
    for destroy_index, destroy in enumerate(destroy_actions):
        dropped = destroy.get("dropped", ()) if isinstance(destroy, dict) else ()
        valid = []
        for edge in dropped if isinstance(dropped, (list, tuple)) else ():
            try:
                edge_index = int(edge)
            except (TypeError, ValueError):
                continue
            if 0 <= edge_index < len(neighbor_scores):
                valid.append(float(neighbor_scores[edge_index]))
        destroy_scores.append(
            sum(valid) / len(valid) if valid else float(base)
        )

    # If this call was made through the action-aware path without a bundle,
    # construct the same join records from the explicit action arrays.
    if not repairs and isinstance(action_states, (list, tuple)):
        for index, action_state in enumerate(action_states):
            feature = {}
            if isinstance(action_features, (list, tuple)) and index < len(action_features):
                if isinstance(action_features[index], dict):
                    feature = dict(action_features[index])
            repairs.append({
                "destroy_id": feature.get("destroy_id", index),
                "state": action_state,
                "features": feature,
            })

    joint_scores = []
    for repair_index, repair_score in enumerate(repair_scores):
        destroy_id = repair_index
        if repair_index < len(repairs) and isinstance(repairs[repair_index], dict):
            destroy_id = repairs[repair_index].get("destroy_id", repair_index)
        try:
            destroy_index = int(destroy_id)
        except (TypeError, ValueError):
            destroy_index = -1
        destroy_score = (
            float(destroy_scores[destroy_index])
            if 0 <= destroy_index < len(destroy_scores)
            else float(base)
        )
        try:
            repair_value = float(repair_score)
        except (TypeError, ValueError):
            repair_value = float(base)
        joint_scores.append({
            "destroy_id": destroy_id,
            "repair_index": repair_index,
            "destroy_score": destroy_score,
            "repair_score": repair_value,
            "score": destroy_score + repair_value,
        })

    # The historical bundle scorer consumed pairs in descending score order.
    # Preserve that ordering so BUNDLE_SCORING=1 changes neither selection
    # semantics nor candidate order relative to the original ablation.
    joint_scores.sort(key=lambda row: (-float(row.get("score", 0.0)), int(row.get("destroy_id", 0) or 0), int(row.get("repair_index", 0))))

    return {
        "neighbor_scores": neighbor_scores,
        "repair_scores": repair_scores,
        "destroy_scores": destroy_scores,
        "joint_scores": joint_scores,
    }