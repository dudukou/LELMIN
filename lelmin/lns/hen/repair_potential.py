"""Fixed repair-candidate evaluation extracted without changing the formula.

The estimate is a ranking proxy, not an NLP feasibility certificate or bound.
AOS operator selection remains in the existing search implementation.
"""


def score_repair_candidates(data, state, matches, base=1.0,
                            physical_feature=None, action_features=None,
                            action_feature_names=None, action_states=None,
                            solver_context=None, **kwargs):
    """Return one physical potential score per proposed candidate structure."""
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

    if action_states is None or action_features is None or len(action_states) != len(action_features):
        raise ValueError('Candidate structures are required for the physical potential')
    return [potential(candidate) for candidate in action_states]
