"""Bounded score-guided general m×n repair, distinct from connected chains.

No reference topology, case identifier, future heat duties, or target action is
read here. The scoring callback is the existing per-edge SI-G interface.
"""
from __future__ import annotations

import os
import math
from itertools import combinations, islice, product

from ...common import finite_scores, state_key
from ..physics import (
    _thermal_edge_profiles, _valid_hen_solve_context,
    build_hen_public_edge_features, pack_hen_public_physical_feature,
    unpack_hen_public_edge_quantities,
)
from ..strategy import canonical_hen_score_fn
from ..types import HEN_PUBLIC_EDGE_FEATURE_NAMES, coverage_counts


def _integer(name, default, lower, upper):
    try:
        value = int(os.environ.get(name, str(default)))
    except ValueError:
        value = default
    return max(lower, min(upper, value))


def _connected(indices, matches):
    remaining = set(indices)
    if not remaining:
        return True
    reached = {remaining.pop()}
    while remaining:
        neighbors = {i for i in remaining if any(
            (matches[i][0] == matches[j][0] and matches[i][0] != 'HU') or
            (matches[i][1] == matches[j][1] and matches[i][1] != 'CU') for j in reached)}
        if not neighbors:
            return False
        reached |= neighbors
        remaining -= neighbors
    return True


def _order_signature(state, process_rows):
    """Relative process-stream order, independent of unused stage numbers."""
    streams = {}
    for index, hot, cold in process_rows:
        stage = state[index]
        if stage <= 0:
            continue
        streams.setdefault(hot, {}).setdefault(stage, []).append(cold)
        streams.setdefault(cold, {}).setdefault(stage, []).append(hot)
    return tuple((stream, tuple(tuple(sorted(neighbors)) for _, neighbors in sorted(groups.items())))
                 for stream, groups in sorted(streams.items()))


def _top_sets(indices, scores, count, width, limit):
    ranked = sorted(indices, key=lambda i: (-scores[i], i))[:max(width, count)]
    rows = [(sum(scores[i] for i in group), tuple(sorted(group)))
            for group in combinations(ranked, count)]
    rows.sort(key=lambda row: (-row[0], row[1]))
    return [(rank, group, value / count) for rank, (value, group) in enumerate(rows[:limit], 1)]


def _sequential_add_sets(inactive, damaged, removed, score, count, width, limit):
    """Re-score after tentative additions; no target or physical rule here.

    The scorer sees the tentative structure and decides how remaining edges
    change in value. The same procedure applies to random and physical SI-G.
    """
    beam = [(0.0, ())]
    for depth in range(count):
        proposals = {}
        for accumulated, prefix in beam:
            local = list(damaged)
            for index in prefix:
                local[index] = 1
            values = score(local, removed)
            available = [i for i in inactive if i not in prefix]
            ordered = sorted(available, key=lambda i: (-values[i], i))[:max(width, count)]
            for index in ordered:
                group = tuple(sorted(prefix + (index,)))
                total = accumulated + values[index]
                if group not in proposals or total > proposals[group]:
                    proposals[group] = total
        beam = sorted(((value, group) for group, value in proposals.items()),
                      key=lambda row: (-row[0], row[1]))[:limit]
        if not beam:
            break
    return [(rank, group, value / count) for rank, (value, group) in enumerate(beam, 1)
            if len(group) == count]


def _stage_slack(state, process_rows, max_stage):
    """Prefer equivalent encodings with room for future stream insertions."""
    streams = {}
    for index, hot, cold in process_rows:
        streams.setdefault(hot, set()).add(state[index])
        streams.setdefault(cold, set()).add(state[index])
    return sum(math.log(b - a) for stages in streams.values()
               for a, b in zip([0] + sorted(stages), sorted(stages) + [max_stage + 1]))


def _compact_stream_stages(state, process_rows, max_stage):
    """Encode the same per-stream orders in the available integer stages.

    Equality is imposed only on matches sharing a process stream. Independent
    matches need not retain an accidental shared numeric stage label.
    """
    streams = {}
    for index, hot, cold in process_rows:
        for stream in (hot, cold):
            streams.setdefault(stream, {}).setdefault(state[index], []).append(index)
    return _encode_stream_groups(state, process_rows, streams, max_stage)


def _encode_stream_groups(state, process_rows, streams, max_stage, preferred=None):
    parents = {index: index for index, _, _ in process_rows}

    def find(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    for groups in streams.values():
        for indices in groups.values():
            for index in indices[1:]:
                parents[find(index)] = find(indices[0])
    graph = {find(i): set() for i in parents}
    for groups in streams.values():
        ordered = [find(indices[0]) for _, indices in sorted(groups.items())]
        for left, right in zip(ordered, ordered[1:]):
            if left == right:
                return None
            graph[left].add(right)
    degrees = dict.fromkeys(graph, 0)
    for neighbors in graph.values():
        for right in neighbors:
            degrees[right] += 1
    queue = sorted(i for i, degree in degrees.items() if degree == 0)
    level = dict.fromkeys(graph, 1)
    seen = 0
    order = []
    while queue:
        left = queue.pop()
        seen += 1
        order.append(left)
        for right in graph[left]:
            level[right] = max(level[right], level[left] + 1)
            degrees[right] -= 1
            if degrees[right] == 0:
                queue.append(right)
    if seen != len(graph) or max(level.values(), default=0) > max_stage:
        return None
    if preferred is not None:
        # Keep existing stage numbers where the partial order permits it.
        # Earliest-only compaction can unnecessarily change every retained
        # variable and exhaust the effective-neighborhood budget.
        latest = dict.fromkeys(graph, max_stage)
        predecessors = {i: set() for i in graph}
        for left, neighbors in graph.items():
            for right in neighbors:
                predecessors[right].add(left)
        for left in reversed(order):
            if graph[left]:
                latest[left] = min(latest[right] - 1 for right in graph[left])
        anchors = {i: [] for i in graph}
        for index in parents:
            if preferred[index] > 0:
                anchors[find(index)].append(int(preferred[index]))
        for left in order:
            lower = max((level[p] + 1 for p in predecessors[left]), default=1)
            values = sorted(anchors[left])
            wanted = values[len(values) // 2] if values else lower
            level[left] = max(lower, min(latest[left], wanted))
    out = state.copy()
    for index in parents:
        out[index] = level[find(index)]
    return out


def _stream_insertions(source, topology, process_rows, added, max_stage, limit):
    """Place additions independently along their hot and cold streams.

    Shared numeric labels on unrelated retained matches must not force a new
    match to be simultaneously tied on both streams. Orders are reconciled
    by the DAG; conflicting orders and excessive depth are rejected.
    """
    retained_groups = {}
    for i, hot, cold in process_rows:
        if i in added:
            continue
        for stream in (hot, cold):
            retained_groups.setdefault(stream, {}).setdefault(source[i], []).append(i)
    base = {stream: {2 * rank + 1: indices for rank, (_, indices) in enumerate(sorted(groups.items()))}
            for stream, groups in retained_groups.items()}
    new_rows = [(i, h, c) for i, h, c in process_rows if i in added]
    choices = [tuple(product(range(2 * len(base.get(h, {})) + 1),
                             range(2 * len(base.get(c, {})) + 1))) for _, h, c in new_rows]
    for assignments in islice(product(*choices), limit):
        groups = {stream: {position: list(indices) for position, indices in positions.items()}
                  for stream, positions in base.items()}
        for (i, hot, cold), (hot_position, cold_position) in zip(new_rows, assignments):
            groups.setdefault(hot, {}).setdefault(hot_position, []).append(i)
            groups.setdefault(cold, {}).setdefault(cold_position, []).append(i)
        candidate = _encode_stream_groups(topology, process_rows, groups, max_stage)
        if candidate is not None:
            yield candidate
        preserved = _encode_stream_groups(topology, process_rows, groups, max_stage,
                                          preferred=source)
        if preserved is not None and preserved != candidate:
            yield preserved


def _stage_options(index, source, process_rows, added, max_stage):
    """One interval representative per possible local added-match order.

    Enumerating every empty numeric stage gives identical physical orders.
    Retain occupied levels and enough interior points to order the new matches
    sharing either stream, distributed across each available interval.
    """
    _, hot, cold = next(row for row in process_rows if row[0] == index)
    neighbors = [(i, h, c) for i, h, c in process_rows if h == hot or c == cold]
    anchors = sorted({source[i] for i, _, _ in neighbors if i not in added})
    count = sum(i in added for i, _, _ in neighbors)
    options = set(anchors)
    boundaries = [0] + anchors + [max_stage + 1]
    for left, right in zip(boundaries, boundaries[1:]):
        width = min(count, right - left - 1)
        for rank in range(1, width + 1):
            options.add(left + max(1, int((right - left) * rank / (width + 1))))
    return sorted(options)


def _build_general_mxn_candidates(case, data, state, match_set, strategy=None,
                                  destroy_context=None, exploration_history=None,
                                  restart_counter=None, limit=900):
    del case  # The construction is instance-independent.
    if limit <= 0:
        return []
    context = destroy_context if isinstance(destroy_context, dict) else {}
    history = exploration_history if isinstance(exploration_history, dict) else {}
    source = list(context.get('source_state', state))
    if len(source) != len(match_set.matches):
        raise ValueError('Source length differs from match set')
    source = [int(v) for v in source]
    active = [i for i, value in enumerate(source) if value > 0]
    inactive = [i for i, value in enumerate(source) if value == 0]
    if not active or not inactive:
        return []
    matches = match_set.matches
    fn = strategy.score_fn if strategy is not None else canonical_hen_score_fn()
    profiles = _thermal_edge_profiles(data, match_set)
    solved = _valid_hen_solve_context(history.get('_solver_context'), source, len(matches))
    width = _integer('LELMIN_HEN_MXN_WIDTH', 10, 4, 16)
    remove_limit = _integer('LELMIN_HEN_MXN_REMOVE_SETS', 2, 1, 8)
    add_limit = _integer('LELMIN_HEN_MXN_ADD_SETS', 2, 1, 8)
    simple_limit = _integer('LELMIN_HEN_MXN_SIMPLE_SETS', 2, 1, 8)
    stage_limit = _integer('LELMIN_HEN_MXN_STAGE_VARIANTS', 128, 1, 4096)
    trial_limit = _integer('LELMIN_HEN_MXN_STAGE_TRIALS', 65536, 1, 262144)
    reencode_trials = _integer('LELMIN_HEN_MXN_REENCODE_TRIALS', 4096, 1, 65536)
    effective_budget = _integer('LELMIN_HEN_MXN_EFFECTIVE_BUDGET', 16, 2, 64)
    max_stage = int(match_set.max_stage)

    def score(local, removed):
        local_context = dict(context, source_state=source, dropped=list(removed))
        features = build_hen_public_edge_features(
            data, local, match_set, destroy_context=local_context, source_state=source,
            physical_profiles=profiles, solver_context=solved)
        hot_counts, cold_counts = coverage_counts(data, local, matches)
        values = fn(data, list(local), matches, base=1.0, qs=match_set.qs, hot_counts=hot_counts, cold_counts=cold_counts, exploration_history=history, restart_counter=restart_counter or {'count': 0}, source_state=source, solver_context=solved, physical_feature=pack_hen_public_physical_feature(features, destroy_context=local_context))
        return finite_scores(values, len(matches), default=0.0)

    removal_scores = score(source, [])
    rows = []
    diagnostics = history.get('_general_mxn_debug')
    stats = {'topologies_considered': 0, 'stage_trials': 0, 'connected_filter_rejected': 0,
             'coverage_rejected': 0, 'stage_budget_exhausted': 0}
    # Shape quotas are represented by rank in the final merge, not by a
    # hard-coded preference for a particular problem's desired action size.
    for m in range(1, min(4, len(active)) + 1):
        removal_width = max(remove_limit, simple_limit) if m <= 2 else remove_limit
        for remove_rank, removed, remove_score in _top_sets(active, removal_scores, m, width, removal_width):
            damaged = source.copy()
            for index in removed:
                damaged[index] = 0
            addition_scores = score(damaged, removed)
            for n in range(1, min(4, len(inactive)) + 1):
                if m + n > effective_budget:
                    continue
                if not ((m, n) in ((1, 1), (1, 2), (2, 1)) or m >= 2 and n >= 2):
                    continue
                simple_shape = (m, n) in ((1, 1), (1, 2), (2, 1))
                if remove_rank > remove_limit and not simple_shape:
                    continue
                addition_width = max(add_limit, simple_limit) if simple_shape else add_limit
                if os.environ.get('LELMIN_HEN_MXN_SEQUENTIAL_ADDITION', '0') == '1':
                    addition_sets = _sequential_add_sets(
                        inactive, damaged, removed, score, n, width, addition_width)
                else:
                    addition_sets = _top_sets(inactive, addition_scores, n, width, addition_width)
                for add_rank, added, add_score in addition_sets:
                    connected = _connected(removed + added, matches)
                    if (m, n) in ((1, 2), (2, 1)) and not connected:
                        stats['connected_filter_rejected'] += 1
                        continue
                    topology = damaged.copy()
                    for index in added:
                        topology[index] = 1
                    hot_counts, cold_counts = coverage_counts(data, topology, matches)
                    if not (all(v > 0 for v in hot_counts.values()) and all(v > 0 for v in cold_counts.values())):
                        stats['coverage_rejected'] += 1
                        continue
                    stats['topologies_considered'] += 1
                    process_rows = [(i, h, c) for i, (h, c) in enumerate(matches)
                                    if topology[i] > 0 and h != 'HU' and c != 'CU']
                    options = []
                    for index in added:
                        hot, cold = matches[index]
                        has_order_neighbor = any(i != index and (h == hot or c == cold)
                                                 for i, h, c in process_rows)
                        # An isolated process match has no stream-order
                        # alternatives. HU/CU stage codes are not process order.
                        options.append(_stage_options(index, source, process_rows, added, max_stage)
                                       if hot != 'HU' and cold != 'CU' and has_order_neighbor
                                       else (max(1, (max_stage + 1) // 2),)
                                       if hot != 'HU' and cold != 'CU' else (1,))
                    unique_orders = {}
                    examined = 0
                    for assignment in islice(product(*options), trial_limit):
                        examined += 1
                        candidate = topology.copy()
                        for index, stage in zip(added, assignment):
                            candidate[index] = stage
                        signature = _order_signature(candidate, process_rows)
                        if signature not in unique_orders and len(unique_orders) >= stage_limit:
                            continue
                        slack = _stage_slack(candidate, process_rows, max_stage)
                        previous = unique_orders.get(signature)
                        if previous is None or slack > previous[2] + 1e-12:
                            unique_orders[signature] = (candidate, assignment, slack)
                    # Also represent insertion before stage 1 or between
                    # adjacent occupied stages. Compress stream orders back
                    # into legal integer stages; log every retained variable
                    # whose encoding changes as part of A_s.
                    retained = [(i, h, c) for i, h, c in process_rows if i not in added]
                    if retained:
                        lifted = topology.copy()
                        for i, _, _ in retained:
                            lifted[i] = 2 * source[i]
                        reencode_options = []
                        for i in added:
                            hot, cold = matches[i]
                            if hot == 'HU' or cold == 'CU':
                                reencode_options.append((1,))
                                continue
                            neighbors = sorted({lifted[j] for j, h, c in retained
                                                if h == hot or c == cold})
                            levels = set(neighbors)
                            for value in neighbors:
                                levels.update((value - 1, value + 1))
                            reencode_options.append(sorted(levels) if levels else (1,))
                        for assignment in islice(product(*reencode_options), reencode_trials):
                            candidate = lifted.copy()
                            for i, value in zip(added, assignment):
                                candidate[i] = value
                            candidate = _compact_stream_stages(candidate, process_rows, max_stage)
                            if candidate is None:
                                continue
                            shifted = [i for i, _, _ in retained if candidate[i] != source[i]]
                            if m + n + len(shifted) > effective_budget:
                                continue
                            signature = _order_signature(candidate, process_rows)
                            if signature in unique_orders:
                                continue
                            if len(unique_orders) >= stage_limit * 2:
                                break
                            unique_orders[signature] = (candidate, tuple(candidate[i] for i in added),
                                _stage_slack(candidate, process_rows, max_stage))
                        for candidate in _stream_insertions(source, topology, process_rows, added,
                                                             max_stage, reencode_trials):
                            shifted = [i for i, _, _ in retained if candidate[i] != source[i]]
                            if m + n + len(shifted) > effective_budget:
                                continue
                            signature = _order_signature(candidate, process_rows)
                            if signature in unique_orders:
                                continue
                            if len(unique_orders) >= stage_limit * 3:
                                break
                            unique_orders[signature] = (candidate, tuple(candidate[i] for i in added),
                                _stage_slack(candidate, process_rows, max_stage))
                    stats['stage_trials'] += examined
                    if examined == trial_limit or len(unique_orders) == stage_limit:
                        stats['stage_budget_exhausted'] += 1
                    for stage_rank, (candidate, assignment, slack) in enumerate(unique_orders.values(), 1):
                        shape = f'{m}x{n}'
                        shifted = [i for i, _, _ in process_rows
                                   if i not in added and candidate[i] != source[i]]
                        rows.append({
                            'state': candidate, 'state_key': list(state_key(candidate)),
                            'family': 'general_mxn',
                            'label': f'general_mxn:{shape}:r{remove_rank}:a{add_rank}:s{stage_rank}',
                            'coverage_ok': True, 'topology_distance': m + n,
                            'transition_score': remove_score + add_score,
                            'score_remove_rank': remove_rank, 'score_add_rank': add_rank,
                            'score_stage_rank': stage_rank,
                            'stage_encoding_slack': slack,
                            'score_rank_product': remove_rank * add_rank * stage_rank,
                            'physical_transition': {'phase': 'general_mxn', 'shape': shape,
                                'removed_edges': list(removed), 'added_edges': list(added),
                                'added_stages': list(assignment), 'stage_changed_edges': shifted,
                                'active_delta': n - m, 'changed_matches_connected': connected},
                            '_general_rank': (remove_rank * add_rank, stage_rank,
                                              -(remove_score + add_score), m + n, m, n, removed, added),
                        })
    rows.sort(key=lambda row: row['_general_rank'])
    output = []
    seen = set()
    for row in rows:
        row.pop('_general_rank')
        key = state_key(row['state'])
        if key in seen:
            continue
        seen.add(key)
        output.append(row)
        if len(output) >= int(limit):
            break
    if isinstance(diagnostics, dict):
        diagnostics.update(stats, candidates_generated=len(rows), candidates_returned=len(output))
    return output


__all__ = ('_build_general_mxn_candidates',)
