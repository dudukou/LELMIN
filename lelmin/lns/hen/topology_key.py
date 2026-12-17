"""Physical-order keys for a stage-wise HEN elite archive."""

from collections import defaultdict


def physical_order_key(state, matches):
    """Ignore utility stage labels and empty/interleaved global stages.

    Each process exchanger retains its rank on both incident streams, including
    shared-stage ties. These ranks determine the fixed-duty cascade temperatures.
    State vectors and SI-G inputs remain unchanged.
    """
    stages = defaultdict(set)
    for stage, (hot, cold) in zip(state, matches):
        if stage > 0 and hot != 'HU' and cold != 'CU':
            stages[('hot', hot)].add(stage)
            stages[('cold', cold)].add(stage)
    ranks = {stream: {stage: rank for rank, stage in enumerate(sorted(values), 1)}
             for stream, values in stages.items()}
    key = []
    for stage, (hot, cold) in zip(state, matches):
        if stage <= 0:
            key.extend((0, 0))
        elif hot == 'HU' or cold == 'CU':
            key.extend((1, 1))
        else:
            key.extend((ranks[('hot', hot)][stage], ranks[('cold', cold)][stage]))
    return tuple(key)
