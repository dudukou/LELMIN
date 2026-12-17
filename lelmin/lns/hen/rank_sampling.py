"""Sample neighborhoods from score ranks without altering the scorer."""

import math
import random


def sample_ranked_subset(items, scores, count, pressure=3.0):
    """Weighted sampling without replacement; equal scores remain exchangeable."""
    pool=list(items)
    unique=sorted(set(float(scores[i]) for i in pool))
    rank={value:j/max(1,len(unique)-1) for j,value in enumerate(unique)}
    weights=[math.exp(float(pressure)*rank[float(scores[i])]) for i in pool]
    chosen=[]
    while pool and len(chosen)<count:
        position=random.choices(range(len(pool)),weights=weights,k=1)[0]
        chosen.append(pool.pop(position));weights.pop(position)
    return chosen
