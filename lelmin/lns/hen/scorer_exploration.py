"""Iteration-level exploration alongside an unchanged supplied scorer."""

import random
from dataclasses import replace


def uniform_edge_scores(data, state, matches, base=1.0, hot_counts=None, cold_counts=None, qs=None, exploration_history=None, restart_counter=None, physical_feature=None, solver_context=None, source_state=None):
    return [float(base)+random.random() for _ in matches]


def exploration_program(program):
    return replace(program, score_fn=uniform_edge_scores)


def choose_program(program, uniform_program, probability):
    if probability <= 0:
        return program, 'supplied'
    if probability >= 1 or random.random() < probability:
        return uniform_program, 'uniform_exploration'
    return program, 'supplied'
