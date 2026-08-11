from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

from .prompts import (
    HEN_SIGNATURE,
    build_analyzer_prompt,
    build_coder_prompt,
    build_full_function_coder_prompt,
)
from .strategy import choose_reflection_mode


@dataclass
class Individual:
    code: str
    fitness: float = 0.0
    profile: Mapping[str, Any] | None = None
    iterative_information: Mapping[str, Any] | None = None


@dataclass
class EvolutionTrace:
    mode: str
    analyzer_prompt: str
    analyzer_response: str
    coder_prompt: str
    coder_response: str


def parse_eta(text: str) -> Mapping[str, Any] | str:
    try:
        return json.loads(text)
    except Exception:
        return text.strip()


def evolve_individual_two_stage(
    *,
    individual: Individual,
    population: Sequence[Individual],
    llm_complete: Callable[[str], str],
    reference_code: str | None = None,
    signature: str = HEN_SIGNATURE,
) -> tuple[Individual, EvolutionTrace]:
    """Run the paper's Analyzer(c,f,p,pi) -> Coder(c,p,pi,eta) protocol."""
    mode = choose_reflection_mode(
        {"fitness": individual.fitness},
        [{"fitness": ind.fitness} for ind in population],
    )
    if reference_code is None and population:
        ranked = sorted(population, key=lambda ind: float(ind.fitness))
        if mode == "BestCmp":
            reference_code = ranked[-1].code
        elif mode == "WorstCmp":
            reference_code = ranked[0].code
    p = individual.profile or {}
    pi = individual.iterative_information or {}
    analyzer_prompt = build_analyzer_prompt(
        mode=mode,
        c=individual.code,
        f=individual.fitness,
        p=p,
        pi=pi,
        reference_code=reference_code,
    )
    analyzer_response = llm_complete(analyzer_prompt)
    eta = parse_eta(analyzer_response)
    complete_physical_score = "physical_feature" in individual.code
    coder_builder = (
        build_full_function_coder_prompt
        if complete_physical_score
        else build_coder_prompt
    )
    coder_prompt = coder_builder(
        c=individual.code,
        p=p,
        pi=pi,
        eta=eta,
        signature=signature,
    )
    coder_response = llm_complete(coder_prompt)
    child = Individual(code=coder_response, fitness=0.0, profile=p, iterative_information=pi)
    trace = EvolutionTrace(
        mode=mode,
        analyzer_prompt=analyzer_prompt,
        analyzer_response=analyzer_response,
        coder_prompt=coder_prompt,
        coder_response=coder_response,
    )
    return child, trace
