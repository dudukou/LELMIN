"""Evolve a scorer from scratch on bundled or user-supplied Pyomo MINLP models."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re

from lelmin.evolution_runner import load_population
from lelmin.llm import OpenAICompatibleClient
from lelmin.lns.minlp import DEFAULT_NLP_TIME_LIMIT_S, MINLPLNSConfig
from lelmin.minlp_evolution import MINLPEvolutionConfig, run_minlp_evolution


def main():
    parser = argparse.ArgumentParser(description="From-scratch Analyzer--Coder evolution for generic MINLP.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--problem", choices=("waterno2", "autocorr_bern"))
    source.add_argument("--models", nargs="+", help="Python files exporting model or build_model()")
    parser.add_argument("--cases", nargs="+", help="bundled training instances only; default: full training split")
    parser.add_argument("--seeds", nargs="+", type=int, help="shared start seeds; default: five runtime-generated seeds")
    parser.add_argument("--iterations", type=int, default=1000)
    parser.add_argument("--pop-size", type=int, default=4)
    parser.add_argument("--generations", type=int, default=5)
    parser.add_argument("--offspring-per-generation", type=int, default=4)
    parser.add_argument("--initial-trials", type=int, default=20)
    parser.add_argument("--state-time-limit-sec", type=float, default=DEFAULT_NLP_TIME_LIMIT_S,
                        help="IPOPT CPU seconds per fixed-discrete subproblem; default180")
    parser.add_argument("--evaluation-time-limit-sec", type=float, default=None,
                        help="optional whole-search wall cap; a truncated run is excluded from fitness")
    parser.add_argument("--random-seed", type=int)
    parser.add_argument("--parallel-evaluations", type=int, default=1)
    parser.add_argument("--llm-retries", type=int, default=2)
    parser.add_argument("--output-dir", default="results/minlp_evolution")
    parser.add_argument("--state-cache-dir", help="shared verified results, keyed by continuous warm start too")
    parser.add_argument("--resume-population", type=Path,
                        help="pops/population_generation_N.json; continues for --generations additional generations")
    parser.add_argument("--paper-budget", action="store_true",
                        help="20 initial/surviving programs,100 generations,1000 iterations,five starts; new results")
    args = parser.parse_args()
    if args.models and args.cases:
        parser.error("--cases selects bundled models; do not combine it with --models")
    if args.paper_budget:
        args.pop_size = args.offspring_per_generation = 20
        args.generations, args.iterations = 100, 1000
        if args.seeds and len(args.seeds) != 5:
            parser.error("--paper-budget requires five start seeds")
    if (not args.resume_population or args.generations > 0) and not (
        os.environ.get("LELMIN_LLM_ENDPOINT") and os.environ.get("LELMIN_LLM_MODEL")
    ):
        parser.error("configure LELMIN_LLM_ENDPOINT and LELMIN_LLM_MODEL before generating programs")
    config = MINLPEvolutionConfig(
        problem=args.problem or "custom", cases=tuple(args.cases or ()),
        model_paths=tuple(args.models or ()), seeds=tuple(args.seeds or ()),
        pop_size=args.pop_size, generations=args.generations,
        offspring_per_generation=args.offspring_per_generation,
        output_dir=args.output_dir, random_seed=args.random_seed,
        shared_cache_dir=args.state_cache_dir,
        parallel_evaluations=args.parallel_evaluations, llm_retries=args.llm_retries,
        search=MINLPLNSConfig(iterations=args.iterations, initial_trials=args.initial_trials,
            state_time_limit_s=args.state_time_limit_sec, time_limit_s=args.evaluation_time_limit_sec))
    population = points = generation = None
    if args.resume_population:
        match = re.fullmatch(r"population_generation_(\d+)", args.resume_population.stem)
        if not match:
            parser.error("resume path must be a population_generation_N.json checkpoint")
        generation = int(match.group(1))
        population = load_population(args.resume_population)
        points = json.loads((args.resume_population.parent.parent / "initial_points.json").read_text())
    client = OpenAICompatibleClient()
    population = run_minlp_evolution(config=config, llm_complete=client.complete,
        resume_population=population, resume_initial_points=points, resume_generation=generation)
    print(json.dumps({"best_id": population[0].id, "fitness": population[0].fitness,
                      "best_code": str(Path(config.output_dir) / "best.py")}, indent=2))


if __name__ == "__main__":
    main()
