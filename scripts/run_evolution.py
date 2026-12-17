from __future__ import annotations

import argparse
import json
import os
import re
import secrets
from pathlib import Path

from import_guard import ensure_repo_path

ensure_repo_path()

from lelmin.evolution_runner import RunnerConfig, load_population, run_hen_evolution
from lelmin.tools.paths import profile_path
from lelmin.llm import OpenAICompatibleClient


_DEFAULT_PROFILE = json.loads(profile_path().read_text(encoding="utf-8"))
DEFAULT_HEN_REPAIRS = _DEFAULT_PROFILE["environment"]["LELMIN_HEN_REPAIRS"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the public LELMIN HEN evolution loop.")
    parser.add_argument("--cases", nargs="+", default=["example1"])
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=None,
        help="optional evaluation seeds; omitted values are generated at runtime",
    )
    parser.add_argument(
        "--destroy-sizes",
        nargs="+",
        type=int,
        default=[],
        help="shared destroy neighborhood sizes; omit to use case defaults",
    )
    parser.add_argument("--nt", type=int, default=1000)
    parser.add_argument("--pop-size", type=int, default=4)
    parser.add_argument("--generations", type=int, default=5)
    parser.add_argument("--offspring-per-generation", type=int, default=4)
    parser.add_argument("--seed-code", nargs="*", default=[])
    parser.add_argument("--resume-population", default="")
    parser.add_argument("--output-dir", default="results/evolution")
    parser.add_argument("--state-cache-dir", help="shared verified fixed-state results across evaluations")
    parser.add_argument("--time-limit-sec", type=float, default=None)
    parser.add_argument("--checkpoint-interval-sec", type=float, default=300.0)
    parser.add_argument("--seed-eval-trials", type=int, default=200)
    parser.add_argument(
        "--state-time-limit-sec",
        type=float,
        default=180.0,
        help="wall-clock timeout for one HEN state evaluation; <=0 disables it",
    )
    parser.add_argument(
        "--initial-state-method",
        choices=[
            "constructive",
            "legacy",
            "legacy_repaired",
            "legacy_if_feasible",
            "fixed_feasible",
            "fixed_bad",
            "sparse_bad",
            "utility_only",
            "legacy-eoh",
            "legacy-eoh-repaired",
            "legacy-if-feasible",
            "bad-utility",
            "utility-only",
        ],
        default="constructive",
        help="initial topology constructor before HEN LNS starts",
    )
    parser.add_argument(
        "--random-seed",
        type=int,
        default=None,
        help="optional evolution seed; omitted values are generated at runtime",
    )
    parser.add_argument("--llm-retries", type=int, default=2)
    parser.add_argument("--analyzer-feedback", choices=["rich", "aggregate"], default="rich")
    parser.add_argument(
        "--parallel-evaluations",
        type=int,
        default=1,
        help="maximum parallel candidate/case/seed evaluations",
    )
    parser.add_argument(
        "--cpu-limit-percent",
        type=float,
        default=95.0,
        help="do not launch an evaluation batch above this host CPU threshold",
    )
    parser.add_argument("--cpu-reserve-cores", type=int, default=2)
    parser.add_argument("--cpu-guard-poll-sec", type=float, default=5.0)
    parser.add_argument("--profile", type=Path, default=profile_path())
    parser.add_argument("--paper-budget", action="store_true",
                        help="20 programs, 100 generations, seven training cases and five fixed seeds")
    parser.add_argument("--repairs", default=DEFAULT_HEN_REPAIRS)
    args = parser.parse_args()

    profile = json.loads(args.profile.read_text(encoding="utf-8"))
    profile["environment"]["LELMIN_HEN_REPAIRS"] = args.repairs
    from lelmin.tools.cli import configured_environment
    with configured_environment(profile):
        configured = os.environ.copy()
    runtime_environment = {key: val for key, val in configured.items()
                           if key.startswith("LELMIN_HEN_")}
    # Match configured_environment even when a shell supplied old experiment switches.
    for key in list(os.environ):
        if key.startswith("LELMIN_HEN_"):
            del os.environ[key]
    os.environ.update(configured)
    if args.paper_budget:
        args.cases = [f"example{i}" for i in range(1, 8)]
        args.seeds = list(range(20261125, 20261130))
        args.nt, args.pop_size, args.generations, args.offspring_per_generation = 1000, 20, 100, 20
    if not args.cases or min(args.pop_size, args.offspring_per_generation) < 1 or args.generations < 0:
        parser.error("cases and population sizes must be nonempty; generations must be nonnegative")
    config = RunnerConfig(
        cases=tuple(args.cases),
        seeds=(
            tuple(args.seeds)
            if args.seeds
            else (secrets.randbits(63),)
        ),
        destroy_sizes=tuple(args.destroy_sizes),
        nt=int(args.nt),
        pop_size=int(args.pop_size),
        generations=int(args.generations),
        offspring_per_generation=int(args.offspring_per_generation),
        output_dir=args.output_dir,
        shared_cache_dir=args.state_cache_dir,
        time_limit_s=args.time_limit_sec,
        checkpoint_interval_s=float(args.checkpoint_interval_sec),
        seed_eval_trials=int(args.seed_eval_trials),
        state_time_limit_s=args.state_time_limit_sec,
        initial_state_method=args.initial_state_method,
        random_seed=(
            int(args.random_seed)
            if args.random_seed is not None
            else secrets.randbits(63)
        ),
        llm_retries=int(args.llm_retries),
        analyzer_feedback=args.analyzer_feedback,
        evaluation_parallelism=max(1, int(args.parallel_evaluations)),
        cpu_limit_percent=float(args.cpu_limit_percent),
        cpu_reserve_cores=max(0, int(args.cpu_reserve_cores)),
        cpu_guard_poll_s=max(0.5, float(args.cpu_guard_poll_sec)),
    )
    output = Path(config.output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    metadata = {
        "profile_id": profile["id"],
        "paper_budget": args.paper_budget,
        "environment": runtime_environment,
        "llm": {
            "endpoint": os.environ.get("LELMIN_LLM_ENDPOINT", ""),
            "model": os.environ.get("LELMIN_LLM_MODEL", ""),
            "temperature": os.environ.get("LELMIN_LLM_TEMPERATURE", "0.7"),
            "top_p": os.environ.get("LELMIN_LLM_TOP_P", "0.8"),
            "top_k": os.environ.get("LELMIN_LLM_TOP_K", "20"),
            "repetition_penalty": os.environ.get(
                "LELMIN_LLM_REPETITION_PENALTY", "1.05"
            ),
        },
    }
    (output / "runtime.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    seed_codes = [Path(path).read_text(encoding="utf-8") for path in args.seed_code]
    resume_population = load_population(args.resume_population) if args.resume_population else None
    resume_generation = None
    if args.resume_population:
        match = re.fullmatch(r"population_generation_(\d+)", Path(args.resume_population).stem)
        if not match:
            parser.error("resume path must name a population_generation_N.json checkpoint")
        resume_generation = int(match.group(1))
    needs_model = config.generations > 0 or not (seed_codes or resume_population)
    llm_complete = OpenAICompatibleClient().complete if needs_model else None
    population = run_hen_evolution(
        config=config,
        llm_complete=llm_complete,
        seed_codes=seed_codes,
        resume_population=resume_population,
        resume_generation=resume_generation,
    )
    if population:
        best = population[0]
        print(f"best_id={best.id} fitness={best.fitness:.6g} output_dir={config.output_dir}")
    else:
        print(f"no valid population output_dir={config.output_dir}")


if __name__ == "__main__":
    main()
