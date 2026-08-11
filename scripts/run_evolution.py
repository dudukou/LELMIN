from __future__ import annotations

import argparse
import json
import os
import secrets
from pathlib import Path

from import_guard import ensure_repo_path

ensure_repo_path()

from lelmin.evolution_runner import RunnerConfig, load_population, run_hen_evolution
from lelmin.hen_si_config import DEFAULT_HEN_REPAIRS, hen_si_environment
from lelmin.llm import OpenAICompatibleClient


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
    parser.add_argument("--time-limit-sec", type=float, default=None)
    parser.add_argument("--checkpoint-interval-sec", type=float, default=300.0)
    parser.add_argument("--seed-eval-trials", type=int, default=200)
    parser.add_argument(
        "--state-time-limit-sec",
        type=float,
        default=None,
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
    parser.add_argument(
        "--hen-si-profile",
        action="store_true",
        help="use the same public HEN LNS/AOS/repair configuration as SI reproduction",
    )
    parser.add_argument("--repairs", default=DEFAULT_HEN_REPAIRS)
    args = parser.parse_args()

    runtime_environment: dict[str, str] = {}
    if args.hen_si_profile:
        configured = hen_si_environment(args.repairs)
        runtime_environment = {
            key: value
            for key, value in configured.items()
            if key.startswith("LELMIN_HEN_")
        }
        os.environ.update(configured)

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
        evaluation_parallelism=max(1, int(args.parallel_evaluations)),
        cpu_limit_percent=float(args.cpu_limit_percent),
        cpu_reserve_cores=max(0, int(args.cpu_reserve_cores)),
        cpu_guard_poll_s=max(0.5, float(args.cpu_guard_poll_sec)),
    )
    output = Path(config.output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    metadata = {
        "hen_si_profile": bool(args.hen_si_profile),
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
    llm_complete = None if config.generations <= 0 else OpenAICompatibleClient().complete
    population = run_hen_evolution(
        config=config,
        llm_complete=llm_complete,
        seed_codes=seed_codes,
        resume_population=resume_population,
    )
    if population:
        best = population[0]
        print(f"best_id={best.id} fitness={best.fitness:.6g} output_dir={config.output_dir}")
    else:
        print(f"no valid population output_dir={config.output_dir}")


if __name__ == "__main__":
    main()
