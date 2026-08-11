from __future__ import annotations

import argparse
import json
from pathlib import Path

from import_guard import ensure_repo_path

ensure_repo_path()

from lelmin.lns.hen import evaluate_hen


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", nargs="+", default=["example1"])
    parser.add_argument("--nt", type=int, default=1000)
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=None,
        help="optional user-supplied seeds; omitted values are generated at runtime",
    )
    parser.add_argument("--destroy-sizes", nargs="*", type=int, default=None)
    parser.add_argument("--code", type=str, default="")
    parser.add_argument("--time-limit-sec", type=float, default=None)
    parser.add_argument("--checkpoint-path", type=str, default="")
    parser.add_argument("--checkpoint-interval-sec", type=float, default=300.0)
    parser.add_argument(
        "--move-trace-path",
        type=str,
        default="",
        help="optional JSONL path for per-iteration destroy/repair move records",
    )
    parser.add_argument(
        "--move-trace-every",
        type=int,
        default=1,
        help="write every Nth move; improvements and infeasible candidates are always written",
    )
    parser.add_argument("--output", type=str, default="")
    parser.add_argument(
        "--state-time-limit-sec",
        type=float,
        default=None,
        help="wall-clock timeout for one HEN state evaluation; <=0 disables it",
    )
    parser.add_argument(
        "--seed-eval-trials",
        type=int,
        default=200,
        help="number of solver-backed initial-state samples before LNS starts",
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
        "--initial-state-path",
        type=str,
        default="",
        help="checkpoint/result JSON whose state overrides --initial-state-method",
    )
    args = parser.parse_args()
    code = Path(args.code).read_text(encoding="utf-8") if args.code else None
    result = evaluate_hen(
        args.cases,
        code_str=code,
        nt=args.nt,
        seeds=args.seeds,
        destroy_sizes=args.destroy_sizes,
        time_limit_s=args.time_limit_sec,
        checkpoint_path=args.checkpoint_path or None,
        checkpoint_interval_s=args.checkpoint_interval_sec,
        seed_eval_trials=args.seed_eval_trials,
        state_time_limit_s=args.state_time_limit_sec,
        initial_state_method=args.initial_state_method,
        initial_state_path=args.initial_state_path or None,
        move_trace_path=args.move_trace_path or None,
        move_trace_every=args.move_trace_every,
    )
    text = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
