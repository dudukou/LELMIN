from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Callable

from import_guard import ensure_repo_path

ensure_repo_path()

from lelmin.lns.common import compile_scoring_namespace  # noqa: E402
from lelmin.lns.minlp import (  # noqa: E402
    MINLPLNSConfig,
    default_compute_neighbor_score,
    run_minlp_lns,
)
from lelmin.benchmarks import (  # noqa: E402
    load_benchmark_manifest,
    load_pyomo_model,
)


PROBLEMS = ("waterno2", "autocorr_bern")


def _load_score(path: str) -> Callable:
    if not path:
        return default_compute_neighbor_score
    code = Path(path).read_text(encoding="utf-8")
    namespace = compile_scoring_namespace(code, strict=True)
    score = namespace.get("compute_neighbor_score")
    if not callable(score):
        raise ValueError(
            f"{path} must define callable compute_neighbor_score"
        )
    return score


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run generic fixed-discrete-variable LNS on a bundled MINLP."
    )
    parser.add_argument("--problem", choices=PROBLEMS, required=True)
    parser.add_argument(
        "--split",
        choices=("train", "test", "reference"),
        default="test",
    )
    parser.add_argument(
        "--cases",
        nargs="*",
        default=None,
        help="manifest instance names; omitted values select the full split",
    )
    parser.add_argument("--iterations", type=int, default=1000)
    parser.add_argument(
        "--destroy-fractions",
        nargs="+",
        type=float,
        default=[0.05, 0.10, 0.20],
    )
    parser.add_argument(
        "--repair-operators",
        nargs="+",
        choices=("random", "greedy"),
        default=["random", "greedy"],
    )
    parser.add_argument("--initial-trials", type=int, default=20)
    parser.add_argument("--solver", default="ipopt")
    parser.add_argument("--state-time-limit-sec", type=float, default=300.0)
    parser.add_argument(
        "--score-code",
        default="",
        help="optional generic compute_neighbor_score Python file",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="optional user seed; omitted values are generated at runtime",
    )
    parser.add_argument("--output", default="")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    manifest = load_benchmark_manifest(root, args.problem)
    declared = manifest.instances(args.split)
    selected = tuple(args.cases) if args.cases else declared
    unknown = sorted(set(selected) - set(declared))
    if unknown:
        raise ValueError(
            f"instances are not in {args.problem}/{args.split}: {unknown}"
        )
    if not selected:
        raise ValueError(f"{args.problem}/{args.split} has no instances")

    score = _load_score(args.score_code)
    config = MINLPLNSConfig(
        iterations=max(0, int(args.iterations)),
        destroy_fractions=tuple(args.destroy_fractions),
        repair_operators=tuple(args.repair_operators),
        initial_trials=max(0, int(args.initial_trials)),
        solver=str(args.solver),
        state_time_limit_s=max(1.0, float(args.state_time_limit_sec)),
    )

    records = []
    for instance in selected:
        model = load_pyomo_model(manifest.model_path(instance))
        result = run_minlp_lns(
            model,
            score_fn=score,
            config=config,
            seed=args.seed,
        )
        records.append(
            {
                "problem": args.problem,
                "split": args.split,
                "instance": instance,
                **result.as_dict(),
            }
        )

    text = json.dumps({"records": records}, indent=2, ensure_ascii=True)
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
