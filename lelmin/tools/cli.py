"""Run HEN search and check saved solutions."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import secrets
import time

from .paths import asset_root, initial_states_path, si_g_path, profile_path


def _read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


@contextmanager
def configured_environment(profile: dict):
    """Prevent inherited HEN experiment switches from changing the chosen profile."""
    from ..lns.hen.types import configured_repairs

    configured_repairs(profile["environment"])
    threads = (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "BLIS_NUM_THREADS",
    )
    previous = {
        key: value
        for key, value in os.environ.items()
        if key.startswith("LELMIN_HEN_") or key in threads
    }
    try:
        for key in list(os.environ):
            if key.startswith("LELMIN_HEN_"):
                del os.environ[key]
        os.environ.update({key: "1" for key in threads})
        os.environ.update({key: str(value) for key, value in profile["environment"].items()})
        yield
    finally:
        for key in list(os.environ):
            if key.startswith("LELMIN_HEN_") or key in threads:
                del os.environ[key]
        os.environ.update(previous)


def run_jobs(args) -> dict:
    from ..lns.hen.types import configured_repairs, get_hen_interface

    profile = _read(args.profile or profile_path(args.solver))
    configured_repairs(profile["environment"])
    code_path = (
        si_g_path()
        if args.policy != "random"
        else asset_root() / "strategies/controls/random_bundle.py"
    )
    code = code_path.read_text(encoding="utf-8")
    unknown = set(args.cases) - set(_read(asset_root() / "benchmarks/hen/manifest.json")["instances"])
    if unknown:
        raise ValueError(f"unknown HEN cases: {sorted(unknown)}")
    from ..problems.hen.instances import case_dataset, case_id, example

    jobs = []
    sources = {}
    for name in args.cases:
        instance = case_id(name, args.dataset)
        start_path = args.initial_states or initial_states_path(instance)
        sources[instance] = start_path
        data = example().data(instance)
        stamp = hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()
        for seed in args.seeds or [secrets.randbits(32)]:
            jobs.append(
                dict(
                    case=name,
                    instance_id=instance,
                    dataset=case_dataset(instance),
                    seed=seed,
                    input_sha256=stamp,
                    emat_K=data[21],
                    stage_slots=data[24],
                    initial_states_sha256=hashlib.sha256(start_path.read_bytes()).hexdigest(),
                )
            )
    payload = {
        "dataset": args.dataset,
        "profile_id": profile["id"],
        "profile": profile,
        "policy": args.policy,
        "policy_sha256": hashlib.sha256(code.encode()).hexdigest(),
        "initial_states_sha256": (
            jobs[0]["initial_states_sha256"] if len(set(sources.values())) == 1 else None
        ),
        "seconds_per_job": args.seconds,
        "state_seconds": args.state_seconds,
        "iterations": args.iterations,
        "jobs": jobs,
        "results": [],
    }
    if args.dry_run:
        payload["status"] = "dry_run"
        return payload
    with configured_environment(profile):
        from ..lns.hen.search import run_hen_case
        from ..problems.hen.standalone_verify import verify_fixed_solution

        for job in jobs:
            started = time.monotonic()
            record = {**job, "status": "error"}
            try:
                result = asdict(
                    run_hen_case(
                        job["instance_id"],
                        code_str=code,
                        seed=job["seed"],
                        nt=args.iterations,
                        time_limit_s=args.seconds,
                        state_time_limit_s=args.state_seconds,
                        initial_state_path=sources[job["instance_id"]],
                        seed_eval_trials=0,
                    )
                )
                witness = result.get("best_strict_verification")
                if not witness or not witness.get("feasible"):
                    raise RuntimeError("run returned no strict feasible witness")
                _, matches = get_hen_interface(job["instance_id"])
                checked = verify_fixed_solution(
                    job["instance_id"],
                    state=matches.expand_state(result["best_state"]),
                    q=witness["q"], exchangers=witness["exchangers"], emat_tol=1e-7,
                )
                if not checked.get("feasible"):
                    raise RuntimeError("independent final verification failed")
                if abs(float(checked["tac"]) - float(result["best_tac"])) > 1e-4:
                    raise RuntimeError("independently recomputed TAC disagrees")
                record.update(status="verified", result=result, independent_verification=checked)
            except Exception as exc:
                record["error"] = f"{type(exc).__name__}: {exc}"
            record["elapsed_seconds"] = time.monotonic() - started
            payload["results"].append(record)
            _write(args.output, payload)
    payload["status"] = (
        "verified" if all(r["status"] == "verified" for r in payload["results"]) else "failed"
    )
    return payload


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="lelmin", description="LELMIN search and solution checks."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="Optimize a heat exchanger network.")
    run.add_argument("--cases", nargs="+", default=["example1"])
    run.add_argument("--seeds", nargs="+", type=int)
    run.add_argument(
        "--policy", choices=("si-g", "paper", "random"), default="si-g",
        help="scoring policy (paper is an alias for si-g)",
    )
    run.add_argument("--seconds", type=float, default=300)
    run.add_argument("--state-seconds", type=float, default=180)
    run.add_argument("--iterations", type=int, default=1000000)
    source = run.add_mutually_exclusive_group()
    source.add_argument(
        "--solver", choices=("ipopt", "fast_qopt"), default="ipopt",
        help="NISO optimizer (default: ipopt, fast_qopt for unsplit networks)",
    )
    source.add_argument("--profile", type=Path, help="custom HEN configuration file")
    run.add_argument(
        "--dataset",
        choices=("corrected", "historical"),
        default="corrected",
        help="Examples 8-10 use corrected stream data by default. 1-7 are shared.",
    )
    run.add_argument("--initial-states", type=Path, help="Optional starts for the selected dataset")
    run.add_argument("--output", type=Path)
    run.add_argument("--dry-run", action="store_true")
    verify = commands.add_parser(
        "verify", help="Recompute saved solutions without solvers or LLM calls."
    )
    verify.add_argument("--output", type=Path)
    figures = commands.add_parser(
        "verify-figures", help="Recalculate corrected S3-S5 from CSV and check the solver inputs."
    )
    figures.add_argument("--output", type=Path)
    figures.add_argument(
        "--native",
        action="store_true",
        help="Also substitute the saved networks into the nonlinear SWS model.",
    )
    water = commands.add_parser(
        "resolve-waterno2", help="Solve Waterno2 with fixed binary decisions using IPOPT."
    )
    water.add_argument("--source", choices=("saved", "si"), default="saved")
    water.add_argument(
        "--start",
        choices=("discrete", "full", "both"),
        default="both",
        help="Fixed binaries with default continuous initial values, saved values or both.",
    )
    water.add_argument("--cases", nargs="+")
    water.add_argument("--cpu-seconds", type=float, default=180.0)
    water.add_argument(
        "--solutions-dir", type=Path, help="Save freshly verified primal points by source and start."
    )
    water.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.command == "run":
        if args.seconds <= 0 or args.state_seconds <= 0 or args.iterations < 1:
            parser.error("seconds and state-seconds must be positive; iterations must be at least 1")
        if not args.dry_run:
            import shutil
            if not shutil.which("ipopt"):
                parser.error("Install IPOPT and put ipopt on PATH to optimize heat exchanger networks.")
        if args.output is None:
            args.output = Path("results") / f"hen_{args.dataset}.json"
        payload = run_jobs(args)
    elif args.command == "verify":
        from .verification import verify_bundled_solutions

        payload = verify_bundled_solutions()
    elif args.command == "verify-figures":
        from .hen_records import check_figure_records

        payload = {
            "dataset": "corrected",
            "figures": check_figure_records(native=args.native),
            "status": "verified",
        }
    elif args.command == "resolve-waterno2":
        from .water_replay import resolve_waterno2

        try:
            payload = resolve_waterno2(
                source=args.source,
                start=args.start,
                cases=args.cases,
                cpu_seconds=args.cpu_seconds,
                solutions_dir=args.solutions_dir,
            )
        except (ValueError, RuntimeError) as exc:
            parser.error(str(exc))
    if getattr(args, "output", None):
        _write(args.output, payload)
    print(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False))
    if payload.get("status") == "failed" or payload.get("all_bundled_checks_passed") is False:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
