from __future__ import annotations

import argparse
import importlib.metadata
import json
import shutil
import sys
from pathlib import Path

from import_guard import ensure_repo_path

ensure_repo_path()

from lelmin.problems.hen.standalone_solve import evaluate_state  # noqa: E402
from lelmin.problems.hen.standalone_verify import (  # noqa: E402
    verify_solution_record,
)


DEFAULT_RECORDS = [
    "benchmarks/hen/bks/example7.json",
    "benchmarks/hen/bks/example8.json",
    "benchmarks/hen/bks/example9.json",
    "benchmarks/hen/bks/example10.json",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Solve bundled HEN regression states.")
    parser.add_argument("records", nargs="*", default=DEFAULT_RECORDS)
    parser.add_argument("--debug", action="store_true", help="Collect solver exchanger diagnostics")
    parser.add_argument("--tac-tol", type=float, default=1e-2)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--solvers", nargs="+", default=None)
    parser.add_argument("--strict", action="store_true", help="Exit nonzero when any repeat fails")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    packages = {}
    for package in ("numpy", "pyomo"):
        try:
            packages[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            packages[package] = None
    environment = {
        "python": sys.executable,
        "python_version": sys.version.split()[0],
        "packages": packages,
        "ipopt": shutil.which("ipopt"),
    }
    rows = []
    for record_path in args.records:
        path = Path(record_path)
        record = json.loads(path.read_text(encoding="utf-8"))
        expected = float(record["objective"])
        for repeat in range(max(1, args.repeats)):
            if args.solvers is None:
                result = verify_solution_record(record)
                result["solver"] = "recorded_physics"
                result["attempts"] = []
                result["reason"] = None if result.get("feasible") else "recorded physics verification failed"
                verification_kind = "recorded_physics"
            else:
                result = evaluate_state(
                    record["state"],
                    record["instance"],
                    debug=args.debug,
                    solvers=args.solvers or record.get("verification_solvers"),
                )
                verification_kind = "resolve_state"
            tac = result.get("tac")
            tac_error = None if tac is None else float(tac) - expected
            rows.append(
                {
                    "path": str(path),
                    "case_name": record.get("case_name"),
                    "example_id": record.get("instance"),
                    "repeat": repeat,
                    "verification_kind": verification_kind,
                    "requested_solvers": args.solvers or record.get("verification_solvers"),
                    "feasible": bool(result.get("feasible")),
                    "solver": result.get("solver"),
                    "tac": tac,
                    "expected_tac": expected,
                    "tac_error": tac_error,
                    "passed_tac": tac_error is not None and abs(tac_error) <= args.tac_tol,
                    "attempts": result.get("attempts", []),
                    "reason": result.get("reason"),
                }
            )
    payload = {
        "environment": environment,
        "summary": {
            "runs": len(rows),
            "passed": sum(bool(row["passed_tac"]) for row in rows),
            "all_passed": all(bool(row["passed_tac"]) for row in rows),
        },
        "rows": rows,
    }
    output = json.dumps(payload, ensure_ascii=False, indent=2)
    print(output)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output + "\n", encoding="utf-8")
    if args.strict and not payload["summary"]["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
