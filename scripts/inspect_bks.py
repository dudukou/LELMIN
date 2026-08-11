from __future__ import annotations

import argparse
from pathlib import Path

from import_guard import ensure_repo_path

ensure_repo_path()

from lelmin.benchmarks import load_benchmark_bks  # noqa: E402


PROBLEMS = ("hen", "waterno2", "autocorr_bern")


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect bundled BKS records.")
    parser.add_argument("--problem", choices=PROBLEMS, default="waterno2")
    parser.add_argument(
        "--show-state",
        action="store_true",
        help="include the best-known discrete state",
    )
    parser.add_argument("--instance", default="")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    data = load_benchmark_bks(root, args.problem)
    for row in data["records"]:
        if args.instance and row["instance"] != args.instance:
            continue
        fields = [
            row["instance"],
            f"OBJ={row['objective']}",
            f"n={row['state_length']}",
        ]
        if args.show_state:
            fields.append(f"state={row['state']}")
        print("\t".join(fields))


if __name__ == "__main__":
    main()
