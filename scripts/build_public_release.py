from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


ROOT_FILES = (
    ".gitignore",
    "LICENSE",
    "OPEN_SOURCE.md",
    "README.md",
    "RELEASE_TESTS.md",
    "pyproject.toml",
)

PUBLIC_SCRIPTS = (
    "build_public_release.py",
    "import_guard.py",
    "inspect_bks.py",
    "run_evolution.py",
    "run_hen.py",
    "run_minlp.py",
    "verify_hen_solver.py",
)

PUBLIC_DOCS = (
    "hen_si_score.md",
    "hen_kernel_contract.md",
    "paper_architecture.md",
    "paper_code_map.md",
    "repository_layout.md",
)

PUBLIC_PACKAGE_FILES = (
    "lelmin/__init__.py",
    "lelmin/evolution.py",
    "lelmin/evolution_runner.py",
    "lelmin/fitness.py",
    "lelmin/hen_si_config.py",
    "lelmin/iterative.py",
    "lelmin/llm.py",
    "lelmin/benchmarks.py",
    "lelmin/profiles.py",
    "lelmin/prompts.py",
    "lelmin/strategy.py",
    "lelmin/lns/__init__.py",
    "lelmin/lns/common.py",
    "lelmin/lns/minlp.py",
    "lelmin/lns/hen/__init__.py",
    "lelmin/lns/hen/evaluation.py",
    "lelmin/lns/hen/initial.py",
    "lelmin/lns/hen/physics.py",
    "lelmin/lns/hen/search.py",
    "lelmin/lns/hen/strategy.py",
    "lelmin/lns/hen/types.py",
    "lelmin/lns/hen/repairs/__init__.py",
    "lelmin/lns/hen/repairs/conditional.py",
    "lelmin/lns/hen/repairs/coupled.py",
    "lelmin/lns/hen/repairs/destroy.py",
    "lelmin/lns/hen/repairs/foundation.py",
    "lelmin/lns/hen/repairs/portfolio.py",
    "lelmin/lns/hen/repairs/ranked.py",
    "lelmin/lns/hen/repairs/split_merge.py",
    "lelmin/lns/hen/repairs/support.py",
    "lelmin/lns/hen/repairs/_topology_stage_polish.py",
    "lelmin/lns/hen/repairs/baron.py",
    "lelmin/lns/hen/repairs/topology_stage.py",
    "lelmin/problems/__init__.py",
    "lelmin/problems/hen/__init__.py",
    "lelmin/problems/hen/instances.py",
    "lelmin/problems/hen/standalone_solve.py",
    "lelmin/problems/hen/standalone_verify.py",
    "lelmin/problems/hen/synheat_gams_NISO.py",
    "lelmin/problems/hen/tac_model.py",
    "lelmin/problems/hen/thermodynamics.py",
    "lelmin/problems/hen/kernels/__init__.py",
    "lelmin/problems/hen/kernels/standalone_tac.py",
    "lelmin/problems/hen/kernels/standalone_tac_ISO_ipopt.py",
    "lelmin/problems/hen/kernels/standalone_tac_SCIP_NISO_guarded.py",
)

PUBLIC_TEST_FILES = (
    "tests/fixtures/conditional_reroute_score.py",
    "tests/test_evolution_prompt_routing.py",
    "tests/test_fitness.py",
    "tests/test_hen_joint_repair.py",
    "tests/test_hen_physical_rule_score.py",
    "tests/test_hen_solver_consistency.py",
    "tests/test_hen_thermodynamics.py",
    "tests/test_benchmarks.py",
)

PUBLIC_SUPPLEMENTARY_DOCS = (
    "supplementary/README.md",
    "supplementary/hen/README.md",
)

PUBLIC_BENCHMARK_PROBLEMS = (
    "waterno2",
    "autocorr_bern",
)


def _copy(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)


def _copy_relative_files(
    root: Path,
    output: Path,
    relative_paths: tuple[str, ...],
) -> None:
    for relative in relative_paths:
        _copy(root / relative, output / relative)


def _copy_public_benchmark(root: Path, output: Path, problem: str) -> None:
    relative_root = Path("benchmarks") / "minlp" / problem
    source_root = root / relative_root
    target_root = output / relative_root
    manifest = json.loads(
        (source_root / "manifest.json").read_text(encoding="utf-8")
    )
    _copy(source_root / "manifest.json", target_root / "manifest.json")

    instances = {
        str(instance)
        for split in manifest.get("splits", {}).values()
        for instance in split
    }
    for instance in sorted(instances):
        _copy(
            source_root / "models" / f"{instance}.py",
            target_root / "models" / f"{instance}.py",
        )

    _copy(source_root / "bks.json", target_root / "bks.json")


def _copy_hen_benchmark(root: Path, output: Path) -> None:
    relative_root = Path("benchmarks") / "hen"
    source_root = root / relative_root
    target_root = output / relative_root
    for name in ("README.md", "manifest.json", "initial_states.json"):
        _copy(source_root / name, target_root / name)
    manifest = json.loads(
        (source_root / "manifest.json").read_text(encoding="utf-8")
    )
    for relative in manifest.get("bks", {}).values():
        _copy(source_root / relative, target_root / relative)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build the allowlisted, paper-facing LELMIN source release."
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    output = args.output.expanduser().resolve()
    if root == output or root in output.parents:
        raise SystemExit("output must be outside the LELMIN source directory")
    if output.exists():
        shutil.rmtree(output)
    output.mkdir(parents=True)

    for relative in ROOT_FILES:
        _copy(root / relative, output / relative)

    for name in PUBLIC_DOCS:
        _copy(root / "docs" / name, output / "docs" / name)
    _copy_relative_files(root, output, PUBLIC_PACKAGE_FILES)
    _copy_relative_files(root, output, PUBLIC_TEST_FILES)
    _copy_relative_files(root, output, PUBLIC_SUPPLEMENTARY_DOCS)

    _copy(root / "benchmarks" / "README.md", output / "benchmarks" / "README.md")
    _copy_hen_benchmark(root, output)
    _copy(
        root / "benchmarks" / "minlp" / "README.md",
        output / "benchmarks" / "minlp" / "README.md",
    )
    for problem in PUBLIC_BENCHMARK_PROBLEMS:
        _copy_public_benchmark(root, output, problem)

    canonical_score = root / "strategies" / "hen" / "si_g.py"
    _copy(canonical_score, output / "strategies" / "hen" / "si_g.py")
    for name in PUBLIC_SCRIPTS:
        _copy(root / "scripts" / name, output / "scripts" / name)

    print(output)


if __name__ == "__main__":
    main()
