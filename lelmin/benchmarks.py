"""Load benchmark manifests, BKS records, and Pyomo model modules."""

from __future__ import annotations

import importlib.util
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping


@dataclass(frozen=True)
class BenchmarkManifest:
    problem: str
    root: Path
    objective_sense: str
    splits: Mapping[str, tuple[str, ...]]

    def instances(self, split: str) -> tuple[str, ...]:
        try:
            return self.splits[split]
        except KeyError as exc:
            choices = ", ".join(sorted(self.splits))
            raise ValueError(
                f"unknown split {split!r}; choose one of: {choices}"
            ) from exc

    def model_path(self, instance: str) -> Path:
        allowed = {name for names in self.splits.values() for name in names}
        if instance not in allowed:
            raise ValueError(
                f"instance {instance!r} is not declared in {self.problem}"
            )
        return self.root / "models" / f"{instance}.py"


def load_benchmark_manifest(
    repository_root: str | Path,
    problem: str,
) -> BenchmarkManifest:
    root = Path(repository_root).resolve() / "benchmarks" / "minlp" / problem
    path = root / "manifest.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("problem") != problem:
        raise ValueError(f"manifest problem mismatch in {path}")
    splits = {
        str(name): tuple(str(instance) for instance in instances)
        for name, instances in payload.get("splits", {}).items()
    }
    manifest = BenchmarkManifest(
        problem=problem,
        root=root,
        objective_sense=str(payload.get("objective_sense", "minimize")),
        splits=splits,
    )
    for names in splits.values():
        for instance in names:
            if not manifest.model_path(instance).is_file():
                raise FileNotFoundError(manifest.model_path(instance))
    return manifest


def load_pyomo_model(path: str | Path) -> Any:
    model_path = Path(path).resolve()
    spec = importlib.util.spec_from_file_location(
        f"_lelmin_benchmark_{model_path.stem}",
        model_path,
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load Pyomo model from {model_path}")
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except RecursionError:
        # Generated autocorr files contain exceptionally long additions. Keep
        # their bytes intact and regroup the same monomials for the compiler.
        if not model_path.name.startswith("autocorr_bern"):
            raise
        from .tools.models import execute_generated_autocorr

        execute_generated_autocorr(module, model_path)
    if hasattr(module, "build_model") and callable(module.build_model):
        return module.build_model()
    if hasattr(module, "model"):
        return module.model
    raise AttributeError(f"{model_path} defines neither model nor build_model()")


def load_benchmark_bks(
    repository_root: str | Path,
    problem: str,
    *,
    dataset: str = "corrected",
) -> dict[str, Any]:
    if dataset not in ("corrected", "historical") or (problem != "hen" and dataset != "corrected"):
        raise ValueError("Dataset selection is specific to the HEN benchmark")
    repository = Path(repository_root).resolve()
    if problem == "hen":
        root = repository / "benchmarks" / "hen"
        manifest = json.loads(
            (root / "manifest.json").read_text(encoding="utf-8")
        )
        records = [
            json.loads((root / relative).read_text(encoding="utf-8"))
            for relative in manifest["historical_bks" if dataset == "historical" else "bks"].values()
        ]
        return {
            "schema_version": 1,
            "problem": "hen",
            "dataset": dataset,
            "objective_sense": manifest.get("objective_sense", "minimize"),
            "objective_name": manifest.get("objective_name"),
            "records": records,
        }

    path = repository / "benchmarks" / "minlp" / problem / "bks.json"
    return json.loads(path.read_text(encoding="utf-8"))


__all__ = (
    "BenchmarkManifest",
    "load_benchmark_bks",
    "load_benchmark_manifest",
    "load_pyomo_model",
)
