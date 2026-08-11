from __future__ import annotations

import unittest
from pathlib import Path

from pyomo.environ import Binary, ConcreteModel, Objective, Var

from lelmin.lns.minlp import MINLPLNSConfig, collect_discrete_variables
from lelmin.lns.minlp import run_minlp_lns
from lelmin.benchmarks import (
    load_benchmark_bks,
    load_benchmark_manifest,
    load_pyomo_model,
)
from lelmin.problems.hen.standalone_verify import verify_solution_record


ROOT = Path(__file__).resolve().parents[1]


class BenchmarkTests(unittest.TestCase):
    def test_manifests_define_complete_disjoint_splits(self) -> None:
        expected = {
            "waterno2": {"train": 6, "test": 3, "reference": 2},
            "autocorr_bern": {"train": 33, "test": 11, "reference": 0},
        }
        for problem, counts in expected.items():
            manifest = load_benchmark_manifest(ROOT, problem)
            seen = set()
            for split, count in counts.items():
                names = manifest.instances(split)
                self.assertEqual(len(names), count)
                self.assertTrue(seen.isdisjoint(names))
                seen.update(names)
                for name in names:
                    self.assertTrue(manifest.model_path(name).is_file())

    def test_bundled_models_expose_expected_discrete_variables(self) -> None:
        water = load_benchmark_manifest(ROOT, "waterno2")
        water_model = load_pyomo_model(water.model_path("waterno2_01"))
        self.assertEqual(len(collect_discrete_variables(water_model)), 9)

        autocorr = load_benchmark_manifest(ROOT, "autocorr_bern")
        autocorr_model = load_pyomo_model(
            autocorr.model_path("autocorr_bern20-03")
        )
        self.assertEqual(len(collect_discrete_variables(autocorr_model)), 20)

    def test_generic_lns_changes_a_discrete_state(self) -> None:
        model = ConcreteModel()
        model.select = Var(domain=Binary, initialize=1)
        model.cost = Objective(expr=model.select)
        config = MINLPLNSConfig(
            iterations=1,
            destroy_fractions=(1.0,),
            repair_operators=("greedy",),
            initial_trials=0,
        )

        result = run_minlp_lns(
            model,
            config=config,
            initial_state=(1,),
            evaluator=lambda state: float(state[0]),
        )

        self.assertEqual(result.initial_objective, 1.0)
        self.assertEqual(result.best_objective, 0.0)
        self.assertEqual(result.best_state, (0,))

    def test_si_g_has_one_canonical_source_file(self) -> None:
        self.assertTrue((ROOT / "strategies/hen/si_g.py").is_file())
        self.assertFalse(
            (ROOT / "supplementary/hen/SI_G_compute_neighbor_score.py").exists()
        )

    def test_hen_bks_are_canonical_and_physically_complete(self) -> None:
        data = load_benchmark_bks(ROOT, "hen")
        self.assertEqual(
            {record["instance"] for record in data["records"]},
            {"example7", "example8", "example9", "example10"},
        )
        for record in data["records"]:
            self.assertEqual(
                sum(int(value) > 0 for value in record["state"]),
                len(record["exchangers"]),
            )
            self.assertTrue(
                all(float(edge["q"]) > 1e-7 for edge in record["exchangers"])
            )
            self.assertIn("total_area", record["physical_summary"])
            self.assertIn("hot_utility_duty", record["physical_summary"])
            verified = verify_solution_record(record)
            self.assertTrue(verified["feasible"])
            self.assertTrue(verified["record_consistent"])
            self.assertAlmostEqual(
                float(verified["tac"]),
                float(record["objective"]),
                places=6,
            )


if __name__ == "__main__":
    unittest.main()
