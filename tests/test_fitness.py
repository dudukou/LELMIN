from __future__ import annotations

import unittest

from lelmin.evolution_runner import summarize_hen_evaluation
from lelmin.fitness import relative_improvement


class FitnessTests(unittest.TestCase):
    def test_relative_improvement_matches_manuscript_equation_11(self) -> None:
        self.assertAlmostEqual(relative_improvement(100.0, 80.0), 0.2)
        self.assertAlmostEqual(relative_improvement(-100.0, -80.0), 0.2)

    def test_fitness_averages_runs_within_each_instance(self) -> None:
        result = {
            "fitness": 999.0,
            "cases": [
                {"case": "example1", "init_tac": 100.0, "best_tac": 80.0},
                {"case": "example1", "init_tac": 200.0, "best_tac": 180.0},
                {"case": "example2", "init_tac": 50.0, "best_tac": 25.0},
                {"case": "example2", "init_tac": 80.0, "best_tac": 60.0},
            ],
        }

        fitness, _, iterative_information = summarize_hen_evaluation(result)

        expected = ((0.2 + 0.1) / 2.0 + (0.5 + 0.25) / 2.0) / 2.0
        self.assertAlmostEqual(fitness, expected)
        self.assertAlmostEqual(
            iterative_information["mean_relative_improvement"],
            expected,
        )


if __name__ == "__main__":
    unittest.main()
