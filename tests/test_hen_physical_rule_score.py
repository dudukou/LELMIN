from __future__ import annotations

import importlib.util
import math
import random
import unittest
from pathlib import Path

from lelmin.evolution_runner import normalize_code, validate_scoring_code
from lelmin.lns import hen


ROOT = Path(__file__).resolve().parents[1]
SCORE_PATH = ROOT / "strategies/hen/si_g.py"


def _load_score():
    spec = importlib.util.spec_from_file_location("si_g", SCORE_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load score: {SCORE_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.compute_neighbor_score


class HENPhysicalScoreTests(unittest.TestCase):
    def test_canonical_score_loads_as_complete_edge_score(self) -> None:
        score = _load_score()
        source = SCORE_PATH.read_text(encoding="utf-8")
        self.assertEqual(validate_scoring_code(source), normalize_code(source))

        program = hen.compile_hen_strategy(source)
        self.assertEqual(program.score_fn.__name__, "compute_neighbor_score")
        self.assertIsNot(program.score_fn, hen.default_compute_neighbor_score)

    def test_invalid_score_fails_instead_of_using_default(self) -> None:
        with self.assertRaisesRegex(ValueError, "failed to load"):
            hen.compile_hen_strategy("raise RuntimeError('broken score')")

    def test_named_quantities_match_compiled_strategy(self) -> None:
        score = _load_score()
        rows = [
            [0.0] * len(hen.HEN_PUBLIC_EDGE_FEATURE_NAMES),
            [0.0] * len(hen.HEN_PUBLIC_EDGE_FEATURE_NAMES),
        ]
        rows[0][0] = 0.15
        rows[0][12] = 0.05
        rows[1][2] = 0.9
        rows[1][9] = 1.0
        quantities = hen.unpack_hen_public_edge_quantities(rows)
        common = (None, [1, 0], [("H1", "C1"), ("H1", "C2")])
        feature = {"edge_quantities": quantities, "destroy_context": {}}
        random.seed(17)
        direct_scores = score(
            *common,
            physical_feature=feature,
        )
        program = hen.compile_hen_strategy(SCORE_PATH.read_text(encoding="utf-8"))
        random.seed(17)
        compiled_scores = program.score_fn(*common, physical_feature=feature)

        self.assertEqual(direct_scores, compiled_scores)

    def test_score_returns_one_finite_value_per_match(self) -> None:
        score = _load_score()
        quantities = [
            {"heat_load_fraction": 0.1, "actual_q_fraction": 0.05},
            {"residual_heat_fit": 1.0, "destroy_affinity": 1.0},
            {"temperature_margin": 0.8, "conditional_capacity_fit": 0.9},
        ]
        scores = score(
            None,
            [1, 0, 0],
            [("H1", "C1"), ("H1", "C2"), ("HU", "C1")],
            physical_feature={
                "edge_quantities": quantities,
                "destroy_context": {},
            },
        )

        self.assertEqual(len(scores), 3)
        self.assertTrue(all(math.isfinite(value) for value in scores))

    def test_destroy_score_call_exposes_named_physical_quantities(self) -> None:
        data, match_set = hen.get_hen_interface("example1")
        state = [0] * len(match_set.matches)
        state[0] = 1
        captured = {}

        def score_fn(_data, _state, _matches, **kwargs):
            captured.update(kwargs)
            return [1.0] * len(_matches)

        hen._compute_destroy_scores(
            score_fn,
            data,
            state,
            match_set,
            exploration_history={},
            restart_counter={"count": 0},
        )

        quantities = captured["physical_quantities"]
        self.assertEqual(len(quantities), len(match_set.matches))
        self.assertIn("temperature_margin", quantities[0])
        self.assertIn("actual_area_per_heat", quantities[0])


if __name__ == "__main__":
    unittest.main()
