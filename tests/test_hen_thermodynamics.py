from __future__ import annotations

import json
import math
from pathlib import Path
import unittest

from lelmin.problems.hen.standalone_verify import verify_solution_record
from lelmin.problems.hen.thermodynamics import ThermodynamicDomainError, lmtd


class HENThermodynamicsTests(unittest.TestCase):
    def test_lmtd_equal_terminal_differences(self) -> None:
        self.assertEqual(lmtd(20.0, 20.0), 20.0)

    def test_lmtd_matches_strict_formula(self) -> None:
        expected = (30.0 - 10.0) / math.log(30.0 / 10.0)
        self.assertAlmostEqual(lmtd(30.0, 10.0), expected, places=12)
        self.assertAlmostEqual(lmtd(10.0, 30.0), expected, places=12)

    def test_lmtd_near_equal_limit_is_stable(self) -> None:
        self.assertAlmostEqual(lmtd(20.0000001, 20.0), 20.00000005, places=12)

    def test_lmtd_rejects_nonphysical_terminal_difference(self) -> None:
        with self.assertRaises(ThermodynamicDomainError):
            lmtd(10.0, 0.0)

    def test_verifier_recomputes_recorded_area(self) -> None:
        record_path = (
            Path(__file__).parents[1]
            / "benchmarks"
            / "hen"
            / "bks"
            / "example8.json"
        )
        record = json.loads(record_path.read_text(encoding="utf-8"))
        baseline = verify_solution_record(record)
        record["exchangers"][0]["area"] *= 0.1
        tampered = verify_solution_record(record)
        self.assertAlmostEqual(tampered["tac"], baseline["tac"], places=8)
        self.assertFalse(tampered["record_consistent"])


if __name__ == "__main__":
    unittest.main()
