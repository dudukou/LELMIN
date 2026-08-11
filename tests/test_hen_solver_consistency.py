from __future__ import annotations

import unittest

from lelmin.problems.hen import standalone_solve


class HENSolverConsistencyTests(unittest.TestCase):
    def test_example7_rejects_zero_duty_active_exchanger(self) -> None:
        structure = {("H1", "C1"): 1}
        reason = standalone_solve._active_duty_consistency_reason(
            "example7",
            structure,
            {("H1", "C1"): 0.0},
        )
        self.assertIsNotNone(reason)
        self.assertIn("below the consistency minimum", str(reason))

    def test_example7_accepts_material_active_duty(self) -> None:
        structure = {("H1", "C1"): 1}
        reason = standalone_solve._active_duty_consistency_reason(
            "example7",
            structure,
            {("H1", "C1"): 1000.0},
        )
        self.assertIsNone(reason)

    def test_all_cases_reject_zero_duty_active_exchanger(self) -> None:
        structure = {("H1", "C1"): 1}
        reason = standalone_solve._active_duty_consistency_reason(
            "example6",
            structure,
            {("H1", "C1"): 0.0},
        )
        self.assertIsNotNone(reason)

    def test_fast_serial_is_removed_for_nonserial_topology(self) -> None:
        screen = {"ok": True, "serial_acyclic": False, "split_like": False}
        order = standalone_solve._solver_order(
            "example8",
            solvers=["fast_serial"],
            screen=screen,
        )
        self.assertNotIn("fast_serial", order)
        self.assertIn("iso_ipopt", order)

    def test_fast_serial_is_allowed_for_confirmed_serial_topology(self) -> None:
        screen = {"ok": True, "serial_acyclic": True, "split_like": False}
        order = standalone_solve._solver_order(
            "example10",
            solvers=["fast_serial"],
            screen=screen,
        )
        self.assertEqual(order, ["fast_serial"])

    def test_nonserial_cases_use_one_physical_nlp_model(self) -> None:
        screen = {"ok": True, "serial_acyclic": False, "split_like": True}
        self.assertEqual(
            standalone_solve._solver_order("example7", screen=screen),
            ["niso_guarded"],
        )
        self.assertEqual(
            standalone_solve._solver_order("example8", screen=screen),
            ["iso_ipopt"],
        )

    def test_niso_case_does_not_use_fast_serial(self) -> None:
        screen = {"ok": True, "serial_acyclic": True, "split_like": False}
        self.assertEqual(
            standalone_solve._solver_order("example7", screen=screen),
            ["niso_guarded"],
        )

    def test_noncanonical_state_has_its_own_failure_class(self) -> None:
        self.assertEqual(
            standalone_solve._result_failure_class(
                {
                    "failure_class": "noncanonical_state",
                    "reason": "active exchanger has zero duty",
                }
            ),
            "noncanonical_state",
        )


if __name__ == "__main__":
    unittest.main()
