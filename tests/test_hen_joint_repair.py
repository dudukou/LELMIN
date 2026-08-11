from __future__ import annotations

import json
import unittest
from pathlib import Path
from unittest.mock import patch

from lelmin.lns import hen
from lelmin.lns.hen import evaluation as hen_evaluation
from lelmin.lns.hen.repairs import portfolio as hen_repair_portfolio
from lelmin.lns.hen.repairs import topology_stage as hen_topology_stage
from lelmin.lns.hen.repairs._topology_stage_polish import (
    physical_stage_signature,
)


ROOT = Path(__file__).resolve().parents[1]


class HENPublicRepairTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.case = "example7"
        cls.data, cls.match_set = hen.get_hen_interface(cls.case)
        record = json.loads(
            (
                ROOT
                / "benchmarks/hen/bks/example7.json"
            ).read_text(encoding="utf-8")
        )
        cls.source = [
            int(record["state"][index])
            for index in cls.match_set.full_indices
        ]
        exchangers = []
        duties = {}
        for index, stage in enumerate(cls.source):
            if int(stage) <= 0:
                continue
            hot, cold = cls.match_set.matches[index]
            duty = 0.3 * float(cls.match_set.qs[index])
            duties[(hot, cold)] = duty
            exchangers.append(
                {
                    "hot": hot,
                    "cold": cold,
                    "stage": int(stage),
                    "q": duty,
                    "area": max(1.0, duty / 20.0),
                    "lmtd": 20.0,
                    "left_delta": 20.0,
                    "right_delta": 20.0,
                }
            )
        cls.solver_context = hen._build_hen_solve_context(
            cls.data,
            cls.source,
            cls.match_set,
            {
                "tac": 1_500_000.0,
                "solver": "test",
                "q": duties,
                "exchangers": exchangers,
            },
        )
        active = [
            index for index, value in enumerate(cls.source) if int(value) > 0
        ]
        cls.destroy_context = {
            "source_state": cls.source,
            "dropped": active[:2],
            "destroy_scores": [1.0] * len(cls.source),
        }
        cls.history = {
            "_solver_context": cls.solver_context,
            "_reference": {"stagnation_steps": 5},
        }

    def test_public_repair_set_is_stable(self) -> None:
        self.assertEqual(
            hen.PUBLIC_HEN_REPAIRS,
            (
                "conditional_reroute",
                "split_merge",
                "coupled_reroute",
                "topology_stage",
            ),
        )
        self.assertEqual(
            hen.HEN_REPAIR_VARIANTS,
            (*hen.PUBLIC_HEN_REPAIRS, "topology_stage_baron"),
        )

    def test_physical_stage_signature_ignores_label_gaps(self) -> None:
        matches = [("H1", "C1"), ("H1", "C2"), ("HU", "C1")]
        self.assertEqual(
            physical_stage_signature([1, 3, 1], matches),
            physical_stage_signature([2, 7, 4], matches),
        )
        self.assertNotEqual(
            physical_stage_signature([1, 3, 1], matches),
            physical_stage_signature([3, 1, 1], matches),
        )

    def test_topology_stage_appends_a_shallow_polish_lane(self) -> None:
        topology_rows = []
        stage_rows = []
        inactive = [
            index for index, value in enumerate(self.source) if int(value) <= 0
        ]
        for position, index in enumerate(inactive[:12]):
            candidate = self.source.copy()
            candidate[index] = 1
            topology_rows.append(
                {
                    "state": candidate,
                    "label": f"topology_{position}",
                    "family": "topology_stage",
                }
            )
        for position, index in enumerate(inactive[12:24]):
            candidate = self.source.copy()
            candidate[index] = 2
            stage_rows.append(
                {
                    "state": candidate,
                    "label": f"stage_{position}",
                    "family": "topology_stage",
                }
            )

        with (
            patch.object(
                hen_topology_stage,
                "_build_topology_stage_topology_candidates",
                return_value=topology_rows,
            ) as topology_builder,
            patch.object(
                hen_topology_stage,
                "build_fixed_q_stage_polish_candidates",
                return_value=stage_rows,
            ) as stage_builder,
        ):
            rows = hen_topology_stage._build_topology_stage_candidates(
                self.case,
                self.data,
                self.source,
                self.match_set,
                limit=24,
            )

        self.assertEqual(
            [row["label"] for row in rows],
            [row["label"] for row in topology_rows + stage_rows],
        )
        self.assertEqual(topology_builder.call_args.kwargs["limit"], 12)
        self.assertEqual(stage_builder.call_args.kwargs["limit"], 12)

    def test_split_initial_module_finds_packaged_state_data(self) -> None:
        record = hen._fixed_feasible_initial_record("example1")
        _, match_set = hen.get_hen_interface("example1")
        self.assertEqual(len(record["state"]), len(match_set.matches))

    def test_numerical_failure_is_not_cached(self) -> None:
        cache = {}
        with patch.object(
            hen_evaluation,
            "_evaluate_full_state",
            return_value={
                "feasible": False,
                "tac": None,
                "failure_class": "numerical_failure",
            },
        ):
            tac, cache_hit, repeated, state = hen.evaluate_filtered_candidate_state(
                self.case,
                self.match_set,
                self.source,
                cache,
            )
        self.assertIsNone(tac)
        self.assertFalse(cache_hit)
        self.assertFalse(repeated)
        self.assertEqual(state, self.source)
        self.assertEqual(cache, {})

    def test_zero_duty_canonical_state_is_re_evaluated(self) -> None:
        active_index = next(
            index for index, value in enumerate(self.source) if int(value) > 0
        )
        canonical_full = self.match_set.expand_state(self.source)
        canonical_full[self.match_set.full_indices[active_index]] = 0
        cache = {}
        with patch.object(
            hen_evaluation,
            "_evaluate_full_state",
            side_effect=[
                {
                    "feasible": False,
                    "tac": None,
                    "failure_class": "noncanonical_state",
                    "canonical_state_vector": canonical_full,
                },
                {
                    "feasible": True,
                    "tac": 123.0,
                    "solver": "test",
                    "q": {},
                    "exchangers": [],
                },
            ],
        ):
            tac, _, _, state = hen.evaluate_filtered_candidate_state(
                self.case,
                self.match_set,
                self.source,
                cache,
            )
        self.assertEqual(tac, 123.0)
        self.assertEqual(state[active_index], 0)
        self.assertNotIn(hen.state_key(self.source), cache)

    def test_aos_scopes_public_repair_sizes(self) -> None:
        with patch.dict(
            "os.environ",
            {
                "LELMIN_HEN_AOS_PAIR_POLICY": "hybrid_polish",
                "LELMIN_HEN_AOS_MU": "0.25",
                "LELMIN_HEN_AOS_EPSILON": "0.08",
            },
        ):
            aos, policy = hen._build_hen_operator_aos(
                (1, 2, 3, 5, 8, 13),
                hen.PUBLIC_HEN_REPAIRS,
            )

        self.assertEqual(policy, "hybrid_polish")
        expected = {
            "conditional_reroute": {1, 2, 3, 5},
            "split_merge": {2, 3, 5, 8, 13},
            "coupled_reroute": {1, 2},
            "topology_stage": {1, 2},
        }
        for name, sizes in expected.items():
            self.assertEqual(
                {size for size, repair in aos.pairs if repair == name},
                sizes,
            )

    def test_aos_warmup_visits_each_public_family(self) -> None:
        names = hen.PUBLIC_HEN_REPAIRS
        with patch.dict(
            "os.environ",
            {
                "LELMIN_HEN_AOS_PAIR_POLICY": "hybrid_polish",
                "LELMIN_HEN_AOS_FAMILY_WARMUP": "1",
            },
        ):
            aos, _ = hen._build_hen_operator_aos(
                (1, 2, 3, 5, 8, 13),
                names,
            )
            selected = []
            for _ in names:
                pair = hen._aos_family_warmup_pair(aos, names)
                self.assertIsNotNone(pair)
                selected.append(pair)
                aos.select([pair])

        self.assertEqual(
            selected,
            [
                (2, "conditional_reroute"),
                (5, "split_merge"),
                (1, "coupled_reroute"),
                (1, "topology_stage"),
            ],
        )

    def test_each_public_repair_generates_novel_candidates(self) -> None:
        expected_family = {
            "conditional_reroute": "sequential_conditioned",
            "split_merge": "reroute_compression",
            "coupled_reroute": "chain_reroute",
            "topology_stage": "topology_stage",
        }
        source_key = hen.state_key(self.source)
        for repair_name, family in expected_family.items():
            with self.subTest(repair=repair_name):
                rows = hen.build_hen_repair_candidates(
                    repair_name,
                    self.case,
                    self.data,
                    self.source,
                    self.match_set,
                    destroy_context=self.destroy_context,
                    exploration_history=self.history,
                    limit=24,
                )
                keys = [hen.state_key(row["state"]) for row in rows]
                self.assertTrue(rows)
                self.assertEqual(len(keys), len(set(keys)))
                self.assertNotIn(source_key, keys)
                self.assertIn(family, {row.get("family") for row in rows})

    def test_unknown_public_repair_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "unknown HEN repair"):
            hen.build_hen_repair_candidates(
                "legacy_repair",
                self.case,
                self.data,
                self.source,
                self.match_set,
            )

    def test_solver_context_rejects_a_stale_state(self) -> None:
        changed = self.source.copy()
        changed[next(index for index, value in enumerate(changed) if value > 0)] = 0
        self.assertIsNone(
            hen._valid_hen_solve_context(
                self.solver_context,
                changed,
                len(changed),
            )
        )

    def test_candidate_evaluator_selects_lowest_tac(self) -> None:
        active = [
            index for index, value in enumerate(self.source) if int(value) > 0
        ]
        first = self.source.copy()
        second = self.source.copy()
        first[active[0]] = 1 + int(first[active[0]] % self.match_set.max_stage)
        second[active[1]] = 1 + int(second[active[1]] % self.match_set.max_stage)
        values = {
            hen.state_key(first): 1_490_000.0,
            hen.state_key(second): 1_480_000.0,
        }

        def fake_evaluate(_case, _match_set, state, *args, **kwargs):
            return values[hen.state_key(state)], False, False, list(state)

        counters = hen._evaluation_counter()
        with patch.object(
            hen_repair_portfolio,
            "evaluate_filtered_candidate_state",
            side_effect=fake_evaluate,
        ):
            candidate, _ = hen._evaluate_joint_candidate_pool(
                self.case,
                self.data,
                self.match_set,
                self.source,
                [
                    {"state": first, "family": "topology_stage", "label": "first"},
                    {"state": second, "family": "topology_stage", "label": "second"},
                ],
                {hen.state_key(self.source): 1_500_000.0},
                counters,
                state_time_limit_s=1.0,
                max_evals=2,
            )

        self.assertEqual(candidate, second)


if __name__ == "__main__":
    unittest.main()
