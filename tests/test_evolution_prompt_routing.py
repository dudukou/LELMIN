from __future__ import annotations

import unittest

from lelmin.evolution import Individual, evolve_individual_two_stage
from lelmin.lns.hen.types import HEN_PUBLIC_EDGE_FEATURE_NAMES
from lelmin.prompts import HEN_INTERFACE_DESCRIPTION


class EvolutionPromptRoutingTests(unittest.TestCase):
    def test_hen_interface_explains_every_public_edge_feature(self) -> None:
        for name in HEN_PUBLIC_EDGE_FEATURE_NAMES:
            self.assertIn(f"- {name} ", HEN_INTERFACE_DESCRIPTION)

        self.assertIn("operational meanings", HEN_INTERFACE_DESCRIPTION)
        self.assertIn("positive is safer", HEN_INTERFACE_DESCRIPTION)
        self.assertIn("topology fraction, not duty", HEN_INTERFACE_DESCRIPTION)

    def test_complete_physical_score_uses_full_function_prompt(self) -> None:
        parent_code = """
def compute_neighbor_score(
    data,
    state,
    matches,
    base=1.0,
    qs=None,
    exploration_history=None,
    restart_counter=None,
    physical_feature=None,
    **kwargs,
):
    return [float(base) for _ in matches]
""".strip()
        responses = iter(
            [
                '{"diagnosis": "keep the physical structure"}',
                parent_code,
            ]
        )

        def complete(_: str) -> str:
            return next(responses)

        parent = Individual(code=parent_code, fitness=1.0)
        _, trace = evolve_individual_two_stage(
            individual=parent,
            population=[parent],
            llm_complete=complete,
        )

        self.assertIn(
            "Evolve the complete HEN scoring function",
            trace.coder_prompt,
        )
        self.assertIn("heat_load_fraction [0,1]", trace.analyzer_prompt)
        self.assertIn("conditional_capacity_fit [0,1]", trace.coder_prompt)
        self.assertIn("separate active/inactive min-max normalization", trace.coder_prompt)


if __name__ == "__main__":
    unittest.main()
