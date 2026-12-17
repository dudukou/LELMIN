"""State-conditioned online AOS; all configured repairs remain selectable."""
from __future__ import annotations

from ..common import OperatorPairAOS


class PhaseOperatorAOS(OperatorPairAOS):
    def __post_init__(self):
        super().__post_init__()
        self.phase = 'uninitialized'
        self.phase_weights = {}

    def set_context(self, context):
        context = context if isinstance(context, dict) else {}
        utility = max(0.0, float(context.get('total_utility_q', 0.0)))
        process = max(0.0, float(context.get('total_process_q', 0.0)))
        fraction = utility / max(1.0, utility + process)
        self.phase = 'utility_heavy' if fraction > 0.7 else 'transition' if fraction > 0.3 else 'recovery_heavy'
        if self.phase not in self.phase_weights:
            self.phase_weights[self.phase] = {p: max(1.0, self.weight_floor) for p in self.pairs}
        self.weights = self.phase_weights[self.phase]
