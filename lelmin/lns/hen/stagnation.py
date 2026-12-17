"""Track cumulative meaningful incumbent progress independently of tiny gains."""
import math


class IncumbentProgress:
    def __init__(self, value, now, relative_gain=0.001):
        self.anchor = float(value) if value is not None else None
        self.last_progress = float(now)
        self.relative_gain = max(0.0, float(relative_gain))
        self.updates = 0

    def observe(self, value, now):
        if value is None or not math.isfinite(float(value)):
            return
        value = float(value)
        threshold = max(1e-6, self.relative_gain * max(abs(self.anchor or 0.0), 1.0))
        if self.anchor is None or value < self.anchor - threshold:
            self.anchor = value
            self.last_progress = float(now)
            self.updates += 1

    def stalled(self, now, limit):
        return float(limit) > 0 and float(now) - self.last_progress >= float(limit)
