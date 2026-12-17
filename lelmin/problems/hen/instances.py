"""Corrected HEN inputs and the original comparison variants."""

if __package__:
    from .historical_instances import example as _Original
else:
    from historical_instances import example as _Original


CASES = _Original.AVAILABLE_CASES
CORRECTED_CASES = ("example8", "example9", "example10")
HISTORICAL_CASES = {name + "_historical": name for name in CORRECTED_CASES}


def case_id(name: str, dataset: str = "corrected") -> str:
    """Resolve a printed instance name for use by the solver and verifier."""
    if dataset not in ("corrected", "historical") or name not in CASES:
        raise ValueError(f"Unknown HEN dataset or instance ({dataset}, {name})")
    if dataset == "historical" and name in CORRECTED_CASES:
        return name + "_historical"
    return name


def case_dataset(case: str) -> str:
    if case in HISTORICAL_CASES:
        return "historical"
    if case in CORRECTED_CASES:
        return "corrected"
    if case in CASES:
        return "shared"
    raise ValueError(f"Unknown HEN case {case!r}")


class example(_Original):
    """Examples 1–7 are shared. Bare IDs 8–10 use the corrected inputs."""

    AVAILABLE_CASES = CASES + tuple(HISTORICAL_CASES)

    def data(self, ex):
        name = f"example{ex}" if isinstance(ex, int) else str(ex)
        if name in HISTORICAL_CASES:
            return _Original().data(HISTORICAL_CASES[name])
        if name not in CASES:
            raise ValueError(f"Unknown HEN case {name!r}; choose one of {self.AVAILABLE_CASES}")
        return getattr(self, name)()

    def example8(self):
        values = list(super().example8())
        values[7]["C10"] = 30.0  # Heat-capacity flow rate, kW/K
        values[21] = 1.0  # EMAT in K
        return tuple(values)

    def example9(self):
        values = list(super().example9())
        values[2]["H2"] = 0.06  # Film coefficient, kW/(m² K)
        values[21] = 1.0
        # The finite LNS encoding needs at least nine slots to represent S4.
        values[24] = 9
        return tuple(values)

    def example10(self):
        values = list(super().example10())
        values[4]["C1"] = 40.0  # Supply temperature in °C
        values[7]["C2"] = 35.0
        values[21] = 1.0
        return tuple(values)
