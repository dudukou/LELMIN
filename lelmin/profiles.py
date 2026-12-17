from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence


Match = tuple[str, str]


@dataclass(frozen=True)
class HENMatchSet:
    """Filtered HEN interface seen by evolved code plus mapping to TAC columns."""

    matches: list[Match]
    qs: list[float]
    full_columns: list[Match]
    full_indices: list[int]
    max_stage: int

    def expand_state(self, state: Sequence[int]) -> list[int]:
        full = [0 for _ in self.full_columns]
        for local_i, full_i in enumerate(self.full_indices):
            if local_i < len(state):
                full[full_i] = int(state[local_i])
        return full


@dataclass(frozen=True)
class HENProfile:
    d: float
    Dmax: float
    s: float
    Smax: float
    ccc: float
    cca: float
    ccm: float
    n_discrete: int
    n_hot: int
    n_cold: int
    n_hu: int
    n_cu: int

    def as_tuple(self) -> tuple[float, float, float, float, float, float, float]:
        return (self.d, self.Dmax, self.s, self.Smax, self.ccc, self.cca, self.ccm)

    def as_dict(self) -> dict[str, float]:
        return {
            "d": self.d,
            "Dmax": self.Dmax,
            "s": self.s,
            "Smax": self.Smax,
            "ccc": self.ccc,
            "cca": self.cca,
            "ccm": self.ccm,
            "n_discrete": float(self.n_discrete),
            "n_hot": float(self.n_hot),
            "n_cold": float(self.n_cold),
            "n_hu": float(self.n_hu),
            "n_cu": float(self.n_cu),
        }


def _stream_duties(data: tuple[Any, ...]) -> tuple[dict[str, float], dict[str, float]]:
    thin, thout, _, fh = data[0], data[1], data[2], data[3]
    tcin, tcout, _, fc = data[4], data[5], data[6], data[7]
    hot = {h: max(0.0, float(fh[h]) * (float(thin[h]) - float(thout[h]))) for h in thin}
    cold = {c: max(0.0, float(fc[c]) * (float(tcout[c]) - float(tcin[c]))) for c in tcin}
    return hot, cold


def heat_load_for_match(data: tuple[Any, ...], match: Match) -> float:
    """True heat-load upper bound for one HEN edge."""
    hot_loads, cold_loads = _stream_duties(data)
    h, c = match
    if h == "HU":
        return cold_loads.get(c, 0.0)
    if c == "CU":
        return hot_loads.get(h, 0.0)
    return min(hot_loads.get(h, 0.0), cold_loads.get(c, 0.0))


def build_hen_matches_and_qs(data: tuple[Any, ...], full_columns: Sequence[Match], max_stage: int) -> HENMatchSet:
    matches: list[Match] = []
    qs: list[float] = []
    full_indices: list[int] = []
    for i, match in enumerate(full_columns):
        q = float(heat_load_for_match(data, match))
        if q <= 1e-12:
            continue
        matches.append((str(match[0]), str(match[1])))
        qs.append(q)
        full_indices.append(i)
    return HENMatchSet(matches=matches, qs=qs, full_columns=list(full_columns), full_indices=full_indices, max_stage=max_stage)


def _connected_components(nodes: Iterable[int], edges: Iterable[tuple[int, int]]) -> list[set[int]]:
    adjacency = {n: set() for n in nodes}
    for a, b in edges:
        if a == b:
            continue
        adjacency.setdefault(a, set()).add(b)
        adjacency.setdefault(b, set()).add(a)
    seen: set[int] = set()
    comps: list[set[int]] = []
    for node in adjacency:
        if node in seen:
            continue
        stack = [node]
        comp: set[int] = set()
        seen.add(node)
        while stack:
            cur = stack.pop()
            comp.add(cur)
            for nxt in adjacency[cur]:
                if nxt not in seen:
                    seen.add(nxt)
                    stack.append(nxt)
        comps.append(comp)
    return comps


def _hen_incidence(
    data: tuple[Any, ...], matches: Sequence[Match]
) -> tuple[list[set[str]], list[set[str]], list[set[str]]]:
    """
    HEN-specific symbolic incidence model used to evaluate the article formulas.
    Each match variable participates in stream heat-balance constraints, a global
    active-count constraint, and a stage assignment constraint. Continuous
    impact counts associated heat-flow and stream temperature variables. The full
    incidence sets are retained for variable-level statistics, while the local
    incidence sets exclude the global active-count constraint for topology
    clustering.
    """
    constraints: list[set[str]] = []
    local_constraints: list[set[str]] = []
    continuous: list[set[str]] = []
    for i, (h, c) in enumerate(matches):
        cons = {f"stage:{i}", "active_count"}
        local_cons = {f"stage:{i}"}
        cont = {f"q:{i}"}
        if h != "HU":
            cons.add(f"hot_balance:{h}")
            local_cons.add(f"hot_balance:{h}")
            cont.update({f"q_hot:{h}", f"t_hot_in:{h}", f"t_hot_out:{h}"})
        if c != "CU":
            cons.add(f"cold_balance:{c}")
            local_cons.add(f"cold_balance:{c}")
            cont.update({f"q_cold:{c}", f"t_cold_in:{c}", f"t_cold_out:{c}"})
        constraints.append(cons)
        local_constraints.append(local_cons)
        continuous.append(cont)
    return constraints, local_constraints, continuous


def build_hen_profile(data: tuple[Any, ...], match_set: HENMatchSet) -> HENProfile:
    constraints, local_constraints, continuous = _hen_incidence(data, match_set.matches)
    d_i = [len(cset) for cset in constraints]
    s_i = [len(vset) for vset in continuous]

    edges: list[tuple[int, int]] = []
    for i in range(len(local_constraints)):
        for j in range(i + 1, len(local_constraints)):
            if local_constraints[i] & local_constraints[j]:
                edges.append((i, j))
    comps = _connected_components(range(len(constraints)), edges) if constraints else []
    sizes = [len(c) for c in comps]

    n_hot = len(data[0])
    n_cold = len(data[4])
    n_hu = sum(1 for h, _ in match_set.matches if h == "HU")
    n_cu = sum(1 for _, c in match_set.matches if c == "CU")
    return HENProfile(
        d=sum(d_i) / len(d_i) if d_i else 0.0,
        Dmax=max(d_i) if d_i else 0.0,
        s=sum(s_i) / len(s_i) if s_i else 0.0,
        Smax=max(s_i) if s_i else 0.0,
        ccc=float(len(comps)),
        cca=sum(sizes) / len(sizes) if sizes else 0.0,
        ccm=max(sizes) if sizes else 0.0,
        n_discrete=len(match_set.matches),
        n_hot=n_hot,
        n_cold=n_cold,
        n_hu=n_hu,
        n_cu=n_cu,
    )


def aggregate_profiles(profiles: Sequence[HENProfile]) -> dict[str, float]:
    """Training-set profile p=(d,Dmax,s,Smax,ccc,cca,ccm)."""
    if not profiles:
        return {"d": 0.0, "Dmax": 0.0, "s": 0.0, "Smax": 0.0, "ccc": 0.0, "cca": 0.0, "ccm": 0.0}
    n = len(profiles)
    return {
        "d": sum(p.d for p in profiles) / n,
        "Dmax": max(p.Dmax for p in profiles),
        "s": sum(p.s for p in profiles) / n,
        "Smax": max(p.Smax for p in profiles),
        "ccc": sum(p.ccc for p in profiles) / n,
        "cca": sum(p.cca for p in profiles) / n,
        "ccm": sum(p.ccm for p in profiles) / n,
    }


def format_profile_for_prompt(profile: dict[str, float] | HENProfile) -> str:
    vals = profile.as_dict() if isinstance(profile, HENProfile) else profile
    return (
        "Problem profile p=(d,Dmax,s,Smax,ccc,cca,ccm): "
        f"({vals['d']:.3f}, {vals['Dmax']:.3f}, {vals['s']:.3f}, {vals['Smax']:.3f}, "
        f"{vals['ccc']:.3f}, {vals['cca']:.3f}, {vals['ccm']:.3f})."
    )


def build_minlp_profile(model: Any) -> dict[str, float]:
    """Extract manuscript Eq.(4)-(8) directly from Pyomo constraint incidence.

    All active constraints define co-occurrence components; continuous influence
    is the union of continuous variables in constraints incident to each decision.
    No objective values, search history, HEN descriptors or BKS records are read.
    """
    from pyomo.environ import Constraint
    from pyomo.core.expr.visitor import identify_variables
    from .lns.minlp import collect_discrete_variables

    names = [v.name for v in collect_discrete_variables(model)]
    index = {name: i for i, name in enumerate(names)}
    degree = [0] * len(names)
    continuous = [set() for _ in names]
    parents = list(range(len(names)))

    def find(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    count = 0
    for constraint in model.component_data_objects(Constraint, active=True):
        count += 1
        members = list(identify_variables(constraint.body, include_fixed=True))
        discrete = [index[v.name] for v in members if v.name in index]
        linked = {v.name for v in members if not v.is_integer()}
        for i in discrete:
            degree[i] += 1
            continuous[i].update(linked)
            parents[find(i)] = find(discrete[0])
    sizes: dict[int, int] = {}
    for i in range(len(names)):
        root = find(i)
        sizes[root] = sizes.get(root, 0) + 1
    impacts = [len(group) for group in continuous]
    return {
        "d": sum(degree) / max(1, len(names)), "Dmax": max(degree, default=0),
        "s": sum(impacts) / max(1, len(names)), "Smax": max(impacts, default=0),
        "ccc": len(sizes), "cca": len(names) / max(1, len(sizes)),
        "ccm": max(sizes.values(), default=0), "n_discrete": len(names),
        "n_constraints": count,
    }


def package_root() -> Path:
    return Path(__file__).resolve().parent
