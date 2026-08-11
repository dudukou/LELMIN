from __future__ import annotations

import os


DEFAULT_HEN_REPAIRS = (
    "conditional_reroute,split_merge,coupled_reroute,topology_stage"
)


def hen_si_environment(repairs: str = DEFAULT_HEN_REPAIRS) -> dict[str, str]:
    """Return the public HEN SI runtime environment."""
    env = os.environ.copy()
    env.update(
        {
            "OPENBLAS_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
            "LELMIN_HEN_DYNAMIC_DESTROY": "1",
            "LELMIN_HEN_SOLVER_CONTEXT": "1",
            "LELMIN_HEN_REPAIRS": repairs,
            "LELMIN_HEN_AOS_PAIR_POLICY": "hybrid_polish",
            "LELMIN_HEN_AOS_STAGE_POLICY": "transition_polish",
            "LELMIN_HEN_AOS_TIME_NORMALIZED": "1",
            "LELMIN_HEN_AOS_FAMILY_WARMUP": "1",
            "LELMIN_HEN_AOS_MU": "0.25",
            "LELMIN_HEN_AOS_EPSILON": "0.08",
            "LELMIN_HEN_ACTIVE_CAP_POLICY": "portfolio",
            "LELMIN_HEN_ACTIVE_CAP_MARGIN": "0",
            "LELMIN_HEN_TOPOLOGY_STAGE_POOL": "600",
            "LELMIN_HEN_TOPOLOGY_STAGE_EVALS": "12",
            "LELMIN_HEN_TOPOLOGY_STAGE_TOPOLOGIES": "30",
            "LELMIN_HEN_TOPOLOGY_STAGE_EDGES": "8",
            "LELMIN_HEN_TOPOLOGY_STAGE_OPTIONS": "2",
            "LELMIN_HEN_TOPOLOGY_STAGE_VARIANTS": "2",
            "LELMIN_HEN_ACTION_STAGE_SLOTS": "2",
            "LELMIN_HEN_FIXED_Q_PAIR_EDGES": "24",
            "LELMIN_HEN_ACTION_SCORE_ADD_SINGLES": "80",
            "LELMIN_HEN_ACTION_SCORE_ADD_PAIRS": "180",
            "LELMIN_HEN_ACTION_SCORE_ADD_PAIR_WIDTH": "60",
            "LELMIN_HEN_ACTION_SCORE_STAGE_VARIANTS": "4",
            "LELMIN_HEN_SPLIT_MERGE_POOL": "220",
            "LELMIN_HEN_SPLIT_MERGE_EVALS": "10",
            "LELMIN_HEN_CONDITIONAL_REROUTE_POOL": "220",
            "LELMIN_HEN_CONDITIONAL_REROUTE_EVALS": "10",
            "LELMIN_HEN_COUPLED_REROUTE_POOL": "3000",
            "LELMIN_HEN_COUPLED_REROUTE_EVALS": "16",
            "LELMIN_HEN_COUPLED_REROUTE_PARENTS": "160",
            "LELMIN_HEN_COUPLED_REROUTE_POLISH_ONLY": "0",
            "LELMIN_HEN_COUPLED_REROUTE_SOURCE": "incumbent",
            "LELMIN_HEN_BRIDGE_ARCHIVE": "1",
            "LELMIN_HEN_BRIDGE_ALLOW_STAGE": "1",
            "LELMIN_HEN_BRIDGE_CAPACITY": "96",
            "LELMIN_HEN_BRIDGE_INTERVAL": "2",
            "LELMIN_HEN_BRIDGE_MIN_STAGNATION": "1",
            "LELMIN_HEN_BRIDGE_MAX_PENALTY": "0.02",
            "LELMIN_HEN_KERNEL_TIMEOUT": "25",
            "LELMIN_HEN_NLP_RETRIES": "3",
            "LELMIN_HEN_NISO_CASES": "example7",
            "LELMIN_HEN_SCIP_THREADS": "1",
        }
    )
    env.pop("LELMIN_HEN_SEARCH_SOLVERS", None)
    return env
