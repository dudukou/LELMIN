# synheat_cmu_niso_minlp.py
# ------------------------------------------------------------
# CMU/SYNHEAT-style NISO MINLP (stage-wise superstructure)
# Goal: "尽量严格复刻" CMU GAMS 里 NISO 扩展的变量名/方程族风格：
#   - Z(I,J,K), ZHU(J), ZCU(I)  (binary)
#   - Q(I,J,K), QH(J), QC(I)    (heat duties)
#   - THB(I,K) / TCB(J,K)       (stage boundary temperatures)
#   - FH(I,J,K), FC(I,J,K)      (branch heat-capacity flow / split flow)
#   - TH(I,J,K), TC(I,J,K)      (branch outlet temperatures)
#   - DT1(I,J,K), DT2(I,J,K)    (approach temperatures)
#   - SPLITH / SPLITC control (SPLIT=0/1/2/3 like CMU)
#   - FORBID / REQUIR
#   - QL/QU bounds
#
# Notes:
# 1) 这是非凸 MINLP（binary + bilinear + nonlinear cost）
# 2) 在“严格复刻”方向上：这里用 FH/FC + FLOWH/FLOWC + ENERBALH/ENERBALC + CHECK/MIX 结构
# 3) 面积/成本函数统一使用严格 LMTD；仅在等端温差的可去奇点处使用解析极限。

from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Iterable, Any, Optional, Tuple
import pyomo.environ as pyo

try:
    from .thermodynamics import lmtd_expression
except ImportError:  # pragma: no cover - script-style fallback
    from thermodynamics import lmtd_expression  # type: ignore

# ----------------------------
# Data container (CMU-like)
# ----------------------------
@dataclass
class CMUData:
    I: Iterable[str]
    J: Iterable[str]
    NOK: int  # number of stages

    # stream data
    TIIN: Dict[str, float]
    TIOUT: Dict[str, float]
    FCI: Dict[str, float]   # heat capacity flowrate hot
    CFI: Dict[str, float]   # hot film coeff (or htc)

    TJIN: Dict[str, float]
    TJOUT: Dict[str, float]
    FCJ: Dict[str, float]
    CFJ: Dict[str, float]

    TMAPP: float

    # utilities (extreme)
    THUIN: float
    THUOUT: float
    CFHU: float

    TCUIN: float
    TCUOUT: float
    CFCU: float

    # economics
    HUCOST: float
    CUCOST: float
    UNITC: float
    ACOEFF: float
    HUCOEFF: float
    CUCOEFF: float
    AEXP: float

    # split control: 0 none, 1 hot, 2 cold, 3 both
    SPLIT: int = 0

    # bounds & forbids/requires
    QLHC: Optional[Dict[Tuple[str, str], float]] = None
    QUHC: Optional[Dict[Tuple[str, str], float]] = None
    QLHW: Optional[Dict[str, float]] = None  # hot->CU lower
    QUHW: Optional[Dict[str, float]] = None
    QLCS: Optional[Dict[str, float]] = None  # HU->cold lower
    QUCS: Optional[Dict[str, float]] = None

    FORBID: Optional[Dict[Tuple[str, str], int]] = None
    FORBIDCU: Optional[Dict[str, int]] = None
    FORBIDHU: Optional[Dict[str, int]] = None

    REQUIR: Optional[Dict[Tuple[str, str], int]] = None
    REQUIRCU: Optional[Dict[str, int]] = None
    REQUIRHU: Optional[Dict[str, int]] = None


def build_cmu_synheat_niso_minlp(data: CMUData) -> pyo.ConcreteModel:
    m = pyo.ConcreteModel("CMU_SYNHEAT_NISO_MINLP")

    # ----------------------------
    # Sets
    # ----------------------------
    m.I = pyo.Set(initialize=list(data.I))
    m.J = pyo.Set(initialize=list(data.J))
    m.K = pyo.RangeSet(1, data.NOK)         # stages
    m.KB = pyo.RangeSet(1, data.NOK + 1)    # stage boundaries (K+1)

    firstB = 1
    lastB = data.NOK + 1

    # ----------------------------
    # Parameters
    # ----------------------------
    m.TIIN = pyo.Param(m.I, initialize=data.TIIN)
    m.TIOUT = pyo.Param(m.I, initialize=data.TIOUT)
    m.FCI = pyo.Param(m.I, initialize=data.FCI)
    m.CFI = pyo.Param(m.I, initialize=data.CFI)

    m.TJIN = pyo.Param(m.J, initialize=data.TJIN)
    m.TJOUT = pyo.Param(m.J, initialize=data.TJOUT)
    m.FCJ = pyo.Param(m.J, initialize=data.FCJ)
    m.CFJ = pyo.Param(m.J, initialize=data.CFJ)

    m.TMAPP = pyo.Param(initialize=data.TMAPP)

    m.THUIN = pyo.Param(initialize=data.THUIN)
    m.THUOUT = pyo.Param(initialize=data.THUOUT)
    m.CFHU = pyo.Param(initialize=data.CFHU)

    m.TCUIN = pyo.Param(initialize=data.TCUIN)
    m.TCUOUT = pyo.Param(initialize=data.TCUOUT)
    m.CFCU = pyo.Param(initialize=data.CFCU)

    m.HUCOST = pyo.Param(initialize=data.HUCOST)
    m.CUCOST = pyo.Param(initialize=data.CUCOST)
    m.UNITC = pyo.Param(initialize=data.UNITC)
    m.ACOEFF = pyo.Param(initialize=data.ACOEFF)
    m.HUCOEFF = pyo.Param(initialize=data.HUCOEFF)
    m.CUCOEFF = pyo.Param(initialize=data.CUCOEFF)
    m.AEXP = pyo.Param(initialize=data.AEXP)

    # total heat
    def _ECH(m, i):
        return pyo.value(m.FCI[i]) * (pyo.value(m.TIIN[i]) - pyo.value(m.TIOUT[i]))
    def _ECC(m, j):
        return pyo.value(m.FCJ[j]) * (pyo.value(m.TJOUT[j]) - pyo.value(m.TJIN[j]))
    m.ECH = pyo.Param(m.I, initialize=_ECH)
    m.ECC = pyo.Param(m.J, initialize=_ECC)

    # Big-M for temperature approaches (CMU uses GAMMA(I,J))
    def _GAMMA(m, i, j):
        cands = [
            abs(pyo.value(m.TIIN[i]) - pyo.value(m.TJIN[j])),
            abs(pyo.value(m.TIIN[i]) - pyo.value(m.TJOUT[j])),
            abs(pyo.value(m.TIOUT[i]) - pyo.value(m.TJIN[j])),
            abs(pyo.value(m.TIOUT[i]) - pyo.value(m.TJOUT[j])),
        ]
        return max(cands) + pyo.value(m.TMAPP)
    m.GAMMA = pyo.Param(m.I, m.J, initialize=_GAMMA)

    # bounds / forbids / requires defaults
    def _get_pair_map(mp, default=0):
        if mp is None:
            return {(i, j): default for i in data.I for j in data.J}
        out = {(i, j): default for i in data.I for j in data.J}
        out.update({(str(i), str(j)): mp[(i, j)] for (i, j) in mp})
        return out

    def _get_1d_map(mp, keys, default=0):
        if mp is None:
            return {k: default for k in keys}
        out = {k: default for k in keys}
        out.update({str(k): mp[k] for k in mp})
        return out

    FORBID = _get_pair_map(data.FORBID, 0)
    REQUIR = _get_pair_map(data.REQUIR, 0)
    FORBIDCU = _get_1d_map(data.FORBIDCU, data.I, 0)
    FORBIDHU = _get_1d_map(data.FORBIDHU, data.J, 0)
    REQUIRCU = _get_1d_map(data.REQUIRCU, data.I, 0)
    REQUIRHU = _get_1d_map(data.REQUIRHU, data.J, 0)

    # duty bounds
    QUHC = _get_pair_map(data.QUHC, default=10**20)
    QLHC = _get_pair_map(data.QLHC, default=0.0)
    QUHW = _get_1d_map(data.QUHW, data.I, default=10**20)
    QLHW = _get_1d_map(data.QLHW, data.I, default=0.0)
    QUCS = _get_1d_map(data.QUCS, data.J, default=10**20)
    QLCS = _get_1d_map(data.QLCS, data.J, default=0.0)

    # apply forbidden bounds (like GAMS sets QU=0)
    for (i, j), v in FORBID.items():
        if int(v) == 1:
            QUHC[(i, j)] = 0.0
    for i, v in FORBIDCU.items():
        if int(v) == 1:
            QUHW[i] = 0.0
    for j, v in FORBIDHU.items():
        if int(v) == 1:
            QUCS[j] = 0.0

    m.QUHC = pyo.Param(m.I, m.J, initialize=lambda m, i, j: float(QUHC[(i, j)]))
    m.QLHC = pyo.Param(m.I, m.J, initialize=lambda m, i, j: float(QLHC[(i, j)]))
    m.QUHW = pyo.Param(m.I, initialize=lambda m, i: float(QUHW[i]))
    m.QLHW = pyo.Param(m.I, initialize=lambda m, i: float(QLHW[i]))
    m.QUCS = pyo.Param(m.J, initialize=lambda m, j: float(QUCS[j]))
    m.QLCS = pyo.Param(m.J, initialize=lambda m, j: float(QLCS[j]))

    m.FORBID = pyo.Param(m.I, m.J, initialize=lambda m, i, j: int(FORBID[(i, j)]))
    m.REQUIR = pyo.Param(m.I, m.J, initialize=lambda m, i, j: int(REQUIR[(i, j)]))
    m.FORBIDCU = pyo.Param(m.I, initialize=lambda m, i: int(FORBIDCU[i]))
    m.FORBIDHU = pyo.Param(m.J, initialize=lambda m, j: int(FORBIDHU[j]))
    m.REQUIRCU = pyo.Param(m.I, initialize=lambda m, i: int(REQUIRCU[i]))
    m.REQUIRHU = pyo.Param(m.J, initialize=lambda m, j: int(REQUIRHU[j]))

    # Split control
    SPLIT = int(data.SPLIT)

    # ----------------------------
    # Variables (CMU-like names)
    # ----------------------------
    # structure binaries
    m.Z = pyo.Var(m.I, m.J, m.K, within=pyo.Binary)
    m.ZCU = pyo.Var(m.I, within=pyo.Binary)
    m.ZHU = pyo.Var(m.J, within=pyo.Binary)

    # heat duties
    m.Q = pyo.Var(m.I, m.J, m.K, within=pyo.NonNegativeReals)
    m.QC = pyo.Var(m.I, within=pyo.NonNegativeReals)   # hot -> CU
    m.QH = pyo.Var(m.J, within=pyo.NonNegativeReals)   # HU -> cold

    # boundary temps (stage-wise)
    m.THB = pyo.Var(m.I, m.KB, within=pyo.NonNegativeReals)  # hot boundary temps
    m.TCB = pyo.Var(m.J, m.KB, within=pyo.NonNegativeReals)  # cold boundary temps

    # NISO split "flows" (branch heat-capacity flowrate)
    m.FH = pyo.Var(m.I, m.J, m.K, within=pyo.NonNegativeReals)  # hot branch heat-capacity flow
    m.FC = pyo.Var(m.I, m.J, m.K, within=pyo.NonNegativeReals)  # cold branch heat-capacity flow

    # bypass heat-capacity flow (explicit)
    m.FH0 = pyo.Var(m.I, m.K, within=pyo.NonNegativeReals)
    m.FC0 = pyo.Var(m.J, m.K, within=pyo.NonNegativeReals)

    # branch outlet temps
    m.TH = pyo.Var(m.I, m.J, m.K, within=pyo.NonNegativeReals)  # hot branch outlet temp
    m.TC = pyo.Var(m.I, m.J, m.K, within=pyo.NonNegativeReals)  # cold branch outlet temp

    # approach temperatures
    m.DT1 = pyo.Var(m.I, m.J, m.K, within=pyo.NonNegativeReals)
    m.DT2 = pyo.Var(m.I, m.J, m.K, within=pyo.NonNegativeReals)

    # helper: SPH/SPC like CMU post-processing (can be vars or expressions)
    m.SPH = pyo.Expression(m.I, m.K, rule=lambda m, i, k: sum(m.Z[i, j, k] for j in m.J))
    m.SPC = pyo.Expression(m.J, m.K, rule=lambda m, j, k: sum(m.Z[i, j, k] for i in m.I))

    # ----------------------------
    # Bounds / fixing inlet boundary temps like CMU
    # ----------------------------
    # THB hot: fixed at first boundary to TIIN
    for i in m.I:
        m.THB[i, firstB].fix(pyo.value(m.TIIN[i]))
        for kb in m.KB:
            m.THB[i, kb].setlb(pyo.value(m.TIOUT[i]))
            m.THB[i, kb].setub(pyo.value(m.TIIN[i]))

    # TCB cold: fixed at last boundary to TJIN (countercurrent indexing)
    for j in m.J:
        m.TCB[j, lastB].fix(pyo.value(m.TJIN[j]))
        for kb in m.KB:
            m.TCB[j, kb].setlb(pyo.value(m.TJIN[j]))
            m.TCB[j, kb].setub(pyo.value(m.TJOUT[j]))

    # Approach temp lower bound base
    for i in m.I:
        for j in m.J:
            for k in m.K:
                m.DT1[i, j, k].setlb(pyo.value(m.TMAPP))
                m.DT2[i, j, k].setlb(pyo.value(m.TMAPP))

    # ----------------------------
    # Core constraints (CMU-like families)
    # ----------------------------

    # --- LOGIC / BOUNDS (QU/QL + binaries) ---
    # duty bounds and binary activation
    def QUHC_rule(m, i, j, k):
        return m.Q[i, j, k] <= m.QUHC[i, j] * m.Z[i, j, k]
    m.BND_QUHC = pyo.Constraint(m.I, m.J, m.K, rule=QUHC_rule)

    def QLHC_rule(m, i, j, k):
        # if required, enforce lower bound when active; else allow 0
        return m.Q[i, j, k] >= m.QLHC[i, j] * m.Z[i, j, k]
    m.BND_QLHC = pyo.Constraint(m.I, m.J, m.K, rule=QLHC_rule)

    def QUHW_rule(m, i):
        return m.QC[i] <= m.QUHW[i] * m.ZCU[i]
    m.BND_QUHW = pyo.Constraint(m.I, rule=QUHW_rule)

    def QLHW_rule(m, i):
        return m.QC[i] >= m.QLHW[i] * m.ZCU[i]
    m.BND_QLHW = pyo.Constraint(m.I, rule=QLHW_rule)

    def QUCS_rule(m, j):
        return m.QH[j] <= m.QUCS[j] * m.ZHU[j]
    m.BND_QUCS = pyo.Constraint(m.J, rule=QUCS_rule)

    def QLCS_rule(m, j):
        return m.QH[j] >= m.QLCS[j] * m.ZHU[j]
    m.BND_QLCS = pyo.Constraint(m.J, rule=QLCS_rule)

    # forbidden matches: force Z=0 / utilities too
    def forbid_rule(m, i, j, k):
        return m.Z[i, j, k] <= 1 - m.FORBID[i, j]
    m.FORBID_Z = pyo.Constraint(m.I, m.J, m.K, rule=forbid_rule)

    def forbid_cu_rule(m, i):
        return m.ZCU[i] <= 1 - m.FORBIDCU[i]
    m.FORBID_ZCU = pyo.Constraint(m.I, rule=forbid_cu_rule)

    def forbid_hu_rule(m, j):
        return m.ZHU[j] <= 1 - m.FORBIDHU[j]
    m.FORBID_ZHU = pyo.Constraint(m.J, rule=forbid_hu_rule)

    # required matches: enforce at least one stage selected
    def requir_rule(m, i, j):
        if pyo.value(m.REQUIR[i, j]) == 0:
            return pyo.Constraint.Skip
        return sum(m.Z[i, j, k] for k in m.K) >= 1
    m.REQUIR_Z = pyo.Constraint(m.I, m.J, rule=requir_rule)

    def requir_cu_rule(m, i):
        if pyo.value(m.REQUIRCU[i]) == 0:
            return pyo.Constraint.Skip
        return m.ZCU[i] >= 1
    m.REQUIR_ZCU = pyo.Constraint(m.I, rule=requir_cu_rule)

    def requir_hu_rule(m, j):
        if pyo.value(m.REQUIRHU[j]) == 0:
            return pyo.Constraint.Skip
        return m.ZHU[j] >= 1
    m.REQUIR_ZHU = pyo.Constraint(m.J, rule=requir_hu_rule)

    # --- SPLIT CONTROL (SPLIT=0/1/2/3) ---
    # SPLIT=0: no split both sides => SPH<=1, SPC<=1
    # SPLIT=1: hot split allowed, cold no split => SPC<=1
    # SPLIT=2: cold split allowed, hot no split => SPH<=1
    # SPLIT=3: both allowed => no such constraints
    if SPLIT in (0, 2):
        m.SPLITH = pyo.Constraint(m.I, m.K, rule=lambda m, i, k: m.SPH[i, k] <= 1)
    if SPLIT in (0, 1):
        m.SPLITC = pyo.Constraint(m.J, m.K, rule=lambda m, j, k: m.SPC[j, k] <= 1)

    # --- FLOWH / FLOWC (split flows sum to total heat-capacity flow) ---
    def FLOWH_rule(m, i, k):
        return sum(m.FH[i, j, k] for j in m.J) + m.FH0[i, k] == m.FCI[i]
    m.FLOWH = pyo.Constraint(m.I, m.K, rule=FLOWH_rule)

    def FLOWC_rule(m, j, k):
        return sum(m.FC[i, j, k] for i in m.I) + m.FC0[j, k] == m.FCJ[j]
    m.FLOWC = pyo.Constraint(m.J, m.K, rule=FLOWC_rule)

    # link branch flows to exchanger activation (if Z=0 => FH/FC =0)
    def FH_act_rule(m, i, j, k):
        return m.FH[i, j, k] <= m.FCI[i] * m.Z[i, j, k]
    m.FH_ACT = pyo.Constraint(m.I, m.J, m.K, rule=FH_act_rule)

    def FC_act_rule(m, i, j, k):
        return m.FC[i, j, k] <= m.FCJ[j] * m.Z[i, j, k]
    m.FC_ACT = pyo.Constraint(m.I, m.J, m.K, rule=FC_act_rule)

    # --- ENERBALH / ENERBALC (per exchanger) ---
    # Q = FH*(THB_in - TH_branch_out)
    def ENERBALH_rule(m, i, j, k):
        return m.Q[i, j, k] == m.FH[i, j, k] * (m.THB[i, k] - m.TH[i, j, k])
    m.ENERBALH = pyo.Constraint(m.I, m.J, m.K, rule=ENERBALH_rule)

    # Q = FC*(TC_branch_out - TCB_in) , note cold "in" at boundary k+1 in countercurrent staging
    def ENERBALC_rule(m, i, j, k):
        return m.Q[i, j, k] == m.FC[i, j, k] * (m.TC[i, j, k] - m.TCB[j, k + 1])
    m.ENERBALC = pyo.Constraint(m.I, m.J, m.K, rule=ENERBALC_rule)

    # --- MIXH / MIXC (stage boundary mixing) ---
    # THB(i,k+1)*FCI = sum_j FH*TH + FH0*THB(i,k)
    def MIXH_rule(m, i, k):
        return m.THB[i, k + 1] * m.FCI[i] == sum(m.FH[i, j, k] * m.TH[i, j, k] for j in m.J) + m.FH0[i, k] * m.THB[i, k]
    m.MIXH = pyo.Constraint(m.I, m.K, rule=MIXH_rule)

    # TCB(j,k)*FCJ = sum_i FC*TC + FC0*TCB(j,k+1)
    def MIXC_rule(m, j, k):
        return m.TCB[j, k] * m.FCJ[j] == sum(m.FC[i, j, k] * m.TC[i, j, k] for i in m.I) + m.FC0[j, k] * m.TCB[j, k + 1]
    m.MIXC = pyo.Constraint(m.J, m.K, rule=MIXC_rule)

    # --- Global stream balances (TEH/TEC like synheat) ---
    def TEH_rule(m, i):
        return m.ECH[i] == sum(m.Q[i, j, k] for j in m.J for k in m.K) + m.QC[i]
    m.TEH = pyo.Constraint(m.I, rule=TEH_rule)

    def TEC_rule(m, j):
        return m.ECC[j] == sum(m.Q[i, j, k] for i in m.I for k in m.K) + m.QH[j]
    m.TEC = pyo.Constraint(m.J, rule=TEC_rule)

    # --- Utility coupling to targets (EQC/EQH like synheat) ---
    def EQC_rule(m, i):
        return m.QC[i] == m.FCI[i] * (m.THB[i, lastB] - m.TIOUT[i])
    m.EQC = pyo.Constraint(m.I, rule=EQC_rule)

    def EQH_rule(m, j):
        return m.QH[j] == m.FCJ[j] * (m.TJOUT[j] - m.TCB[j, firstB])
    m.EQH = pyo.Constraint(m.J, rule=EQH_rule)

    # --- Monotonic bounds (MONTH/MONTC) ---
    def MONTH_rule(m, i, k):
        return m.THB[i, k] >= m.THB[i, k + 1]
    m.MONTH = pyo.Constraint(m.I, m.K, rule=MONTH_rule)

    def MONTC_rule(m, j, k):
        # cold warms up toward boundary 1, so TCB(j,k) >=? depends indexing:
        # We set TCB fixed at last boundary= TJIN, and k decreases "upstream".
        # In this indexing, a typical constraint is TCB(j,k) >= TCB(j,k+1)?? No.
        # Here: TCB(j,k) should be >= TCB(j,k+1) because k is "closer to hot end".
        return m.TCB[j, k] >= m.TCB[j, k + 1]
    m.MONTC = pyo.Constraint(m.J, m.K, rule=MONTC_rule)

    # --- DT constraints (LOGDTH/LOGDTC style) ---
    # DT1 <= THB_in - TC_out + GAMMA*(1-Z)
    def LOGDT1_rule(m, i, j, k):
        return m.DT1[i, j, k] <= (m.THB[i, k] - m.TC[i, j, k]) + m.GAMMA[i, j] * (1 - m.Z[i, j, k])
    m.LOGDT1 = pyo.Constraint(m.I, m.J, m.K, rule=LOGDT1_rule)

    # DT2 <= TH_out - TCB_in + GAMMA*(1-Z)
    def LOGDT2_rule(m, i, j, k):
        return m.DT2[i, j, k] <= (m.TH[i, j, k] - m.TCB[j, k + 1]) + m.GAMMA[i, j] * (1 - m.Z[i, j, k])
    m.LOGDT2 = pyo.Constraint(m.I, m.J, m.K, rule=LOGDT2_rule)

    # enforce minimum approach only when active
    def MINDT1_rule(m, i, j, k):
        return m.DT1[i, j, k] >= m.TMAPP - m.GAMMA[i, j] * (1 - m.Z[i, j, k])
    m.MINDT1 = pyo.Constraint(m.I, m.J, m.K, rule=MINDT1_rule)

    def MINDT2_rule(m, i, j, k):
        return m.DT2[i, j, k] >= m.TMAPP - m.GAMMA[i, j] * (1 - m.Z[i, j, k])
    m.MINDT2 = pyo.Constraint(m.I, m.J, m.K, rule=MINDT2_rule)

    def HU_MINDT_HOT_rule(m, j):
        gamma = pyo.value(m.TMAPP) + max(
            abs(pyo.value(m.THUIN) - pyo.value(m.TJOUT[j])),
            abs(pyo.value(m.THUOUT) - pyo.value(m.TJIN[j])),
        )
        return m.THUIN - m.TJOUT[j] + gamma * (1 - m.ZHU[j]) >= m.TMAPP

    def HU_MINDT_COLD_rule(m, j):
        gamma = pyo.value(m.TMAPP) + max(
            abs(pyo.value(m.THUIN) - pyo.value(m.TJOUT[j])),
            abs(pyo.value(m.THUOUT) - pyo.value(m.TJIN[j])),
        )
        return m.THUOUT - m.TCB[j, firstB] + gamma * (1 - m.ZHU[j]) >= m.TMAPP

    def CU_MINDT_HOT_rule(m, i):
        gamma = pyo.value(m.TMAPP) + max(
            abs(pyo.value(m.TIIN[i]) - pyo.value(m.TCUOUT)),
            abs(pyo.value(m.TIOUT[i]) - pyo.value(m.TCUIN)),
        )
        return m.THB[i, lastB] - m.TCUOUT + gamma * (1 - m.ZCU[i]) >= m.TMAPP

    def CU_MINDT_COLD_rule(m, i):
        gamma = pyo.value(m.TMAPP) + max(
            abs(pyo.value(m.TIIN[i]) - pyo.value(m.TCUOUT)),
            abs(pyo.value(m.TIOUT[i]) - pyo.value(m.TCUIN)),
        )
        return m.TIOUT[i] - m.TCUIN + gamma * (1 - m.ZCU[i]) >= m.TMAPP

    m.HU_MINDT_HOT = pyo.Constraint(m.J, rule=HU_MINDT_HOT_rule)
    m.HU_MINDT_COLD = pyo.Constraint(m.J, rule=HU_MINDT_COLD_rule)
    m.CU_MINDT_HOT = pyo.Constraint(m.I, rule=CU_MINDT_HOT_rule)
    m.CU_MINDT_COLD = pyo.Constraint(m.I, rule=CU_MINDT_COLD_rule)

    # ----------------------------
    # U-values (CMU uses film coeff; we follow same physical idea)
    # ----------------------------
    def UHC(m, i, j):
        return 1.0 / (1.0 / m.CFI[i] + 1.0 / m.CFJ[j])
    m.UHC = pyo.Expression(m.I, m.J, rule=UHC)

    def UHU(m, j):
        return 1.0 / (1.0 / m.CFHU + 1.0 / m.CFJ[j])
    m.UHU = pyo.Expression(m.J, rule=UHU)

    def UCU(m, i):
        return 1.0 / (1.0 / m.CFI[i] + 1.0 / m.CFCU)
    m.UCU = pyo.Expression(m.I, rule=UCU)

    # ----------------------------
    # Objective (CMU-style TAC composition with strict LMTD)
    # ----------------------------
    eps = 1e-6

    def regularized_area_cost(coefficient, area):
        return coefficient * ((area + eps) ** m.AEXP - eps**m.AEXP)

    def area(m, i, j, k):
        delta = lmtd_expression(m.DT1[i, j, k], m.DT2[i, j, k], pyo)
        return m.Q[i, j, k] / (m.UHC[i, j] * delta)

    # recovery area cost
    rec_area_cost = sum(
        regularized_area_cost(m.ACOEFF, area(m, i, j, k))
        for i in m.I
        for j in m.J
        for k in m.K
    )

    def hu_area(m, j):
        left = (m.THUIN - m.TJOUT[j])
        right = (m.THUOUT - m.TCB[j, firstB])
        return m.QH[j] / (m.UHU[j] * lmtd_expression(left, right, pyo))

    def cu_area(m, i):
        left = (m.THB[i, lastB] - m.TCUOUT)
        right = (m.TIOUT[i] - m.TCUIN)
        return m.QC[i] / (m.UCU[i] * lmtd_expression(left, right, pyo))

    hu_area_cost = sum(
        regularized_area_cost(m.HUCOEFF, hu_area(m, j))
        for j in m.J
    )
    cu_area_cost = sum(
        regularized_area_cost(m.CUCOEFF, cu_area(m, i))
        for i in m.I
    )

    energy_cost = sum(m.HUCOST * m.QH[j] for j in m.J) + sum(m.CUCOST * m.QC[i] for i in m.I)

    fixed_units = (
        sum(m.Z[i, j, k] for i in m.I for j in m.J for k in m.K)
        + sum(m.ZHU[j] for j in m.J)
        + sum(m.ZCU[i] for i in m.I)
    )
    fixed_cost = m.UNITC * fixed_units

    m.TAC = pyo.Objective(expr=fixed_cost + energy_cost + rec_area_cost + hu_area_cost + cu_area_cost, sense=pyo.minimize)

    return m


# ------------------------------------------------------------
# Optional: loader from instances.py.
# It won’t have FORBID/REQUIR/QL/QU/SPLIT in that dataset,
# so we set them to defaults (no forbids, no requires, QU=INF).
# ------------------------------------------------------------
def load_from_compare_example(example_id: Any, SPLIT: int = 0) -> CMUData:
    from instances import example as ExampleData

    # Normalize id: allow "1", 1, "example1", "example10", etc.
    if isinstance(example_id, str):
        ex_id = example_id.strip()
        if ex_id.isdigit():
            example_id = int(ex_id)
        elif not ex_id.startswith("example"):
            example_id = f"example{ex_id}"
        else:
            example_id = ex_id

    ex = ExampleData()
    payload = ex.data(example_id)
    if payload is None:
        raise ValueError(f"Unknown example id: {example_id}")

    (
        thin,
        thout,
        hh,
        fh,
        tcin,
        tcout,
        hc,
        fc,
        hucost,
        hucoeff,
        thuin,
        thuout,
        hhu,
        cucost,
        cucoeff,
        tcuin,
        tcuout,
        hcu,
        unitc,
        acoeff,
        aexp,
        emat,
        _hrat,
        _nmin_max,
        stage_num,
    ) = payload

    I = sorted(thin.keys())
    J = sorted(tcin.keys())

    # map to CMU-like names
    return CMUData(
        I=I,
        J=J,
        NOK=stage_num,
        TIIN=thin,
        TIOUT=thout,
        FCI=fh,
        CFI=hh,
        TJIN=tcin,
        TJOUT=tcout,
        FCJ=fc,
        CFJ=hc,
        TMAPP=emat,
        THUIN=thuin,
        THUOUT=thuout,
        CFHU=hhu,
        TCUIN=tcuin,
        TCUOUT=tcuout,
        CFCU=hcu,
        HUCOST=hucost,
        CUCOST=cucost,
        UNITC=unitc,
        ACOEFF=acoeff,
        HUCOEFF=hucoeff,
        CUCOEFF=cucoeff,
        AEXP=aexp,
        SPLIT=SPLIT,
        # leaving bounds/forbid/require as defaults -> "none"
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--exampleid", type=str, default="example9")
    parser.add_argument("--solver", type=str, default="scip")
    parser.add_argument("--time", type=float, default=60.0)
    parser.add_argument("--split", type=int, default=0, help="0 none, 1 hot, 2 cold, 3 both")
    args = parser.parse_args()

    data = load_from_compare_example(args.exampleid, SPLIT=args.split)
    m = build_cmu_synheat_niso_minlp(data)

    opt = pyo.SolverFactory(args.solver)
    res = opt.solve(m, tee=True, options={"limits/time": args.time})
    print(res.solver.status, res.solver.termination_condition)

    # print selected matches
    for i in m.I:
        for j in m.J:
            for k in m.K:
                if pyo.value(m.Z[i, j, k]) > 0.5:
                    print("HX", i, j, k, "Q=", pyo.value(m.Q[i, j, k]),
                          "DT1=", pyo.value(m.DT1[i, j, k]),
                          "DT2=", pyo.value(m.DT2[i, j, k]))
                    
    for j in m.J:
          if pyo.value(m.ZHU[j]) > 0.5:
               print("HU ->", j, "QH=", pyo.value(m.QH[j]))

    for i in m.I:
          if pyo.value(m.ZCU[i]) > 0.5:
               print(i, "-> CU", "QC=", pyo.value(m.QC[i]))
    print("TAC =", pyo.value(m.TAC))
