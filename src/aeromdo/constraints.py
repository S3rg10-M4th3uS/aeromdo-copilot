"""Single source of truth for Table 4.4 / MDO__FUNCAO_OBJETIVO.m design constraints."""

from __future__ import annotations

import pandas as pd


MIN_AR_ASA = 4.1
MIN_AR_SH = 4.1
MIN_CM_0 = 0.0
MAX_CM_A = 0.0  # Strict inequality: cm_a < MAX_CM_A
MIN_ME = 0.02
MAX_H_TOTAL = 0.9
MAX_B_ASA = 4.0
MAX_X_DEC = 55.0
MIN_PAYLOAD_KG = 1.0
PENALTY_RP = 1e-6


def compute_h_total(
    z_asa: float,
    z_sh: float,
    is_biplane: bool = False,
    gap: float = 0.0,
    gmp: int = 1,
) -> float:
    """Compute total aircraft height [m] matching propulsion, wing, and tail positions."""
    helc = 0.6858 if gmp == 1 else 0.508
    prop_top = helc + 0.02  # Matches tra_pos[2] + 0.5 * helc where tra_pos[2] = 0.5 * helc + 0.02
    top_wing_z = (z_asa + gap) if is_biplane else z_asa
    return float(max(prop_top, top_wing_z, z_sh))


def evaluate_constraints(
    *,
    ar_asa: float,
    ar_sh: float,
    cm_0: float,
    cm_a: float,
    me: float,
    h_total: float,
    b_asa: float,
    x_dec: float,
    mtow: float,
    pv: float,
) -> tuple[float, bool, list[str]]:
    """Evaluate inequality constraints, quadratic penalty, and feasibility flag."""
    g_vec = [
        MIN_AR_ASA - ar_asa,
        MIN_CM_0 - cm_0,
        cm_a - MAX_CM_A,
        MIN_ME - me,
        h_total - MAX_H_TOTAL,
        b_asa - MAX_B_ASA,
        MIN_AR_SH - ar_sh,
    ]
    penalty = float((1.0 / PENALTY_RP) * sum(max(0.0, g_i) ** 2 for g_i in g_vec))

    violated: list[str] = []
    if ar_asa < MIN_AR_ASA:
        violated.append("REQ-AEROD-001 (AR_ASA < 4.1)")
    if ar_sh < MIN_AR_SH:
        violated.append("REQ-AEROD-001 (AR_SH < 4.1)")
    if cm_0 < MIN_CM_0:
        violated.append("REQ-ESTC-015 (CM_0 < 0)")
    if cm_a >= MAX_CM_A:
        violated.append("REQ-ESTC-012 (CM_A >= 0)")
    if me < MIN_ME:
        violated.append("REQ-ESTC-012 (ME < 0.02)")
    if h_total > MAX_H_TOTAL:
        violated.append("REQ-SYS-005 (H_TOTAL > 0.9 m)")
    if b_asa > MAX_B_ASA:
        violated.append("REQ-SYS-001 (b_ASA > 4.0 m)")
    if x_dec > MAX_X_DEC:
        violated.append("REQ-ADES-002 (X_DEC > 55 m)")

    is_feasible = len(violated) == 0 and mtow > pv + MIN_PAYLOAD_KG
    return penalty, is_feasible, violated


def evaluate_constraints_df(df: pd.DataFrame) -> pd.Series:
    """Vectorized feasibility evaluation matching `evaluate_constraints` thresholds."""
    return (
        (df["mtow"] > df["pv"] + MIN_PAYLOAD_KG)
        & (df["ar_asa"] >= MIN_AR_ASA)
        & (df["ar_sh"] >= MIN_AR_SH)
        & (df["cm_0"] >= MIN_CM_0)
        & (df["cm_a"] < MAX_CM_A)
        & (df["me"] >= MIN_ME)
        & (df["h_total"] <= MAX_H_TOTAL)
        & (df["b_asa"] <= MAX_B_ASA)
        & (df["x_dec"] <= MAX_X_DEC)
    )
