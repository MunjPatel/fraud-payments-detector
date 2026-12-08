"""
Rules-based baseline (Stripe / Capital One style).

A transaction is flagged if it trips ANY rule:
  R1: amount > AMOUNT_THRESH
  R2: velocity_1h >= VEL_1H_THRESH
  R3: velocity_24h >= VEL_24H_THRESH AND amount > AMOUNT_LOW
  R4: geo_mismatch == 1 AND is_international == 1
  R5: mcc_risk == 2 AND amount > AMOUNT_LOW AND velocity_1h >= 1

Thresholds are hand-tuned to give ~15% alert rate on the synthetic data
(emulating a production ops budget).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

AMOUNT_THRESH = 500.0
AMOUNT_LOW    = 150.0
VEL_1H_THRESH = 3
VEL_24H_THRESH = 8


def score(df: pd.DataFrame) -> np.ndarray:
    """Return float risk score in [0,1] (sum of triggered rules / max_rules)."""
    r1 = (df["amount"] > AMOUNT_THRESH).astype(int)
    r2 = (df["velocity_1h"] >= VEL_1H_THRESH).astype(int)
    r3 = ((df["velocity_24h"] >= VEL_24H_THRESH) & (df["amount"] > AMOUNT_LOW)).astype(int)
    r4 = ((df["geo_mismatch"] == 1) & (df["is_international"] == 1)).astype(int)
    r5 = ((df["mcc_risk"] == 2) & (df["amount"] > AMOUNT_LOW) & (df["velocity_1h"] >= 1)).astype(int)

    n_rules = 5
    return (r1 + r2 + r3 + r4 + r5).values / n_rules


def predict(df: pd.DataFrame, threshold: float = 0.0) -> np.ndarray:
    """Flag transactions: 1 if any rule fires (threshold=0 means 1+ rules)."""
    return (score(df) > threshold).astype(int)
