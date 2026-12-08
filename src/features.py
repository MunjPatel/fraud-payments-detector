"""
Feature engineering helpers.

All transforms are deterministic (no fit-state required for the
simple numeric/binary features here); only the StandardScaler for LR
needs to be fitted on training data.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

FEATURE_COLS = [
    "amount",
    "log_amount",
    "mcc_risk",
    "velocity_1h",
    "velocity_24h",
    "log_velocity_1h",
    "log_velocity_24h",
    "merchant_risk",
    "geo_mismatch",
    "card_age_days",
    "log_card_age",
    "is_night",
    "is_international",
    "repeated_merchant",
    "avg_amount_30d",
    "amount_z_score",
    "amount_z_score_clipped",
    "v1h_x_mcc",          # interaction
    "geo_x_intl",         # interaction
]


def engineer(df: pd.DataFrame) -> pd.DataFrame:
    """Add derived features; returns new df (does not mutate)."""
    df = df.copy()
    df["log_amount"]          = np.log1p(df["amount"])
    df["log_velocity_1h"]     = np.log1p(df["velocity_1h"])
    df["log_velocity_24h"]    = np.log1p(df["velocity_24h"])
    df["log_card_age"]        = np.log1p(df["card_age_days"])
    df["amount_z_score_clipped"] = df["amount_z_score"].clip(-3, 6)
    df["v1h_x_mcc"]           = df["velocity_1h"] * df["mcc_risk"]
    df["geo_x_intl"]          = df["geo_mismatch"] * df["is_international"]
    return df


def get_X(df: pd.DataFrame) -> pd.DataFrame:
    df = engineer(df)
    return df[FEATURE_COLS]


def get_y(df: pd.DataFrame) -> pd.Series:
    return df["is_fraud"]


class FeaturePipeline:
    """Fit-transform wrapper; call fit() on train, transform() elsewhere."""

    def __init__(self):
        self.scaler = StandardScaler()

    def fit_transform(self, df: pd.DataFrame) -> np.ndarray:
        X = get_X(df)
        return self.scaler.fit_transform(X)

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        X = get_X(df)
        return self.scaler.transform(X)
