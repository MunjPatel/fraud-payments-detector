"""
Train and persist Logistic Regression + LightGBM fraud models.
Both are exposed through a common interface: .fit(X, y) / .predict_proba(X).
"""
from __future__ import annotations

import pickle
from pathlib import Path
from typing import Literal

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.utils.class_weight import compute_sample_weight

from .features import FeaturePipeline, get_X, get_y, FEATURE_COLS

ModelKind = Literal["lr", "lgbm"]


# ---------------------------------------------------------------------------
# Shared scorer interface
# ---------------------------------------------------------------------------
class FraudModel:
    """Thin wrapper so both backends expose the same API."""

    def __init__(self, kind: ModelKind = "lgbm"):
        self.kind = kind
        self.pipeline = FeaturePipeline()
        if kind == "lr":
            self.clf = LogisticRegression(
                C=0.5,
                max_iter=500,
                class_weight="balanced",
                solver="lbfgs",
                n_jobs=-1,
            )
        else:
            self.clf = lgb.LGBMClassifier(
                n_estimators=400,
                learning_rate=0.05,
                num_leaves=63,
                min_child_samples=50,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_alpha=0.1,
                reg_lambda=1.0,
                scale_pos_weight=50,   # rough 1:50 neg:pos ratio
                n_jobs=-1,
                random_state=42,
                verbose=-1,
            )

    # ------------------------------------------------------------------
    def fit(self, train_df: pd.DataFrame) -> "FraudModel":
        y = get_y(train_df)
        if self.kind == "lr":
            X_scaled = self.pipeline.fit_transform(train_df)
            self.clf.fit(X_scaled, y)
        else:
            X_raw = get_X(train_df)        # keep as DataFrame for feature names
            # For LightGBM, fit the scaler but use raw features
            self.pipeline.fit_transform(train_df)   # fits scaler (unused by lgbm)
            w = compute_sample_weight("balanced", y)
            self.clf.fit(X_raw, y, sample_weight=w)
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        """Return fraud probability (class=1) for each row."""
        if self.kind == "lr":
            X = self.pipeline.transform(df)
        else:
            X = get_X(df)   # keep as DataFrame for consistent feature names
        return self.clf.predict_proba(X)[:, 1]

    # ------------------------------------------------------------------
    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path: Path) -> "FraudModel":
        with open(Path(path), "rb") as f:
            return pickle.load(f)

    # Expose feature names for SHAP
    @property
    def feature_names(self):
        return FEATURE_COLS
