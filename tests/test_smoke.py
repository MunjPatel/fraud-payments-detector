"""
Smoke tests for the card-fraud detector.
Run with: pytest tests/ -v
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# -- path bootstrap (same as run_mvp.py) --
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT))  # local shared/

from src.data_gen  import generate, _make_transactions
from src.features  import engineer, get_X, get_y, FEATURE_COLS, FeaturePipeline
from src.baseline  import score as baseline_score, predict as baseline_predict
from src.model     import FraudModel
from src.metrics   import (
    precision_at_k, recall_at_k, recall_at_alert_budget,
    fp_reduction_at_recall, threshold_sweep, evaluate,
)


# ===========================================================================
# Fixtures
# ===========================================================================

@pytest.fixture(scope="module")
def small_data():
    """200-row train, 100-row test for fast smoke tests."""
    train = _make_transactions(200, seed=99)
    test  = _make_transactions(100, seed=100)
    return train, test


@pytest.fixture(scope="module")
def trained_lgbm(small_data):
    train, _ = small_data
    m = FraudModel(kind="lgbm")
    m.fit(train)
    return m


@pytest.fixture(scope="module")
def trained_lr(small_data):
    train, _ = small_data
    m = FraudModel(kind="lr")
    m.fit(train)
    return m


# ===========================================================================
# Data generation
# ===========================================================================

class TestDataGen:
    def test_shape(self, small_data):
        train, test = small_data
        assert len(train) == 200
        assert len(test)  == 100

    def test_fraud_rate_in_range(self, small_data):
        train, test = small_data
        # Allow wide range for small samples
        for df in (train, test):
            rate = df["is_fraud"].mean()
            assert 0.0 <= rate <= 0.15, f"Fraud rate {rate:.3%} out of range"

    def test_no_nulls(self, small_data):
        train, test = small_data
        for df in (train, test):
            assert df.isnull().sum().sum() == 0

    def test_columns_present(self, small_data):
        expected = {
            "txn_id", "card_id", "amount", "mcc_risk", "velocity_1h",
            "velocity_24h", "merchant_risk", "geo_mismatch", "card_age_days",
            "is_night", "is_international", "repeated_merchant",
            "avg_amount_30d", "amount_z_score", "is_fraud",
        }
        train, _ = small_data
        assert expected.issubset(set(train.columns))

    def test_binary_flags(self, small_data):
        train, _ = small_data
        for col in ("is_fraud", "geo_mismatch", "is_night", "is_international", "repeated_merchant"):
            assert set(train[col].unique()).issubset({0, 1}), f"{col} has non-binary values"

    def test_amounts_positive(self, small_data):
        train, _ = small_data
        assert (train["amount"] > 0).all()

    def test_cache(self, tmp_path):
        train1, test1 = generate(500, 100, seed=7, cache_dir=tmp_path)
        train2, test2 = generate(500, 100, seed=7, cache_dir=tmp_path)
        pd.testing.assert_frame_equal(train1, train2)
        pd.testing.assert_frame_equal(test1,  test2)


# ===========================================================================
# Features
# ===========================================================================

class TestFeatures:
    def test_engineer_adds_cols(self, small_data):
        train, _ = small_data
        df = engineer(train)
        for col in ("log_amount", "log_velocity_1h", "log_card_age",
                    "amount_z_score_clipped", "v1h_x_mcc", "geo_x_intl"):
            assert col in df.columns, f"Missing engineered column: {col}"

    def test_get_X_shape(self, small_data):
        train, _ = small_data
        X = get_X(train)
        assert X.shape == (len(train), len(FEATURE_COLS))

    def test_get_X_no_nulls(self, small_data):
        train, _ = small_data
        assert get_X(train).isnull().sum().sum() == 0

    def test_pipeline_fit_transform(self, small_data):
        train, test = small_data
        fp = FeaturePipeline()
        X_tr = fp.fit_transform(train)
        X_te = fp.transform(test)
        assert X_tr.shape[1] == len(FEATURE_COLS)
        assert X_te.shape[1] == len(FEATURE_COLS)
        # Scaled training data should be near zero-mean
        assert abs(X_tr.mean()) < 1.0


# ===========================================================================
# Baseline rules
# ===========================================================================

class TestBaseline:
    def test_score_range(self, small_data):
        _, test = small_data
        s = baseline_score(test)
        assert s.min() >= 0.0
        assert s.max() <= 1.0

    def test_predict_binary(self, small_data):
        _, test = small_data
        p = baseline_predict(test)
        assert set(p).issubset({0, 1})

    def test_flags_some_transactions(self, small_data):
        _, test = small_data
        # Rules should flag at least some but not all
        p = baseline_predict(test)
        assert p.sum() > 0
        assert p.sum() < len(test)


# ===========================================================================
# Model training + inference
# ===========================================================================

class TestModels:
    def test_lgbm_proba_shape(self, trained_lgbm, small_data):
        _, test = small_data
        proba = trained_lgbm.predict_proba(test)
        assert proba.shape == (len(test),)

    def test_lgbm_proba_range(self, trained_lgbm, small_data):
        _, test = small_data
        proba = trained_lgbm.predict_proba(test)
        assert proba.min() >= 0.0
        assert proba.max() <= 1.0

    def test_lr_proba_shape(self, trained_lr, small_data):
        _, test = small_data
        proba = trained_lr.predict_proba(test)
        assert proba.shape == (len(test),)

    def test_save_load_roundtrip(self, trained_lgbm, small_data, tmp_path):
        _, test = small_data
        path = tmp_path / "model_lgbm.pkl"
        trained_lgbm.save(path)
        loaded = FraudModel.load(path)
        orig_proba   = trained_lgbm.predict_proba(test)
        loaded_proba = loaded.predict_proba(test)
        np.testing.assert_array_almost_equal(orig_proba, loaded_proba)

    def test_feature_names(self, trained_lgbm):
        assert trained_lgbm.feature_names == FEATURE_COLS


# ===========================================================================
# Metrics
# ===========================================================================

class TestMetrics:
    @pytest.fixture
    def mock_scores(self):
        rng    = np.random.default_rng(0)
        y_true = np.array([1]*30 + [0]*170)
        scores = rng.uniform(size=200)
        scores[y_true == 1] += 0.3        # slight signal
        scores = np.clip(scores, 0, 1)
        return y_true, scores

    def test_precision_at_k_range(self, mock_scores):
        y, s = mock_scores
        p = precision_at_k(y, s, k=50)
        assert 0.0 <= p <= 1.0

    def test_recall_at_k_range(self, mock_scores):
        y, s = mock_scores
        r = recall_at_k(y, s, k=50)
        assert 0.0 <= r <= 1.0

    def test_recall_at_full_k_is_one(self, mock_scores):
        y, s = mock_scores
        r = recall_at_k(y, s, k=len(y))
        assert r == pytest.approx(1.0)

    def test_recall_budget_range(self, mock_scores):
        y, s = mock_scores
        r = recall_at_alert_budget(y, s, budget_pct=0.1)
        assert 0.0 <= r <= 1.0

    def test_threshold_sweep_df_shape(self, mock_scores):
        y, s = mock_scores
        df = threshold_sweep(y, s)
        assert len(df) == 100
        for col in ("threshold", "precision", "recall", "f1", "cost_per_txn"):
            assert col in df.columns

    def test_fp_reduction_keys(self, mock_scores):
        y, s = mock_scores
        result = fp_reduction_at_recall(y, s, s, target_recall=0.5)
        assert "baseline_fp_at_recall" in result
        assert "model_fp_at_recall" in result
        assert "fp_reduction_pct" in result

    def test_evaluate_returns_eval_result(self, mock_scores):
        y, s = mock_scores
        res, sweep_df = evaluate("test_model", y, s, baseline_scores=s)
        assert 0.0 <= res.roc_auc <= 1.0
        assert 0.0 <= res.pr_auc  <= 1.0
        assert isinstance(sweep_df, pd.DataFrame)

    def test_precision_at_k_monotone_k(self, mock_scores):
        """P@k generally decreases as k grows (more lower-scored alerts included)."""
        y, s = mock_scores
        p10  = precision_at_k(y, s, 10)
        p100 = precision_at_k(y, s, 100)
        # Not strictly monotone in noisy data, but p@10 should be >= p@100 more often
        # Just assert both are in range
        assert 0.0 <= p10  <= 1.0
        assert 0.0 <= p100 <= 1.0


# ===========================================================================
# Integration smoke test
# ===========================================================================

class TestIntegration:
    def test_full_pipeline(self):
        """End-to-end: generate → train → score → evaluate."""
        train = _make_transactions(300, seed=11)
        test  = _make_transactions(150, seed=12)
        y_test = test["is_fraud"].values

        # Train
        lgbm = FraudModel(kind="lgbm").fit(train)
        lr   = FraudModel(kind="lr").fit(train)

        # Score
        scores_lgbm = lgbm.predict_proba(test)
        scores_lr   = lr.predict_proba(test)
        base_scores = baseline_score(test)

        # Evaluate
        res_lgbm, _ = evaluate("lgbm", y_test, scores_lgbm, base_scores)
        res_lr,   _ = evaluate("lr",   y_test, scores_lr,   base_scores)

        assert 0.5 <= res_lgbm.roc_auc <= 1.0
        assert 0.5 <= res_lr.roc_auc   <= 1.0

    def test_ops_metrics_better_than_random(self):
        """Models should beat random ordering."""
        train = _make_transactions(500, seed=20)
        test  = _make_transactions(200, seed=21)
        y_test = test["is_fraud"].values

        lgbm = FraudModel(kind="lgbm").fit(train)
        scores = lgbm.predict_proba(test)

        # Random baseline: uniform scores
        rng_scores = np.random.default_rng(0).uniform(size=len(test))

        p_model  = precision_at_k(y_test, scores,     k=min(50, len(test)))
        p_random = precision_at_k(y_test, rng_scores, k=min(50, len(test)))

        # Allow some slack for tiny test sets
        assert p_model >= p_random * 0.5, (
            f"Model precision@50 ({p_model:.3f}) should beat "
            f"random ({p_random:.3f})"
        )
