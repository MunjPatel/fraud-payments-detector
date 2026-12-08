"""
Generate synthetic card-transaction data (~1-2 % fraud labels).

Features mimic what Stripe / Capital One risk teams engineer:
  amount, mcc_risk, velocity_1h, velocity_24h, merchant_risk,
  geo_mismatch, card_age_days, is_night, is_international,
  repeated_merchant, avg_amount_30d, amount_z_score
"""
from __future__ import annotations

import hashlib
import numpy as np
import pandas as pd
from pathlib import Path

# ---------------------------------------------------------------------------
# MCC (Merchant Category Code) risk buckets: 0=low, 1=medium, 2=high
# ---------------------------------------------------------------------------
_MCC_RISK_WEIGHTS = [0.5, 0.35, 0.15]  # low / med / high proportions


def _make_transactions(n: int, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    txn_ids = [hashlib.md5(f"{i}_{seed}".encode()).hexdigest()[:12] for i in range(n)]

    # ---- cardholder-level baselines (simulate a population of cards) --------
    n_cards = max(1, n // 20)
    card_id = rng.integers(0, n_cards, size=n)
    card_age_days = rng.uniform(10, 1800, size=n_cards)[card_id]  # 2 weeks – 5 years
    avg_amount_30d_card = rng.lognormal(mean=3.8, sigma=0.9, size=n_cards)[card_id]  # ~$44 median

    # ---- transaction-level raw features ------------------------------------
    amount_base = rng.lognormal(mean=3.8, sigma=0.9, size=n)
    mcc_risk = rng.choice([0, 1, 2], p=_MCC_RISK_WEIGHTS, size=n)
    merchant_risk = rng.beta(1.5, 8, size=n)           # mostly low, heavy right tail
    geo_mismatch = rng.binomial(1, 0.08, size=n)       # 8 % baseline
    is_international = rng.binomial(1, 0.12, size=n)
    is_night = rng.binomial(1, 0.22, size=n)           # 22 % night transactions
    repeated_merchant = rng.binomial(1, 0.6, size=n)

    # Simulate velocity — small # of txns per card per hour
    velocity_1h = rng.poisson(0.4, size=n)
    velocity_24h = velocity_1h + rng.poisson(2.5, size=n)

    amount_z_score = (amount_base - avg_amount_30d_card) / (avg_amount_30d_card + 1e-6)

    # ---- fraud label: logistic latent score --------------------------------
    # Fraud is more likely with: high amount_z_score, geo mismatch,
    # high velocity, high mcc/merchant risk, night flag, international
    logit = (
        -9.0                              # strong intercept to keep base rate ~1.5 %
        + 0.7  * np.clip(amount_z_score, -3, 4)
        + 0.8  * geo_mismatch
        + 0.5  * is_international
        + 0.6  * (mcc_risk == 2).astype(float)
        + 1.2  * np.log1p(velocity_1h)
        + 0.4  * np.log1p(velocity_24h)
        + 1.5  * merchant_risk
        + 0.4  * is_night
        - 0.3  * np.log1p(card_age_days / 365)
        + 0.5  * (1 - repeated_merchant)
        + rng.normal(0, 0.5, size=n)      # noise
    )
    prob_fraud = 1 / (1 + np.exp(-logit))
    is_fraud = (rng.uniform(size=n) < prob_fraud).astype(int)

    # Guarantee a small positive class so smoke tests / small n never collapse
    min_fraud = max(1, int(round(n * 0.005)))
    if is_fraud.sum() < min_fraud:
        need = min_fraud - int(is_fraud.sum())
        candidates = np.where(is_fraud == 0)[0]
        pick = candidates[np.argsort(-prob_fraud[candidates])[:need]]
        is_fraud[pick] = 1

    # Inflate fraud amounts by 1.5× on average to mimic real pattern
    amount = np.where(is_fraud, amount_base * rng.lognormal(0.4, 0.3, size=n), amount_base)

    df = pd.DataFrame({
        "txn_id":           txn_ids,
        "card_id":          card_id,
        "amount":           amount.round(2),
        "mcc_risk":         mcc_risk,
        "velocity_1h":      velocity_1h,
        "velocity_24h":     velocity_24h,
        "merchant_risk":    merchant_risk.round(4),
        "geo_mismatch":     geo_mismatch,
        "card_age_days":    card_age_days.round(0).astype(int),
        "is_night":         is_night,
        "is_international": is_international,
        "repeated_merchant":repeated_merchant,
        "avg_amount_30d":   avg_amount_30d_card.round(2),
        "amount_z_score":   amount_z_score.round(4),
        "is_fraud":         is_fraud,
    })
    return df


def generate(
    n_train: int = 80_000,
    n_test: int = 20_000,
    seed: int = 42,
    cache_dir: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (train_df, test_df); uses cache_dir if provided."""
    if cache_dir is not None:
        cache_dir = Path(cache_dir)
        train_path = cache_dir / "train.parquet"
        test_path  = cache_dir / "test.parquet"
        if train_path.exists() and test_path.exists():
            return pd.read_parquet(train_path), pd.read_parquet(test_path)

    train = _make_transactions(n_train, seed=seed)
    test  = _make_transactions(n_test,  seed=seed + 1)

    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        train.to_parquet(train_path, index=False)
        test.to_parquet(test_path,   index=False)

    return train, test
