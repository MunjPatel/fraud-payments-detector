# 🎯 Fraud Detector — Interview Prep

> Concise Q&A for Stripe, Capital One, Brex, Plaid, Affirm, and similar fraud/risk science roles.

---

## 1. Why not just use accuracy?

Fraud datasets are severely imbalanced (~1-2% positive rate). With accuracy, a model that flags *nothing* scores 98-99%. We care about:
- **Precision@k**: among the alerts we actually review, how many are real fraud?
- **Recall@budget**: with a fixed analyst capacity (e.g. 5% of txns), how much fraud do we catch?
- **PR-AUC**: summarizes precision-recall tradeoff across all thresholds.

---

## 2. What threshold do you deploy?

Threshold choice is a **business decision**, not a modeling one. It depends on:
- Analyst capacity (how many alerts per day can ops handle?)
- Cost of a missed fraud vs false positive
- Regulatory requirements (some verticals require specific TPR)

We use a **cost-sensitive sweep** (FN_cost = 50× FP_cost) to find the threshold that minimizes expected operational cost per transaction.

---

## 3. Why LightGBM over XGBoost or deep learning?

| Criterion | LightGBM | XGBoost | Deep learning |
|-----------|----------|---------|---------------|
| Training speed | ✅ Fastest | ✅ Fast | ❌ Slow |
| Tabular data | ✅ Excellent | ✅ Excellent | ⚠️ Needs tuning |
| Interpretability | ✅ SHAP native | ✅ SHAP available | ❌ Hard |
| Deployment size | ✅ Small | ✅ Small | ❌ Large |
| Online learning | ⚠️ Needs refit | ⚠️ Needs refit | ✅ Easier |

For fraud on tabular data, LightGBM is the industry default.

---

## 4. How do you handle class imbalance?

Three approaches (can combine):
1. **`scale_pos_weight`** in LightGBM (we set ~50 for 1:50 imbalance) — fastest
2. **`class_weight='balanced'`** in Logistic Regression
3. **SMOTE / oversampling** — only for very severe imbalance; risk of overfitting
4. **Cost-sensitive learning** — directly minimize business cost (preferred in production)

We do NOT use oversampling in this project — it's not needed with LightGBM's built-in weighting.

---

## 5. What features matter most? (Interview-ready answer)

From SHAP analysis on this dataset:
1. **`merchant_risk`** — the strongest single predictor
2. **`amount_z_score`** — unusual spend vs historical average
3. **`velocity_1h`** — card testing / enumeration attacks
4. **`geo_mismatch`** — shipping ≠ billing country
5. **`mcc_risk`** — electronics, gambling, crypto are high-risk MCCs

---

## 6. How do you evaluate the rules baseline fairly?

The rules baseline generates a **score** (0–1 based on how many rules fire), not just a binary flag. This allows apples-to-apples comparison via ROC/PR curves. We also compute **FP reduction at the same recall** to quantify the ML uplift.

---

## 7. What is FP reduction and why does it matter?

If the rules baseline generates 1,000 FP at 80% recall, and LightGBM generates 350 FP at the same 80% recall, that's a **65% FP reduction**. This directly translates to:
- Fewer analyst-hours wasted on false alerts
- Less customer friction (fewer declined transactions)
- Lower operational cost

---

## 8. How would you deploy this in production?

```
Transaction event (Kafka)
   → Feature extraction (Redis cache for velocity)
   → LightGBM inference (<5ms p99)
   → Score written to Decision Service
   → If score > threshold → alert queue → ops review
   → Analyst decision → label store → retraining pipeline
```

Key considerations:
- **Model serving**: wrap in FastAPI or deploy via SageMaker/Vertex
- **Feature store**: pre-compute velocity features (avoid cold-start)
- **Model monitoring**: track PSI (population stability index) on score distribution
- **Champion-challenger**: A/B test new models with 5% traffic split
- **Feedback loop**: closed-loop retraining on analyst decisions

---

## 9. How do you handle concept drift?

Fraud patterns evolve constantly (new attack vectors, stolen card batches). Mitigations:
- **Scheduled retraining**: weekly or triggered by PSI alert
- **Sliding window training**: weight recent data more heavily
- **Online updates**: LightGBM supports `init_model` for warm-start
- **Monitoring**: watch PR-AUC on holdout, alert if drops >3% in 7 days

---

## 10. What's the difference between ROC-AUC and PR-AUC? When do you use each?

| Metric | Good for | Sensitive to |
|--------|----------|-------------|
| ROC-AUC | Model ranking overall | Class imbalance (overly optimistic) |
| PR-AUC | Imbalanced positives | Precision at high recall |

For fraud (<2% positive rate), **PR-AUC is the primary metric**. ROC-AUC can be misleading because a large negative class makes FPR look small even with many FPs.

---

## 11. System Design: Real-time vs batch scoring

| Approach | Latency | Use case |
|----------|---------|----------|
| Real-time (sync) | <10ms | Card-not-present, e-commerce |
| Near-real-time (async) | <1s | P2P transfers |
| Batch (hourly) | Minutes | ACH, check fraud |

This project simulates the **real-time** use case. Velocity features would be served from an in-memory store (Redis) with TTL-based windows.

---

## 12. Why precision@k over overall precision?

In production, ops teams have a **fixed daily alert capacity** (e.g. 500 reviews/day). We care about:
- What fraction of those 500 alerts are real fraud? → Precision@500
- How much total fraud did we catch? → Recall@500

Optimizing for overall precision would miss the operational constraint. Precision@k directly maps to analyst efficiency.
