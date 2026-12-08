"""
Streamlit dashboard — Card Fraud Detector
Run: streamlit run app/dashboard.py
"""

import sys
import json
from pathlib import Path

import pandas as pd
import numpy as np
import plotly.graph_objects as go
import streamlit as st

# --------------- path bootstrap (matches run_mvp.py convention) ----------
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))             # fraud project
sys.path.insert(0, str(ROOT))  # local shared/

from shared.plot_theme import apply_plotly_theme, COLORS   # noqa: E402

# -------------------------------------------------------------------------
OUTPUTS = ROOT / "outputs"

st.set_page_config(
    page_title="Fraud Detector Dashboard",
    page_icon="🛡️",
    layout="wide",
)

# --- custom CSS ---
st.markdown(f"""
<style>
    .block-container {{ background-color: {COLORS['bg']}; }}
    .metric-label {{ color: {COLORS['muted']} !important; }}
    .stMetric label {{ color: {COLORS['muted']} !important; }}
</style>
""", unsafe_allow_html=True)


# =========================================================================
# Load data
# =========================================================================
@st.cache_data
def load_meta():
    with open(OUTPUTS / "meta.json") as f:
        return json.load(f)


@st.cache_data
def load_csv(name):
    return pd.read_csv(OUTPUTS / name)


# Check if outputs exist
if not (OUTPUTS / "meta.json").exists():
    st.error("⚠️  Run `python scripts/run_mvp.py` first to generate outputs.")
    st.stop()

meta       = load_meta()
scores_df  = load_csv("scores_test.csv")
roc_df     = load_csv("roc_data.csv")
pr_df      = load_csv("pr_data.csv")
sweep_lgbm = load_csv("threshold_sweep_lgbm.csv")
sweep_lr   = load_csv("threshold_sweep_lr.csv")
imp_lgbm   = load_csv("feature_importance_lgbm.csv")
imp_lr     = load_csv("feature_importance_lr.csv")

# =========================================================================
# Header
# =========================================================================
st.title("🛡️ Card Fraud Detector — OPS Dashboard")
st.caption(f"Project: `{meta['project']}` v{meta['version']}  |  "
           f"Test set: {meta['data']['n_test']:,} txns  |  "
           f"Fraud rate: {meta['data']['test_fraud_pct']:.2f}%")

# =========================================================================
# KPI Row
# =========================================================================
def _m(key, sub="lgbm"):
    return meta["models"][sub].get(key, "—")

st.markdown("---")
c1, c2, c3, c4, c5, c6 = st.columns(6)
c1.metric("ROC-AUC (LGBM)",       f"{_m('roc_auc'):.4f}",
          f"{_m('roc_auc') - _m('roc_auc', 'rules_baseline'):.4f} vs rules")
c2.metric("PR-AUC (LGBM)",        f"{_m('pr_auc'):.4f}",
          f"{_m('pr_auc')  - _m('pr_auc',  'rules_baseline'):.4f} vs rules")
c3.metric("Precision@100",        f"{_m('precision_100'):.1%}")
c4.metric("Precision@500",        f"{_m('precision_500'):.1%}")
c5.metric("Recall@5% budget",     f"{_m('recall_budget_5pct'):.1%}")
c6.metric("FP Reduction @ 80%R",  f"{_m('fp_reduction_pct')}%")

st.markdown("---")

# =========================================================================
# ROC Curve
# =========================================================================
col_roc, col_pr = st.columns(2)

with col_roc:
    st.subheader("ROC Curve")
    fig_roc = go.Figure()
    color_map = {"baseline": COLORS["warn"], "lgbm": COLORS["accent"], "lr": COLORS["accent2"]}
    for model in roc_df["model"].unique():
        sub = roc_df[roc_df["model"] == model]
        auc = _m("roc_auc", model if model != "baseline" else "rules_baseline")
        fig_roc.add_trace(go.Scatter(
            x=sub["fpr"], y=sub["tpr"],
            mode="lines", name=f"{model} (AUC={auc})",
            line=dict(color=color_map.get(model, "#fff"), width=2),
        ))
    fig_roc.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1], mode="lines",
        line=dict(dash="dot", color=COLORS["muted"]), showlegend=False,
    ))
    fig_roc.update_layout(
        xaxis_title="FPR", yaxis_title="TPR",
        xaxis=dict(range=[0, 1]), yaxis=dict(range=[0, 1]),
    )
    apply_plotly_theme(fig_roc)
    st.plotly_chart(fig_roc, use_container_width=True)

with col_pr:
    st.subheader("Precision-Recall Curve")
    fig_pr = go.Figure()
    for model in pr_df["model"].unique():
        sub = pr_df[pr_df["model"] == model]
        auc = _m("pr_auc", model if model != "baseline" else "rules_baseline")
        fig_pr.add_trace(go.Scatter(
            x=sub["recall"], y=sub["precision"],
            mode="lines", name=f"{model} (AP={auc})",
            line=dict(color=color_map.get(model, "#fff"), width=2),
        ))
    fig_pr.update_layout(xaxis_title="Recall", yaxis_title="Precision")
    apply_plotly_theme(fig_pr)
    st.plotly_chart(fig_pr, use_container_width=True)

# =========================================================================
# Threshold sweep
# =========================================================================
st.subheader("Cost-Sensitive Threshold Sweep (LightGBM)")
fig_sweep = go.Figure()
fig_sweep.add_trace(go.Scatter(
    x=sweep_lgbm["threshold"], y=sweep_lgbm["precision"],
    mode="lines", name="Precision", line=dict(color=COLORS["accent"], width=2),
))
fig_sweep.add_trace(go.Scatter(
    x=sweep_lgbm["threshold"], y=sweep_lgbm["recall"],
    mode="lines", name="Recall", line=dict(color=COLORS["good"], width=2),
))
fig_sweep.add_trace(go.Scatter(
    x=sweep_lgbm["threshold"], y=sweep_lgbm["f1"],
    mode="lines", name="F1", line=dict(color=COLORS["accent2"], width=2),
))
opt_t = _m("optimal_threshold")
fig_sweep.add_vline(x=opt_t, line_dash="dot", line_color=COLORS["warn"],
                    annotation_text=f"Optimal τ={opt_t}", annotation_font_color=COLORS["warn"])
fig_sweep.update_layout(xaxis_title="Decision Threshold", yaxis_title="Score",
                        yaxis=dict(range=[0, 1]))
apply_plotly_theme(fig_sweep)
st.plotly_chart(fig_sweep, use_container_width=True)

# =========================================================================
# Feature Importance
# =========================================================================
col_imp1, col_imp2 = st.columns(2)

def _imp_bar(imp_df, value_col, title, color):
    top = imp_df.head(12).sort_values(value_col)
    fig = go.Figure(go.Bar(
        y=top["feature"], x=top[value_col],
        orientation="h", marker_color=color,
    ))
    fig.update_layout(title=title, xaxis_title="Importance")
    apply_plotly_theme(fig)
    return fig

with col_imp1:
    st.plotly_chart(
        _imp_bar(imp_lgbm, "mean_abs_shap", "LightGBM — mean |SHAP|", COLORS["accent"]),
        use_container_width=True,
    )

with col_imp2:
    st.plotly_chart(
        _imp_bar(imp_lr, "importance", "LogReg — Permutation Importance", COLORS["accent2"]),
        use_container_width=True,
    )

# =========================================================================
# Score distribution
# =========================================================================
st.subheader("Score Distribution (LightGBM) — Test Set")
legit  = scores_df[scores_df["is_fraud"] == 0]["score_lgbm"]
fraud  = scores_df[scores_df["is_fraud"] == 1]["score_lgbm"]

fig_hist = go.Figure()
fig_hist.add_trace(go.Histogram(
    x=legit, nbinsx=80, name="Legit",
    marker_color=COLORS["accent2"], opacity=0.6,
))
fig_hist.add_trace(go.Histogram(
    x=fraud, nbinsx=80, name="Fraud",
    marker_color=COLORS["danger"], opacity=0.8,
))
fig_hist.update_layout(barmode="overlay", xaxis_title="Fraud Score", yaxis_title="Count")
apply_plotly_theme(fig_hist)
st.plotly_chart(fig_hist, use_container_width=True)

# =========================================================================
# Full metrics table
# =========================================================================
st.subheader("Full Model Comparison")
rows = []
for key, m_data in meta["models"].items():
    rows.append({
        "Model":           m_data.get("model_name", key),
        "ROC-AUC":         m_data.get("roc_auc"),
        "PR-AUC":          m_data.get("pr_auc"),
        "Prec@100":        m_data.get("precision_100"),
        "Prec@500":        m_data.get("precision_500"),
        "Rec@100":         m_data.get("recall_100"),
        "Rec@5%bgt":       m_data.get("recall_budget_5pct"),
        "FP Red %":        m_data.get("fp_reduction_pct", "—"),
        "Opt threshold":   m_data.get("optimal_threshold"),
    })
st.dataframe(pd.DataFrame(rows), use_container_width=True)
