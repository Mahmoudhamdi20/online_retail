"""
Stage 4 - rule-based RFM segmentation (the BASELINE for the K-Means / Hierarchical comparison).

Each customer gets a score from 1 (worst) to 5 (best) for Recency, Frequency and Monetary.
Score boundaries are the 20/40/60/80 % quantiles of the TRAINING customers. They are saved,
so a new customer is scored with exactly the same boundaries (inference = training).
Segments come from simple, readable rules on the R and F scores.
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .feature_engineering import RFM_COLUMNS

QUANTILES = (0.2, 0.4, 0.6, 0.8)
SEGMENT_ORDER = ["Champions", "Loyal Customers", "New / Promising",
                 "Need Attention", "At Risk", "Hibernating"]
SEGMENT_RULES = {
    "Champions":       "R score >= 4 and F score >= 4",
    "Loyal Customers": "R score >= 3 and F score >= 3 (and not a Champion)",
    "New / Promising": "R score >= 4 and F score <= 2: bought recently but not often yet",
    "Need Attention":  "R score = 3 and F score <= 2: average recency, few orders",
    "At Risk":         "R score <= 2 and F score >= 3: used to buy often, now silent",
    "Hibernating":     "R score <= 2 and F score <= 2: long silent, few orders",
}
SEGMENT_COLORS = {"Champions": "#2CA02C", "Loyal Customers": "#4C78A8", "New / Promising": "#72B7B2",
                  "Need Attention": "#F2CF5B", "At Risk": "#F58518", "Hibernating": "#E45756"}


# ----------------------------------------------------------------------
# scoring
# ----------------------------------------------------------------------
def compute_score_edges(features):
    """20/40/60/80 % quantiles of Recency, Frequency and Monetary (saved with the model)."""
    return {c: [float(features[c].quantile(q)) for q in QUANTILES] for c in RFM_COLUMNS}


def _score(values, edges, higher_is_better):
    """1..5. Counting edges that the value exceeds handles ties (many customers have F = 1)."""
    exceeded = np.zeros(len(values), dtype=int)
    v = np.asarray(values, dtype=float)
    for e in edges:
        exceeded += (v > e)
    return (1 + exceeded) if higher_is_better else (5 - exceeded)


def assign_segment(r_score, f_score):
    """Rule-based segment from the R and F scores (covers every combination 1..5 x 1..5)."""
    if r_score >= 4 and f_score >= 4: return "Champions"
    if r_score >= 3 and f_score >= 3: return "Loyal Customers"
    if r_score >= 4 and f_score <= 2: return "New / Promising"
    if r_score <= 2 and f_score >= 3: return "At Risk"
    if r_score <= 2 and f_score <= 2: return "Hibernating"
    return "Need Attention"        # R = 3 and F <= 2


def score_rfm(features, edges):
    """Add R/F/M scores, the combined score (3-15) and the baseline segment."""
    out = features.copy()
    out["R_Score"] = _score(out["Recency"], edges["Recency"], higher_is_better=False)
    out["F_Score"] = _score(out["Frequency"], edges["Frequency"], higher_is_better=True)
    out["M_Score"] = _score(out["Monetary"], edges["Monetary"], higher_is_better=True)
    out["RFM_Score"] = out["R_Score"] + out["F_Score"] + out["M_Score"]
    out["Baseline_Segment"] = [assign_segment(r, f) for r, f in zip(out["R_Score"], out["F_Score"])]
    return out


def segment_summary(scored, segment_col="Baseline_Segment", order=None):
    """Size, average RFM and revenue share of every segment."""
    total_rev = scored["Monetary"].sum()
    g = scored.groupby(segment_col)
    s = pd.DataFrame({
        "customers": g.size(),
        "customers_%": (g.size() / len(scored) * 100).round(1),
        "avg_Recency_days": g["Recency"].mean().round(1),
        "avg_Frequency": g["Frequency"].mean().round(1),
        "avg_Monetary": g["Monetary"].mean().round(0),
        "revenue_%": (g["Monetary"].sum() / total_rev * 100).round(1),
    })
    order = order or SEGMENT_ORDER
    s = s.reindex([o for o in order if o in s.index] + [i for i in s.index if i not in order])
    return s.reset_index().rename(columns={segment_col: "segment"})


def segment_rules_table():
    return pd.DataFrame({"segment": list(SEGMENT_RULES), "rule": list(SEGMENT_RULES.values())})


# ----------------------------------------------------------------------
# charts
# ----------------------------------------------------------------------
def plot_rfm_distributions(features):
    """Raw vs log1p histograms: shows why the log transform is needed before clustering."""
    fig = make_subplots(rows=2, cols=3, vertical_spacing=0.18,
                        subplot_titles=[f"{c} (raw)" for c in RFM_COLUMNS] +
                                       [f"{c} (log1p)" for c in RFM_COLUMNS])
    colors = ["#4C78A8", "#F58518", "#54A24B"]
    for j, c in enumerate(RFM_COLUMNS, start=1):
        fig.add_trace(go.Histogram(x=features[c], nbinsx=40, marker_color=colors[j - 1],
                                   showlegend=False), row=1, col=j)
        fig.add_trace(go.Histogram(x=np.log1p(features[c]), nbinsx=40, marker_color=colors[j - 1],
                                   showlegend=False), row=2, col=j)
        fig.update_xaxes(title_text={"Recency": "Days since last purchase", "Frequency": "Number of orders",
                                     "Monetary": "Total spend (£)"}[c], row=1, col=j)
        fig.update_xaxes(title_text=f"log(1 + {c})", row=2, col=j)
        fig.update_yaxes(title_text="Customers", row=1, col=j)
        fig.update_yaxes(title_text="Customers", row=2, col=j)
    fig.update_layout(title="RFM distributions before and after the log transform", height=620,
                      template="plotly_white", bargap=0.05)
    return fig


def plot_segment_sizes(summary, title="Customers and revenue by segment (baseline rules)"):
    seg = summary["segment"]
    fig = go.Figure()
    fig.add_bar(x=seg, y=summary["customers_%"], name="% of customers", marker_color="#4C78A8")
    fig.add_bar(x=seg, y=summary["revenue_%"], name="% of revenue", marker_color="#F58518")
    fig.update_layout(title=title, barmode="group", template="plotly_white", height=430,
                      xaxis_title="Segment", yaxis_title="Share (%)")
    return fig


def plot_rfm_scatter(scored, x="Frequency", y="Monetary", color="Baseline_Segment"):
    fig = go.Figure()
    for name, part in scored.groupby(color):
        fig.add_trace(go.Scattergl(x=part[x], y=part[y], mode="markers", name=name,
                                   marker=dict(size=5, opacity=0.6, color=SEGMENT_COLORS.get(name)),
                                   hovertemplate=f"{name}<br>{x}: %{{x}}<br>{y}: %{{y:,.0f}}<extra></extra>"))
    fig.update_xaxes(type="log", title=f"{x} (log scale)")
    fig.update_yaxes(type="log", title=f"{y} (log scale)")
    fig.update_layout(title=f"{y} vs {x} by baseline segment", template="plotly_white", height=480)
    return fig
