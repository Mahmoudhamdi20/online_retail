"""
Stage 5 - customer segmentation with K-Means and Hierarchical (Ward) clustering.

Evidence used to choose the settings (all computed, nothing typed by hand):
  * elbow (inertia) and silhouette / Davies-Bouldin / Calinski-Harabasz for k = 2..10
  * linkage comparison (ward / average / complete) for the hierarchical model
  * stability (K-Means with different random seeds) and agreement between methods (ARI)
  * feature-set comparison: RFM vs extended features vs PCA

Cluster ids are re-numbered by customer value (0 = best customers), so a re-fit gives the same
meaning to the same id. The saved K-Means model + `cluster_map` is what the app uses to predict.
"""
import json
import os

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score,
                             davies_bouldin_score, silhouette_score)

from .feature_engineering import RFM_COLUMNS
from .rfm_analysis import segment_summary

RANDOM_STATE = 42
PALETTE = ["#2CA02C", "#4C78A8", "#F58518", "#E45756", "#72B7B2", "#B279A2", "#9D755D", "#BAB0AC", "#F2CF5B", "#FF9DA6"]


# ----------------------------------------------------------------------
# metrics
# ----------------------------------------------------------------------
def cluster_metrics(X, labels):
    """Internal quality measures (no ground truth exists: unsupervised)."""
    labels = np.asarray(labels)
    sizes = np.bincount(labels - labels.min())
    return {"clusters": int(len(sizes)),
            "silhouette": round(float(silhouette_score(X, labels)), 4),
            "davies_bouldin": round(float(davies_bouldin_score(X, labels)), 4),
            "calinski_harabasz": round(float(calinski_harabasz_score(X, labels)), 1),
            "min_cluster_%": round(float(sizes.min() / len(labels) * 100), 1)}


def evaluate_kmeans(X, k_values=range(2, 11), n_init=10, seed=RANDOM_STATE):
    rows = []
    for k in k_values:
        km = KMeans(n_clusters=k, n_init=n_init, random_state=seed).fit(X)
        m = cluster_metrics(X, km.labels_)
        rows.append({"k": k, "inertia": round(float(km.inertia_), 1), **{c: m[c] for c in
                     ("silhouette", "davies_bouldin", "calinski_harabasz", "min_cluster_%")}})
    return pd.DataFrame(rows)


def hierarchical_linkage(X, method="ward"):
    """Linkage matrix (built once; any k is then a cheap cut). Ward minimises within-cluster variance."""
    return linkage(np.asarray(X), method=method)


def hierarchical_labels(Z, k):
    """Cut the tree into k clusters; labels 0..k-1."""
    return fcluster(Z, t=k, criterion="maxclust") - 1


def evaluate_hierarchical(X, k_values=range(2, 11), methods=("ward", "average", "complete")):
    """Silhouette etc. for each linkage method and k. Returns (table, {method: Z})."""
    rows, Zs = [], {}
    for method in methods:
        Z = hierarchical_linkage(X, method)
        Zs[method] = Z
        for k in k_values:
            lab = hierarchical_labels(Z, k)
            if len(np.unique(lab)) < 2:
                continue
            m = cluster_metrics(X, lab)
            rows.append({"linkage": method, "k": k, **{c: m[c] for c in
                         ("silhouette", "davies_bouldin", "calinski_harabasz", "min_cluster_%")}})
    return pd.DataFrame(rows), Zs


def suggest_k(eval_df, k_min=3, k_max=8, min_cluster_pct=3.0):
    """
    Highest silhouette among k_min..k_max where the smallest cluster holds >= min_cluster_pct % of customers.
    k = 2 is excluded on purpose: it usually only splits 'good' from 'bad' customers, which is too coarse for
    marketing actions. Returns (k, explanation).
    """
    ok = eval_df[(eval_df["k"] >= k_min) & (eval_df["k"] <= k_max) & (eval_df["min_cluster_%"] >= min_cluster_pct)]
    if ok.empty:
        ok = eval_df[(eval_df["k"] >= k_min) & (eval_df["k"] <= k_max)]
        note = f" (no k kept every cluster >= {min_cluster_pct}% of customers; size rule ignored)"
    else:
        note = ""
    best = ok.loc[ok["silhouette"].idxmax()]
    return int(best["k"]), (f"k = {int(best['k'])}: highest silhouette ({best['silhouette']:.3f}) among k = {k_min}..{k_max} "
                            f"with every cluster >= {min_cluster_pct}% of customers{note}.")


# ----------------------------------------------------------------------
# stability and agreement
# ----------------------------------------------------------------------
def kmeans_stability(X, k, n_runs=10, seed=RANDOM_STATE):
    """Mean adjusted Rand index between single-start K-Means runs with different seeds (1 = identical every time)."""
    runs = [KMeans(n_clusters=k, n_init=1, random_state=seed + i).fit_predict(X) for i in range(n_runs)]
    aris = [adjusted_rand_score(runs[i], runs[j]) for i in range(n_runs) for j in range(i + 1, n_runs)]
    return {"mean_ARI": round(float(np.mean(aris)), 3), "min_ARI": round(float(np.min(aris)), 3), "runs": n_runs}


def agreement(labels_a, labels_b):
    return round(float(adjusted_rand_score(labels_a, labels_b)), 3)


# ----------------------------------------------------------------------
# feature-set comparison (A4: raw RFM vs extended vs PCA)
# ----------------------------------------------------------------------
def pca_transform(X, variance=0.95):
    """Smallest number of principal components that keeps >= `variance` of the information."""
    pca = PCA(n_components=variance, svd_solver="full", random_state=RANDOM_STATE).fit(X)
    return pca, pca.transform(X)


def compare_feature_sets(feature_sets, k, common_X, reference="RFM (3 features)"):
    """
    Cluster with K-Means in each feature space. Silhouette values from different spaces are not comparable,
    so every labelling is ALSO scored in one common space (scaled RFM) and compared with the reference labelling (ARI).
    """
    rows, labels = [], {}
    for name, X in feature_sets.items():
        km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(X)
        labels[name] = km.labels_
        own, common = cluster_metrics(X, km.labels_), cluster_metrics(common_X, km.labels_)
        rows.append({"feature_set": name, "dimensions": int(np.asarray(X).shape[1]),
                     "silhouette_own_space": own["silhouette"],
                     "silhouette_in_RFM_space": common["silhouette"],
                     "davies_bouldin_in_RFM_space": common["davies_bouldin"],
                     "min_cluster_%": own["min_cluster_%"]})
    out = pd.DataFrame(rows)
    ref = labels[reference]
    out["ARI_vs_" + reference.split(" ")[0]] = [agreement(ref, labels[n]) for n in out["feature_set"]]
    return out, labels


def compare_methods(X, labelings):
    """One table: baseline rules vs K-Means vs Hierarchical, all scored in the same (scaled RFM) space."""
    rows = []
    for name, lab in labelings.items():
        codes = pd.factorize(pd.Series(lab))[0]
        rows.append({"method": name, **cluster_metrics(X, codes)})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------
# cluster numbering, profiles, prediction
# ----------------------------------------------------------------------
def rank_clusters(X_rfm, labels):
    """
    Map raw cluster label -> rank by customer value (0 = best): value = -z(Recency) + z(Frequency) + z(Monetary)
    of the cluster centre in scaled RFM space.
    """
    X = pd.DataFrame(X_rfm, columns=RFM_COLUMNS).copy()
    X["c"] = np.asarray(labels)
    c = X.groupby("c")[RFM_COLUMNS].mean()
    value = -c["Recency"] + c["Frequency"] + c["Monetary"]
    order = value.sort_values(ascending=False).index
    return {int(raw): int(rank) for rank, raw in enumerate(order)}


def apply_map(labels, cluster_map):
    return np.array([cluster_map[int(x)] for x in labels])


def fit_final_kmeans(X_rfm, k):
    """Fit K-Means on scaled RFM; returns (model, cluster_map, ranked labels)."""
    km = KMeans(n_clusters=k, n_init=20, random_state=RANDOM_STATE).fit(X_rfm)
    cmap = rank_clusters(X_rfm, km.labels_)
    return km, cmap, apply_map(km.labels_, cmap)


def predict_cluster(model, preprocessor, values, cluster_map):
    """
    Assign NEW customers (dict or DataFrame with Recency, Frequency, Monetary) to a cluster.
    Same preprocessing as in training (saved log + scaler pipeline), then the saved K-Means.
    """
    if isinstance(values, dict):
        values = pd.DataFrame([values])
    scaled = pd.DataFrame(preprocessor.transform(values[RFM_COLUMNS]), columns=RFM_COLUMNS)
    return apply_map(model.predict(scaled), cluster_map)


def profile_clusters(features, labels, col="Cluster"):
    """Size, average RFM and revenue share per cluster, best customers first."""
    df = features.copy()
    df[col] = np.asarray(labels)
    s = segment_summary(df, segment_col=col, order=sorted(df[col].unique()))
    return s.rename(columns={"segment": col})


def centroid_table(X_rfm, labels):
    """Average scaled R, F, M per cluster (in standard deviations from the mean)."""
    X = pd.DataFrame(X_rfm, columns=RFM_COLUMNS).copy()
    X["Cluster"] = np.asarray(labels)
    return X.groupby("Cluster")[RFM_COLUMNS].mean().round(2)


# ----------------------------------------------------------------------
# charts
# ----------------------------------------------------------------------
def plot_elbow_silhouette(eval_df, chosen_k=None, title_prefix="K-Means"):
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Elbow: within-cluster variance (inertia)",
                                                        "Silhouette score (higher = better separated)"))
    fig.add_trace(go.Scatter(x=eval_df["k"], y=eval_df["inertia"], mode="lines+markers", marker_color="#4C78A8",
                             showlegend=False), row=1, col=1)
    fig.add_trace(go.Scatter(x=eval_df["k"], y=eval_df["silhouette"], mode="lines+markers", marker_color="#F58518",
                             showlegend=False), row=1, col=2)
    if chosen_k is not None:
        for col in (1, 2):
            fig.add_vline(x=chosen_k, line_dash="dash", line_color="#E45756", row=1, col=col)
    fig.update_xaxes(title_text="Number of clusters k", dtick=1)
    fig.update_yaxes(title_text="Inertia", row=1, col=1)
    fig.update_yaxes(title_text="Silhouette", row=1, col=2)
    fig.update_layout(title=f"{title_prefix}: choosing the number of clusters (dashed = chosen k)",
                      template="plotly_white", height=420)
    return fig


def plot_linkage_comparison(hier_eval):
    fig = go.Figure()
    for method, part in hier_eval.groupby("linkage"):
        fig.add_trace(go.Scatter(x=part["k"], y=part["silhouette"], mode="lines+markers", name=method))
    fig.update_layout(title="Hierarchical clustering: silhouette by linkage method and k", template="plotly_white",
                      xaxis_title="Number of clusters k", yaxis_title="Silhouette", height=400)
    fig.update_xaxes(dtick=1)
    return fig


def plot_dendrogram(Z, k=None, p=30):
    """Truncated dendrogram (last p merges). The dashed line is the cut that gives k clusters."""
    d = dendrogram(Z, truncate_mode="lastp", p=p, no_plot=True)
    fig = go.Figure()
    for xs, ys in zip(d["icoord"], d["dcoord"]):
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color="#4C78A8", width=1.5),
                                 hoverinfo="skip", showlegend=False))
    if k is not None and k >= 2:
        cut = (Z[-k, 2] + Z[-(k - 1), 2]) / 2
        fig.add_hline(y=cut, line_dash="dash", line_color="#E45756",
                      annotation_text=f"cut for k = {k}", annotation_position="top left")
    fig.update_xaxes(tickvals=list(range(5, 10 * len(d["ivl"]) + 5, 10)), ticktext=d["ivl"],
                     title_text="Customers merged in each branch (number in brackets)")
    fig.update_yaxes(title_text="Ward distance at which clusters merge")
    fig.update_layout(title=f"Dendrogram (last {p} merges)", template="plotly_white", height=460)
    return fig


def plot_cluster_scatter(X_rfm, labels, title="Customer clusters (PCA projection of scaled RFM)"):
    pca = PCA(n_components=2, random_state=RANDOM_STATE).fit(X_rfm)
    P = pca.transform(X_rfm)
    labels = np.asarray(labels)
    fig = go.Figure()
    for i, c in enumerate(sorted(np.unique(labels))):
        m = labels == c
        fig.add_trace(go.Scattergl(x=P[m, 0], y=P[m, 1], mode="markers", name=f"Cluster {c}",
                                   marker=dict(size=5, opacity=0.6, color=PALETTE[i % len(PALETTE)])))
    ev = pca.explained_variance_ratio_ * 100
    fig.update_layout(title=title, template="plotly_white", height=480,
                      xaxis_title=f"PC1 ({ev[0]:.0f}% of variance)", yaxis_title=f"PC2 ({ev[1]:.0f}% of variance)")
    return fig


def plot_centroid_heatmap(centroids, title="Cluster centres (scaled Recency, Frequency, Monetary)"):
    fig = go.Figure(go.Heatmap(z=centroids.values, x=list(centroids.columns),
                               y=[f"Cluster {i}" for i in centroids.index], colorscale="RdBu_r", zmid=0,
                               text=centroids.values, texttemplate="%{text:.2f}",
                               colorbar=dict(title="Std. dev.")))
    fig.update_yaxes(autorange="reversed")
    fig.update_layout(title=title, template="plotly_white", height=140 + 60 * len(centroids),
                      xaxis_title="Feature (scaled, 0 = average customer)", yaxis_title="Cluster")
    return fig


def plot_cluster_sizes(profile, title="Customers and revenue by cluster"):
    x = [f"Cluster {c}" for c in profile["Cluster"]]
    fig = go.Figure()
    fig.add_bar(x=x, y=profile["customers_%"], name="% of customers", marker_color="#4C78A8")
    fig.add_bar(x=x, y=profile["revenue_%"], name="% of revenue", marker_color="#F58518")
    fig.update_layout(title=title, barmode="group", template="plotly_white", height=420,
                      xaxis_title="Cluster", yaxis_title="Share (%)")
    return fig


# ----------------------------------------------------------------------
# business names and actions (result of the real run, k = 4)
# ----------------------------------------------------------------------
# Cluster ids are ranked by customer value (0 = best), so the same id keeps the same meaning after a re-fit.
# The names below were chosen from the real K-Means profile (section 7.5 of the notebook, Stage 5 review).
# `name_clusters` only applies them when the profile still has the same shape; otherwise it falls back to
# "Cluster i", so a different k or a changed dataset can never get a wrong business label silently.
CLUSTER_NAMES_K4 = {0: "VIP Champions", 1: "Recent Light Buyers", 2: "Slipping Regulars", 3: "Lost / Dormant"}
CLUSTER_ACTIONS_K4 = {
    0: "Protect: early access to new and seasonal ranges before the Q4 peak, a named contact, and an alert when a VIP stops ordering.",
    1: "Grow: encourage a second and third order with bundle offers built from the association rules and a reminder after the first purchase.",
    2: "Win back: personalised reminder featuring products they bought before, with a limited-time incentive; test it against a hold-out group.",
    3: "Low-cost reactivation only: seasonal e-mail campaign; keep out of paid campaigns and review the result after each campaign.",
}


def _matches_k4_pattern(profile):
    """True when the profile has the real-run shape: 4 clusters, cluster 0 = most revenue, recent clusters 0-1
    before the lapsed clusters 2-3, and cluster 3 the least recent."""
    p = profile.set_index("Cluster")
    if sorted(p.index) != [0, 1, 2, 3]:
        return False
    rec, rev = p["avg_Recency_days"], p["revenue_%"]
    return bool(rev.idxmax() == 0 and max(rec[0], rec[1]) < min(rec[2], rec[3]) and rec[3] >= rec[2])


def name_clusters(profile):
    """Table (Cluster, Segment, Action) for the dashboard. Business names only if the profile matches the
    real-run pattern; otherwise generic names and no action text."""
    clusters = sorted(profile["Cluster"].tolist())
    if _matches_k4_pattern(profile):
        names, actions = CLUSTER_NAMES_K4, CLUSTER_ACTIONS_K4
    else:
        names = {c: f"Cluster {c}" for c in clusters}
        actions = {c: "Review the cluster profile before choosing an action." for c in clusters}
    return pd.DataFrame({"Cluster": clusters, "Segment": [names[c] for c in clusters],
                         "Action": [actions[c] for c in clusters]})


# ----------------------------------------------------------------------
# save / load
# ----------------------------------------------------------------------
def save_segmentation(model, cluster_map, config_extra, tables, data_dir=os.path.join("data", "processed"),
                      model_dir="models"):
    """Save the K-Means model, its cluster map (inside rfm_config.json) and small result tables."""
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)
    joblib.dump(model, os.path.join(model_dir, "kmeans_rfm.joblib"))
    cfg_path = os.path.join(model_dir, "rfm_config.json")
    cfg = {}
    if os.path.exists(cfg_path):
        with open(cfg_path) as f:
            cfg = json.load(f)
    cfg["kmeans"] = {"cluster_map": {str(k): v for k, v in cluster_map.items()}, **config_extra}
    with open(cfg_path, "w") as f:
        json.dump(cfg, f, indent=2, default=str)
    for name, df in tables.items():
        df.to_csv(os.path.join(data_dir, f"{name}.csv"), index=False)


def load_segmentation(model_dir="models"):
    try:
        model = joblib.load(os.path.join(model_dir, "kmeans_rfm.joblib"))
        with open(os.path.join(model_dir, "rfm_config.json")) as f:
            cfg = json.load(f)
        cmap = {int(k): v for k, v in cfg["kmeans"]["cluster_map"].items()}
    except (FileNotFoundError, KeyError) as e:
        raise FileNotFoundError(f"{e}. Run notebook section 7 (Stage 5) first to create the model.") from e
    return model, cmap, cfg
