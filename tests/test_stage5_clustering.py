"""
Stage 5 tests. The data are SYNTHETIC customers drawn from 3 known groups (champions / average / lapsed),
so the right answer is known (k = 3). No project result is taken from them.
Run:  python tests/test_stage5_clustering.py
"""
import os, sys, tempfile
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.feature_engineering import fit_preprocessor, apply_preprocessor, RFM_COLUMNS, EXTENDED_COLUMNS
from src.customer_segmentation import *
from src import customer_segmentation as cs

def make_customers(seed=0, sizes=(300, 900, 600)):
    rng = np.random.default_rng(seed)
    centers = [(15, 30, 15000), (90, 5, 1500), (400, 1.5, 300)]      # Recency days, orders, spend
    rows, truth = [], []
    for g, (n, (r, f, m)) in enumerate(zip(sizes, centers)):
        R = np.round(rng.lognormal(np.log(r), .3, n)) + 1
        F = np.maximum(1, np.round(rng.lognormal(np.log(f), .3, n)))
        M = np.round(rng.lognormal(np.log(m), .3, n), 2)
        rows.append(pd.DataFrame({"Recency": R, "Frequency": F, "Monetary": M}))
        truth += [g] * n
    df = pd.concat(rows, ignore_index=True)
    df.insert(0, "CustomerID", np.arange(len(df)))
    df["AvgOrderValue"] = (df["Monetary"] / df["Frequency"]).round(2)
    df["UniqueProducts"] = np.maximum(1, (df["Frequency"] * 8 + rng.normal(0, 5, len(df))).round())
    df["ActiveSpanDays"] = np.maximum(0, 700 - df["Recency"] + rng.normal(0, 20, len(df))).round()
    df["Country"] = "UK"
    return df, np.array(truth)

def setup():
    df, truth = make_customers()
    pipe, X = fit_preprocessor(df, RFM_COLUMNS)
    return df, truth, pipe, X

def test_kmeans_evaluation_finds_k3():
    df, truth, pipe, X = setup()
    ev = evaluate_kmeans(X, range(2, 8), n_init=5)
    assert list(ev["k"]) == list(range(2, 8))
    assert ev["inertia"].is_monotonic_decreasing
    assert ev.loc[ev["silhouette"].idxmax(), "k"] in (2, 3)
    k, why = suggest_k(ev, k_min=3)
    assert k == 3 and "silhouette" in why

def test_suggest_k_respects_min_cluster_size_and_range():
    ev = pd.DataFrame({"k": [2, 3, 4, 5], "silhouette": [.9, .5, .6, .8], "min_cluster_%": [40, 20, 20, 1.0]})
    assert suggest_k(ev, k_min=3, k_max=8, min_cluster_pct=3)[0] == 4     # k=2 out of range, k=5 has a tiny cluster
    k, why = suggest_k(ev, k_min=3, k_max=8, min_cluster_pct=50)          # nothing satisfies -> falls back, says so
    assert k == 5 and "ignored" in why

def test_hierarchical_matches_truth_and_cut_is_correct():
    df, truth, pipe, X = setup()
    ev, Zs = evaluate_hierarchical(X, range(2, 7))
    assert set(ev["linkage"]) == {"ward", "average", "complete"} and set(Zs) == {"ward", "average", "complete"}
    lab = hierarchical_labels(Zs["ward"], 3)
    assert sorted(np.unique(lab)) == [0, 1, 2]
    assert agreement(truth, lab) > 0.95
    km = KMeans(3, n_init=5, random_state=0).fit(X)
    assert agreement(km.labels_, lab) > 0.95
    best = ev[ev["linkage"] == "ward"].sort_values("silhouette").iloc[-1]
    assert best["k"] in (2, 3)

def test_stability_and_agreement():
    df, truth, pipe, X = setup()
    st = kmeans_stability(X, 3, n_runs=5)
    assert st["mean_ARI"] > 0.95 and st["runs"] == 5
    assert agreement([0, 0, 1, 1], [1, 1, 0, 0]) == 1.0                   # label names do not matter

def test_ranking_prediction_and_inference_equals_training():
    df, truth, pipe, X = setup()
    km, cmap, ranked = fit_final_kmeans(X, 3)
    assert sorted(cmap.values()) == [0, 1, 2]
    # rank 0 must be the champions group, rank 2 the lapsed group
    assert agreement(truth, ranked) > 0.95
    assert (ranked[truth == 0] == 0).mean() > 0.95 and (ranked[truth == 2] == 2).mean() > 0.95
    pred = predict_cluster(km, pipe, df.head(100), cmap)                    # same rows through the saved pipeline
    assert (pred == ranked[:100]).all()
    assert predict_cluster(km, pipe, {"Recency": 3, "Frequency": 40, "Monetary": 30000.0}, cmap)[0] == 0
    assert predict_cluster(km, pipe, {"Recency": 600, "Frequency": 1, "Monetary": 150.0}, cmap)[0] == 2

def test_profiles():
    df, truth, pipe, X = setup()
    km, cmap, ranked = fit_final_kmeans(X, 3)
    prof = profile_clusters(df, ranked)
    assert prof["customers"].sum() == len(df) and abs(prof["revenue_%"].sum() - 100) < 0.5
    assert prof.loc[prof["Cluster"] == 0, "avg_Monetary"].iloc[0] == prof["avg_Monetary"].max()
    cen = centroid_table(X, ranked)
    assert cen.loc[0, "Monetary"] > 0 > cen.loc[2, "Monetary"] and cen.loc[0, "Recency"] < 0 < cen.loc[2, "Recency"]

def test_feature_set_and_method_comparison():
    df, truth, pipe, X = setup()
    _, X_ext = fit_preprocessor(df, EXTENDED_COLUMNS)
    _, Xp = pca_transform(X_ext, 0.95)
    sets = {"RFM (3 features)": X, "Extended (6 features)": X_ext, "PCA (95% variance)": Xp}
    tab, labs = compare_feature_sets(sets, 3, X)
    assert list(tab["feature_set"]) == list(sets) and tab["ARI_vs_RFM"].iloc[0] == 1.0
    assert (tab["dimensions"] == [3, 6, Xp.shape[1]]).all() and Xp.shape[1] < 6
    base = np.where(df["Recency"] < 50, "Champions", np.where(df["Recency"] < 200, "Loyal", "Hibernating"))
    km, cmap, ranked = fit_final_kmeans(X, 3)
    cmp_ = compare_methods(X, {"Baseline rules": base, "K-Means": ranked, "Hierarchical": hierarchical_labels(hierarchical_linkage(X), 3)})
    assert list(cmp_["method"]) == ["Baseline rules", "K-Means", "Hierarchical"]
    assert cmp_["silhouette"].between(-1, 1).all() and cmp_["silhouette"].iloc[1] > 0.4

def test_charts_have_titles_and_axes():
    df, truth, pipe, X = setup()
    ev = evaluate_kmeans(X, range(2, 6), n_init=3)
    hev, Zs = evaluate_hierarchical(X, range(2, 6), methods=("ward", "average"))
    km, cmap, ranked = fit_final_kmeans(X, 3)
    prof = profile_clusters(df, ranked)
    figs = [plot_elbow_silhouette(ev, 3), plot_linkage_comparison(hev), plot_dendrogram(Zs["ward"], 3),
            plot_cluster_scatter(X, ranked), plot_centroid_heatmap(centroid_table(X, ranked)), plot_cluster_sizes(prof)]
    for f in figs:
        assert f.layout.title.text
    for f in figs[1:]:
        assert (f.layout.xaxis.title.text or f.layout.xaxis.title.text == "") is not None
    assert figs[1].layout.xaxis.title.text and figs[1].layout.yaxis.title.text

def test_save_load_roundtrip():
    df, truth, pipe, X = setup()
    km, cmap, ranked = fit_final_kmeans(X, 3)
    with tempfile.TemporaryDirectory() as d:
        md, dd = os.path.join(d, "models"), os.path.join(d, "data")
        os.makedirs(md)
        with open(os.path.join(md, "rfm_config.json"), "w") as f:
            f.write('{"snapshot_date": "2011-12-10"}')                      # config written by Stage 4 must survive
        save_segmentation(km, cmap, {"k": 3}, {"cluster_profile": profile_clusters(df, ranked)}, dd, md)
        km2, cmap2, cfg = load_segmentation(md)
        assert cmap2 == cmap and cfg["snapshot_date"] == "2011-12-10" and cfg["kmeans"]["k"] == 3
        x = {"Recency": 20, "Frequency": 10, "Monetary": 5000.0}
        assert (predict_cluster(km, pipe, x, cmap) == predict_cluster(km2, pipe, x, cmap2)).all()
        assert os.path.exists(os.path.join(dd, "cluster_profile.csv"))
        try:
            load_segmentation(os.path.join(d, "nope")); assert False
        except FileNotFoundError as e:
            assert "section 7" in str(e)

def test_cluster_names_follow_the_real_profile_and_fall_back_otherwise():
    # profile = the REAL K-Means result recorded in Stage 5 (13 Dec 2026 Colab run)
    real = pd.DataFrame({"Cluster": [0, 1, 2, 3], "customers": [1180, 1261, 1442, 1956],
                         "customers_%": [20.2, 21.6, 24.7, 33.5], "avg_Recency_days": [28.4, 29.0, 229.0, 395.1],
                         "avg_Frequency": [19.1, 3.0, 5.0, 1.4], "avg_Monetary": [10271.0, 838.0, 1853.0, 313.0],
                         "revenue_%": [73.6, 6.4, 16.2, 3.7]})
    named = name_clusters(real)
    assert list(named["Segment"]) == ["VIP Champions", "Recent Light Buyers", "Slipping Regulars", "Lost / Dormant"]
    assert named["Action"].str.len().min() > 20
    # a different k, or a profile in another order, must NOT get the business names
    assert list(name_clusters(real.iloc[:3])["Segment"]) == ["Cluster 0", "Cluster 1", "Cluster 2"]
    swapped = real.copy(); swapped["revenue_%"] = [6.4, 73.6, 16.2, 3.7]
    assert list(name_clusters(swapped)["Segment"]) == ["Cluster 0", "Cluster 1", "Cluster 2", "Cluster 3"]

if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("PASS", name)
