"""
build_all.py - ONE command from the raw dataset to the final project zip.

    python build_all.py --data path/to/online_retail_II.xlsx

Runs the same steps as the notebook (clean -> EDA -> RFM -> K-Means/Hierarchical -> Apriori/FP-Growth -> recommender),
saves every file the app needs into data/processed/ and models/, then writes Smart-Retail-FINAL.zip (via make_bundle.py).
Takes about 5-15 minutes (most of it reading the Excel file and FP-Growth). Use --fast to skip the slow FP-Growth timing.
"""
import argparse, json, os, subprocess, sys, time, warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")
import pandas as pd

T0 = time.time()
def step(msg): print(f"[{time.time() - T0:6.0f}s] {msg}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="online_retail_II.xlsx (or .csv)")
    ap.add_argument("--fast", action="store_true", help="compare Apriori/FP-Growth only at 2 %% (much faster)")
    a = ap.parse_args()

    from src.data_preprocessing import load_raw_data, clean_data, validate_clean_data, save_cleaned_data
    from src.eda import build_eda_tables, save_eda_tables
    from src.feature_engineering import (build_customer_features, get_snapshot_date, fit_preprocessor, save_customer_artifacts,
                                         RFM_COLUMNS, EXTENDED_COLUMNS)
    from src.rfm_analysis import compute_score_edges, score_rfm
    from src.customer_segmentation import (evaluate_kmeans, evaluate_hierarchical, hierarchical_labels, suggest_k, pca_transform,
        compare_feature_sets, compare_methods, rank_clusters, apply_map, fit_final_kmeans, predict_cluster, profile_clusters,
        centroid_table, name_clusters, save_segmentation)
    from src.association_rules import (build_basket_matrix, min_support_sensitivity, suggest_min_support, compare_algorithms,
        mine_itemsets, generate_rules, save_association_results)
    from src.recommendations import (product_summary, split_baskets, compare_support_levels, build_recommenders)

    os.makedirs("data/processed", exist_ok=True); os.makedirs("models", exist_ok=True)
    step("1/8 loading raw data (the Excel file is slow to read) ...")
    raw = load_raw_data(file_path=a.data, try_download=False)
    step(f"    {len(raw):,} rows")

    step("2/8 cleaning ...")
    clean_df, cancel_df, report = clean_data(raw, verbose=False)
    _, ok = validate_clean_data(clean_df)
    assert ok, "a cleaning validation check failed"
    save_cleaned_data(clean_df, cancel_df, report)
    del raw

    step("3/8 EDA tables ...")
    save_eda_tables(build_eda_tables(clean_df))

    step("4/8 customer features + RFM baseline ...")
    snap = get_snapshot_date(clean_df)
    customers = build_customer_features(clean_df, snap)
    pipe_rfm, X_rfm = fit_preprocessor(customers, RFM_COLUMNS)
    pipe_ext, X_ext = fit_preprocessor(customers, EXTENDED_COLUMNS)
    edges = compute_score_edges(customers)
    scored = score_rfm(customers, edges)
    cfg = {"snapshot_date": str(snap.date()), "rfm_columns": RFM_COLUMNS, "extended_columns": EXTENDED_COLUMNS,
           "score_edges": edges, "n_customers": int(len(customers)), "net_sales_only": True}
    save_customer_artifacts(customers, pipe_rfm, pipe_ext, cfg)
    scored.to_csv("data/processed/rfm_baseline.csv", index=False)

    step("5/8 clustering (K-Means + Hierarchical) ...")
    km_eval = evaluate_kmeans(X_rfm, range(2, 11))
    K, why = suggest_k(km_eval)
    hier_eval, Zs = evaluate_hierarchical(X_rfm, range(2, 11))
    pca_model, X_pca = pca_transform(X_ext, 0.95)
    fs_table, _ = compare_feature_sets({"RFM (3 features)": X_rfm, "Extended (6 features)": X_ext,
                                        f"PCA ({X_pca.shape[1]} components)": X_pca}, K, X_rfm)
    km, cmap, km_labels = fit_final_kmeans(X_rfm, K)
    h_raw = hierarchical_labels(Zs["ward"], K)
    h_labels = apply_map(h_raw, rank_clusters(X_rfm, h_raw))
    method_table = compare_methods(X_rfm, {"Baseline (rule-based RFM)": scored["Baseline_Segment"],
                                           f"K-Means (k={K})": km_labels, f"Hierarchical Ward (k={K})": h_labels})
    assert (predict_cluster(km, pipe_rfm, customers.head(300), cmap) == km_labels[:300]).all(), "inference differs from training"
    km_profile = profile_clusters(customers, km_labels)
    assign = customers[["CustomerID", "Country"] + RFM_COLUMNS].copy()
    assign["Baseline_Segment"] = scored["Baseline_Segment"].values
    assign["KMeans_Cluster"], assign["Hierarchical_Cluster"] = km_labels, h_labels
    save_segmentation(km, cmap, {"k": int(K), "features": RFM_COLUMNS, "rule": why},
                      {"customer_segments": assign, "cluster_profile": km_profile,
                       "cluster_centroids": centroid_table(X_rfm, km_labels).reset_index(), "kmeans_evaluation": km_eval,
                       "hierarchical_evaluation": hier_eval, "feature_set_comparison": fs_table, "method_comparison": method_table})
    name_clusters(km_profile).to_csv("data/processed/cluster_names.csv", index=False)
    step(f"    k = {K}")

    step("6/8 baskets, min_support table, Apriori vs FP-Growth ...")
    MC, ML = 0.30, 1.2
    basket = build_basket_matrix(clean_df, min_item_support=0.005)
    sens = min_support_sensitivity(basket, [0.03, 0.02, 0.015, 0.01, 0.0075, 0.005], MC, ML)
    ms, why_ms = suggest_min_support(sens, min_rules=100)
    comp = compare_algorithms(basket, [0.02] if a.fast else sorted({0.03, 0.02, 0.015, ms}, reverse=True))
    its, _ = mine_itemsets(basket, ms, "fpgrowth", 3)
    rules = generate_rules(its, MC, ML)
    save_association_results(basket, its, rules, comp, sens,
                             {"min_support": ms, "min_confidence": MC, "min_lift": ML, "max_len": 3, "sample_baskets": None,
                              "baskets_used": basket.n_baskets, "rule_for_min_support": why_ms})
    step(f"    {basket.n_baskets:,} baskets, min_support {ms:g}, {len(rules):,} rules")

    step("7/8 products + recommender (train/test, no leakage) ...")
    product_summary(clean_df).to_csv("data/processed/product_summary.csv", index=False)
    train, test = split_baskets(basket, 0.2, 42)
    cmp_ = compare_support_levels(train, test, [0.02, 0.015, 0.01, 0.0075, 0.005], MC, ML, ns=(1, 3, 5, 10))
    cmp_.to_csv("data/processed/recommender_comparison.csv", index=False)
    rp = cmp_[cmp_["recommender"].str.startswith("rules +")]
    best = float(rp.loc[rp["hit@5_%"].idxmax(), "min_support"])
    _, rules_rec, _ = build_recommenders(train, best, MC, ML)
    rules_rec.assign(antecedents=rules_rec["antecedents"].map(lambda s: "|".join(sorted(s))),
                     consequents=rules_rec["consequents"].map(lambda s: "|".join(sorted(s)))
                     ).to_csv("data/processed/recommender_rules.csv", index=False)
    step(f"    best recommender min_support {best:g}")

    step("8/8 packing the final zip ...")
    rc = subprocess.call([sys.executable, "make_bundle.py", "--out", "Smart-Retail-FINAL.zip"])
    step("DONE" if rc == 0 else "finished, but some files are missing (see list above)")
    return rc


if __name__ == "__main__":
    sys.exit(main())
