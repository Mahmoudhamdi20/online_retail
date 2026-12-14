"""Smoke test of app.py on SYNTHETIC saved files (no real dataset): every page must render without an exception.
Run:  python tests/test_app_smoke.py"""
import os, shutil, sys, tempfile
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def synthetic_clean(n_inv=3000, seed=0):
    rng = np.random.default_rng(seed)
    prods = [f"P{i:03d}" for i in range(60)]
    rows = []
    for i in range(n_inv):
        cust = float(10000 + rng.integers(0, 400))
        date = pd.Timestamp("2010-01-01") + pd.Timedelta(minutes=int(rng.integers(0, 700 * 24 * 60)))
        base = rng.choice(prods[:10], size=3, replace=False).tolist()
        if rng.random() < 0.5:
            base += ["P050", "P051"]                      # planted pair
        base += rng.choice(prods, size=int(rng.integers(0, 6)), replace=False).tolist()
        for p in set(base):
            q, pr = int(rng.integers(1, 12)), round(float(rng.uniform(1, 9)), 2)
            rows.append((f"{500000 + i}", p, f"PRODUCT {p}", q, date, pr, cust, rng.choice(["United Kingdom", "EIRE", "France"], p=[.8, .1, .1])))
    df = pd.DataFrame(rows, columns=["Invoice", "StockCode", "Description", "Quantity", "InvoiceDate", "UnitPrice", "CustomerID", "Country"])
    df["TotalPrice"] = df["Quantity"] * df["UnitPrice"]
    d = df["InvoiceDate"]
    df["Date"] = d.dt.normalize(); df["YearMonth"] = d.dt.strftime("%Y-%m"); df["Hour"] = d.dt.hour
    df["DayOfWeek"] = d.dt.dayofweek; df["Month"] = d.dt.month; df["DayName"] = d.dt.day_name(); df["IsReversed"] = False
    return df


def build_artifacts(work):
    os.chdir(work)
    from src.eda import build_eda_tables, save_eda_tables
    from src.feature_engineering import (build_customer_features, fit_preprocessor, apply_preprocessor, save_customer_artifacts, RFM_COLUMNS)
    from src.customer_segmentation import (evaluate_kmeans, fit_final_kmeans, profile_clusters, save_segmentation, name_clusters)
    from src.association_rules import build_basket_matrix, mine_itemsets, generate_rules, save_association_results
    from src.recommendations import product_summary
    df = synthetic_clean()
    save_eda_tables(build_eda_tables(df))
    feats = build_customer_features(df)
    pipe, X = fit_preprocessor(feats)
    save_customer_artifacts(feats, pipe, pipe, {"snapshot": "x"})
    km, cmap, lab = fit_final_kmeans(X, 4)
    prof = profile_clusters(feats, lab)
    seg = feats[["CustomerID", "Country"] + RFM_COLUMNS].copy()
    seg["Baseline_Segment"] = "Champions"; seg["KMeans_Cluster"] = lab; seg["Hierarchical_Cluster"] = lab
    save_segmentation(km, cmap, {"k": 4}, {"customer_segments": seg, "cluster_profile": prof, "kmeans_evaluation": evaluate_kmeans(X, range(2, 6)),
                                          "method_comparison": pd.DataFrame({"method": ["a"], "silhouette": [0.3]})})
    name_clusters(prof).to_csv("data/processed/cluster_names.csv", index=False)
    b = build_basket_matrix(df, min_item_support=0.005)
    it, _ = mine_itemsets(b, 0.02, "fast")
    rules = generate_rules(it, 0.3, 1.2)
    save_association_results(b, it, rules, pd.DataFrame({"min_support": [0.02], "apriori_s": [0.1], "fpgrowth_s": [1.0]}),
                             pd.DataFrame({"min_support": [0.02], "rules": [len(rules)]}), {"min_support": 0.02})
    product_summary(df).to_csv("data/processed/product_summary.csv", index=False)
    r = rules.copy()
    r["antecedents"] = r["antecedents"].map(lambda s: "|".join(sorted(s))); r["consequents"] = r["consequents"].map(lambda s: "|".join(sorted(s)))
    r.to_csv("data/processed/recommender_rules.csv", index=False)
    return len(rules)


def main():
    work = Path(tempfile.mkdtemp())
    shutil.copytree(ROOT / "src", work / "src"); shutil.copy(ROOT / "app.py", work / "app.py")
    n_rules = build_artifacts(work)
    print("synthetic rules:", n_rules)
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(work / "app.py"), default_timeout=120)
    at.run()
    assert not at.exception, at.exception
    pages = at.sidebar.radio[0].options
    for p in pages:
        at.sidebar.radio[0].set_value(p).run()
        assert not at.exception, (p, [e.value for e in at.exception])
        assert not at.error, (p, [e.value for e in at.error])
        print("ok:", p)
    # assistant question + recommendation cart + customer what-if preset
    at.sidebar.radio[0].set_value("Data mining assistant").run()
    at.text_input[0].set_value("Which countries sell most?").run()
    assert not at.exception and len(at.dataframe) >= 1
    at.sidebar.radio[0].set_value("Product recommendations").run()
    at.multiselect[0].set_value(["PRODUCT P050"]).run()
    assert not at.exception and not at.error
    at.sidebar.radio[0].set_value("What-If simulator").run()
    at.selectbox[0].set_value("Scenario 1: re-activate a customer (Recency → 20 days)").run()
    assert not at.exception and not at.error
    print("ALL APP SMOKE TESTS PASSED")


if __name__ == "__main__":
    main()
