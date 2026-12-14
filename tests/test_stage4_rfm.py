"""
Stage 4 tests (customer features, preprocessing, rule-based RFM baseline).
All data below is a SYNTHETIC FIXTURE with hand-computed answers; no project result comes from it.
Run:  python tests/test_stage4_rfm.py
"""
import os, sys, tempfile
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.feature_engineering import (build_customer_features, check_customer_features, get_snapshot_date,
    skewness_table, fit_preprocessor, apply_preprocessor, pca_summary, save_customer_artifacts,
    load_customer_artifacts, RFM_COLUMNS, EXTENDED_COLUMNS)
from src.rfm_analysis import (compute_score_edges, score_rfm, assign_segment, segment_summary,
    SEGMENT_ORDER, plot_rfm_distributions, plot_segment_sizes, plot_rfm_scatter)

T = pd.Timestamp
def fixture():
    rows = [  # Invoice, Stock, Date, Total, Customer, Country, IsReversed
     ("1001","P1",T("2011-12-09 10:00"), 10.0, 1, "UK", False),
     ("1001","P2",T("2011-12-09 10:00"), 20.0, 1, "UK", False),
     ("1002","P1",T("2011-11-29 09:00"), 30.0, 1, "UK", False),
     ("1003","P3",T("2011-06-10 11:00"),100.0, 2, "UK", False),
     ("1004","P9",T("2011-12-01 09:00"),50000.0, 3, "UK", True),    # giant sale cancelled in full
     ("1005","P1",T("2011-10-01 09:00"), 40.0, 3, "UK", False),
     ("1006","P5",T("2011-12-02 09:00"), 70.0, 4, "UK", True),     # customer 4 ONLY has a reversed sale
     ("1007","P1",T("2011-12-09 12:50"),999.0, np.nan, "UK", False),  # guest, also the last line of the data
     ("1008","P1",T("2011-03-01 09:00"), 10.0, 5, "France", False),
     ("1009","P2",T("2011-04-01 09:00"), 10.0, 5, "France", False),
     ("1010","P2",T("2011-05-01 09:00"), 10.0, 5, "UK", False),
    ]
    df = pd.DataFrame(rows, columns=["Invoice","StockCode","InvoiceDate","TotalPrice","CustomerID","Country","IsReversed"])
    df["CustomerID"] = df["CustomerID"].astype("Int64")
    return df

def random_features(n=500, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "CustomerID": np.arange(n),
        "Recency": rng.integers(1, 700, n),
        "Frequency": np.maximum(1, rng.negative_binomial(1, 0.2, n)),
        "Monetary": np.round(rng.lognormal(6.5, 1.1, n), 2),
        "AvgOrderValue": np.round(rng.lognormal(5.5, 0.6, n), 2),
        "UniqueProducts": rng.integers(1, 200, n),
        "ActiveSpanDays": rng.integers(0, 700, n),
        "Country": "UK"})

# ---------------- customer table ----------------
def test_customer_features_hand_computed():
    f = build_customer_features(fixture()).set_index("CustomerID")
    assert get_snapshot_date(fixture()) == T("2011-12-10")
    assert set(f.index) == {1, 2, 3, 5}                       # no guest, no reversed-only customer
    c1 = f.loc[1]
    assert (c1.Recency, c1.Frequency, c1.Monetary, c1.UniqueProducts, c1.ActiveSpanDays, c1.AvgOrderValue) == (1, 2, 60.0, 2, 10, 30.0)
    c2 = f.loc[2]
    assert c2.Recency == (T("2011-12-10") - T("2011-06-10")).days and c2.Frequency == 1 and c2.ActiveSpanDays == 0
    c3 = f.loc[3]
    assert c3.Monetary == 40.0 and c3.Frequency == 1          # the 50,000 reversed sale does not count
    assert c3.Recency == (T("2011-12-10") - T("2011-10-01")).days
    assert f.loc[5, "Country"] == "France" and f.loc[5, "Frequency"] == 3

def test_checks_pass_and_detect_problems():
    f = build_customer_features(fixture())
    assert check_customer_features(f)[1]
    bad = f.copy(); bad.loc[0, "Monetary"] = -1
    assert not check_customer_features(bad)[1]

def test_snapshot_can_be_fixed():
    f = build_customer_features(fixture(), snapshot_date="2012-01-01").set_index("CustomerID")
    assert f.loc[1, "Recency"] == (T("2012-01-01") - T("2011-12-09")).days

# ---------------- preprocessing ----------------
def test_preprocessor_log_scale_and_inference_equals_training():
    feats = random_features()
    pipe, scaled = fit_preprocessor(feats, RFM_COLUMNS)
    assert np.allclose(scaled.mean(), 0, atol=1e-9) and np.allclose(scaled.std(ddof=0), 1, atol=1e-9)
    again = apply_preprocessor(pipe, feats.iloc[:20], RFM_COLUMNS)           # same rows through the saved pipe
    assert np.allclose(again, scaled.iloc[:20].values)
    one = apply_preprocessor(pipe, {"Recency": 30, "Frequency": 5, "Monetary": 900.0}, RFM_COLUMNS)
    assert one.shape == (1, 3)
    sk = skewness_table(feats)
    sk = sk.set_index("feature")                                              # Recency here is uniform (no skew), so
    for c in ("Frequency", "Monetary"):                                       # only the heavy-tailed columns must improve
        assert abs(sk.loc[c, "skew_after_log1p"]) < abs(sk.loc[c, "skew_raw"])

def test_pca_and_save_load_roundtrip():
    feats = random_features()
    pipe_r, _ = fit_preprocessor(feats, RFM_COLUMNS)
    pipe_e, scaled_e = fit_preprocessor(feats, EXTENDED_COLUMNS)
    pca, var, load = pca_summary(scaled_e)
    assert abs(var["explained_variance_%"].sum() - 100) < 0.1 and var["cumulative_%"].iloc[-1] > 99.9
    assert load.shape == (6, 6)
    with tempfile.TemporaryDirectory() as d:
        save_customer_artifacts(feats, pipe_r, pipe_e, {"snapshot_date": "2011-12-10"},
                                data_dir=os.path.join(d, "data"), model_dir=os.path.join(d, "models"))
        f2, pr2, pe2, cfg = load_customer_artifacts(os.path.join(d, "data"), os.path.join(d, "models"))
        assert len(f2) == len(feats) and cfg["snapshot_date"] == "2011-12-10"
        x = {"Recency": 30, "Frequency": 5, "Monetary": 900.0}
        assert np.allclose(apply_preprocessor(pipe_r, x), apply_preprocessor(pr2, x))
        try:
            load_customer_artifacts(os.path.join(d, "nope"), os.path.join(d, "nope"))
            assert False, "should raise"
        except FileNotFoundError as e:
            assert "section 6" in str(e)

# ---------------- baseline ----------------
def test_scores_in_range_and_direction():
    feats = random_features()
    edges = compute_score_edges(feats)
    s = score_rfm(feats, edges)
    for c in ("R_Score", "F_Score", "M_Score"):
        assert s[c].between(1, 5).all()
    assert s["RFM_Score"].between(3, 15).all()
    best_r = s.loc[s["Recency"].idxmin()]; worst_r = s.loc[s["Recency"].idxmax()]
    assert best_r.R_Score == 5 and worst_r.R_Score == 1                      # recent = high score
    assert s.loc[s["Monetary"].idxmax(), "M_Score"] == 5 and s.loc[s["Monetary"].idxmin(), "M_Score"] == 1
    assert s.loc[s["Frequency"].idxmax(), "F_Score"] >= 4

def test_segment_rules_cover_every_combination():
    names = {assign_segment(r, f) for r in range(1, 6) for f in range(1, 6)}
    assert names == set(SEGMENT_ORDER)
    assert assign_segment(5, 5) == "Champions" and assign_segment(1, 1) == "Hibernating"
    assert assign_segment(1, 5) == "At Risk" and assign_segment(5, 1) == "New / Promising"
    assert assign_segment(3, 1) == "Need Attention" and assign_segment(3, 3) == "Loyal Customers"

def test_new_customer_scored_with_saved_edges():
    feats = random_features()
    edges = compute_score_edges(feats)
    new = pd.DataFrame([{"CustomerID": -1, "Recency": 2, "Frequency": 40, "Monetary": 50000.0}])
    r = score_rfm(new, edges).iloc[0]
    assert r.R_Score == 5 and r.F_Score == 5 and r.M_Score == 5 and r.Baseline_Segment == "Champions"
    # same customer inside the training table gets the same score (inference = training)
    s = score_rfm(feats, edges)
    again = score_rfm(feats.iloc[[7]], edges)
    assert (again[["R_Score", "F_Score", "M_Score"]].values == s.iloc[[7]][["R_Score", "F_Score", "M_Score"]].values).all()

def test_ties_in_frequency_do_not_break_scoring():
    feats = random_features()
    feats["Frequency"] = 1                      # every customer ordered once -> all edges equal
    s = score_rfm(feats, compute_score_edges(feats))
    assert (s["F_Score"] == 1).all()

def test_summary_and_charts():
    feats = random_features()
    s = score_rfm(feats, compute_score_edges(feats))
    summ = segment_summary(s)
    assert summ["customers"].sum() == len(feats)
    assert abs(summ["customers_%"].sum() - 100) < 0.5 and abs(summ["revenue_%"].sum() - 100) < 0.5
    for fig in (plot_rfm_distributions(feats), plot_segment_sizes(summ), plot_rfm_scatter(s)):
        assert fig.layout.title.text

if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("PASS", name)
