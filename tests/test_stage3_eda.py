"""
Stage 3 tests. The data below is SYNTHETIC (random, seeded) and exists only to test the
code: totals in every table are cross-checked against the cleaned DataFrame, every
chart must build, and findings must be produced. No project result comes from it.
Run:  python tests/test_stage3_eda.py
"""
import os, sys, tempfile
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.data_preprocessing import clean_data
from src import eda

def synthetic_raw(seed=0, n_inv=900):
    rng = np.random.default_rng(seed)
    days = pd.date_range("2009-12-01", "2011-12-09", freq="D")
    days = days[days.dayofweek != 5]                      # no Saturday trading, like a real shop could have
    codes = [f"{20000 + i}" for i in range(60)]
    prices = dict(zip(codes, np.round(rng.lognormal(0.7, 0.8, 60) + 0.1, 2)))
    countries = rng.choice(["United Kingdom", "France", "Germany", "EIRE"], n_inv, p=[.8, .08, .07, .05])
    rows = []
    for i in range(n_inv):
        d = days[rng.integers(len(days))] + pd.Timedelta(hours=int(rng.integers(8, 17)), minutes=int(rng.integers(60)))
        cust = np.nan if rng.random() < 0.1 else float(rng.integers(1000, 1150))
        for code in rng.choice(codes, int(rng.integers(1, 9)), replace=False):
            rows.append((str(100000 + i), code, f"PRODUCT {code}", int(rng.lognormal(1.5, 1)) + 1,
                         d, prices[code], cust, countries[i]))
    raw = pd.DataFrame(rows, columns=["Invoice","StockCode","Description","Quantity","InvoiceDate","UnitPrice","CustomerID","Country"])
    raw.loc[raw.sample(30, random_state=1).index, "Invoice"] = "C" + raw["Invoice"]      # some cancellations
    return raw

def tables():
    clean, _, _ = clean_data(synthetic_raw(), verbose=False)
    return clean, eda.build_eda_tables(clean)

def test_tables_match_clean_data():
    df, t = tables()
    assert np.isclose(t["monthly"]["revenue"].sum(), df["TotalPrice"].sum(), atol=1)
    assert np.isclose(t["daily"]["revenue"].sum(), df["TotalPrice"].sum(), atol=1)
    assert np.isclose(t["country"]["revenue"].sum(), df["TotalPrice"].sum(), atol=1)
    assert np.isclose(t["invoice"]["revenue"].sum(), df["TotalPrice"].sum(), atol=1)
    assert t["product_stats"]["units"].sum() == df["Quantity"].sum()
    assert len(t["invoice"]) == df["Invoice"].nunique() == t["summary"]["invoices"]
    known = df[df["CustomerID"].notna()]
    assert np.isclose(t["customer"]["spend"].sum(), known["TotalPrice"].sum(), atol=1)
    assert len(t["customer"]) == known["CustomerID"].nunique()
    assert t["quantity_hist"]["count"].sum() == len(df)
    assert t["price_hist"]["count"].sum() == len(df)
    assert t["invoice_revenue_hist"]["count"].sum() == len(t["invoice"])
    assert t["customer_spend_hist"]["count"].sum() == len(t["customer"])
    c = t["correlation"]; assert (np.diag(c.values) == 1).all() and c.shape == (6, 6)

def test_partial_month_flag():
    _, t = tables(); m = t["monthly"].set_index("YearMonth")
    assert m.loc["2011-12", "is_partial"]                    # data stops on 9 Dec 2011
    assert not m.loc["2009-12", "is_partial"] and not m.loc["2010-06", "is_partial"]
    assert m["is_partial"].sum() == 1

def test_product_ranking_logic():
    df, t = tables(); p = t["product_stats"]
    units = df.groupby("StockCode")["Quantity"].sum()
    assert p.set_index("StockCode")["units"].equals(units.reindex(p["StockCode"]).rename("units")) or \
           (p.set_index("StockCode")["units"] == units.reindex(p["StockCode"]).values).all()
    inv = df.groupby("StockCode")["Invoice"].nunique()
    assert (p.set_index("StockCode")["invoices"] == inv.reindex(p["StockCode"]).values).all()   # units != transactions

def test_all_13_charts_build_with_titles_and_axes():
    _, t = tables()
    assert len(eda.EDA_CHARTS) == 13 and len({k for k, _ in eda.EDA_CHARTS}) == 13
    for key, _ in eda.EDA_CHARTS:
        fig = eda.make_chart(key, t)
        assert len(fig.data) >= 1, key
        assert fig.layout.title.text, key
        assert fig.layout.xaxis.title.text and fig.layout.yaxis.title.text, key

def test_findings_complete_and_clean():
    _, t = tables(); f = eda.eda_findings(t)
    assert set(f) == {k for k, _ in eda.EDA_CHARTS}
    for k, lines in f.items():
        assert lines, k
        for line in lines:
            assert "nan" not in line.lower() and "None" not in line, (k, line)
    assert any("2011-12" in x for x in f["monthly"])          # partial month is reported

def test_missing_weekday_reported():
    _, t = tables(); f = eda.eda_findings(t)
    assert any("Saturday" in x for x in f["weekday_hour"] if x.startswith("Weekdays with no sales"))

def test_save_and_load_roundtrip():
    _, t = tables()
    with tempfile.TemporaryDirectory() as d:
        eda.save_eda_tables(t, d); back = eda.load_eda_tables(d)
        assert set(back) == set(t)
        assert np.isclose(back["monthly"]["revenue"].sum(), t["monthly"]["revenue"].sum())
        assert pd.api.types.is_datetime64_any_dtype(back["daily"]["Date"])
        for key, _ in eda.EDA_CHARTS:                          # charts also build from the reloaded files
            eda.make_chart(key, back)
        assert eda.eda_findings(back)["monthly"] == eda.eda_findings(t)["monthly"]

def test_load_missing_folder_gives_clear_error():
    try: eda.load_eda_tables("/nonexistent_folder_xyz")
    except FileNotFoundError as e: assert "notebook" in str(e); return
    raise AssertionError

def test_log_histogram_edge_cases():
    h = eda.log_histogram([5, 5, 5]); assert h["count"].sum() == 3
    h = eda.log_histogram([0, -1, 1, 10, 100]); assert h["count"].sum() == 3    # non-positive ignored

if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("PASS", name)
