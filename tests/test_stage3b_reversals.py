"""
Stage 3b tests: sales that were cancelled in full must not count as sales.
SYNTHETIC fixture only - it imitates the pattern seen in the real charts
(one giant order cancelled right away); no project result is taken from it.
Run:  python tests/test_stage3b_reversals.py
"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.data_preprocessing import clean_data, flag_reversed_sales
from src import eda

T = pd.Timestamp
COLS = ["Invoice", "StockCode", "Description", "Quantity", "InvoiceDate", "UnitPrice", "CustomerID", "Country"]

def raw():
    rows = [
     # giant order, cancelled in full the same day (the real-data pattern)
     ("20001", "23166", "JAR",   74000, T("2011-01-18 10:00"), 1.0, 1, "UK"),
     ("C20002","23166", "JAR",  -74000, T("2011-01-18 10:30"), 1.0, 1, "UK"),
     # partial return -> stays a real sale
     ("20003", "22000", "MUG",      24, T("2011-02-01 09:00"), 2.0, 2, "UK"),
     ("C20004","22000", "MUG",      -4, T("2011-02-02 09:00"), 2.0, 2, "UK"),
     # cancellation dated BEFORE the sale -> must not match
     ("C20005","22001", "TEA",      -5, T("2011-03-01 09:00"), 2.0, 3, "UK"),
     ("20006", "22001", "TEA",       5, T("2011-03-05 09:00"), 2.0, 3, "UK"),
     # guest cancellation cannot be matched safely
     ("20007", "22002", "BAG",       3, T("2011-03-06 09:00"), 2.0, np.nan, "UK"),
     ("C20008","22002", "BAG",      -3, T("2011-03-07 09:00"), 2.0, np.nan, "UK"),
     # two identical sales, ONE cancellation -> only the most recent one is reversed
     ("20009", "22003", "BOX",       6, T("2011-04-01 09:00"), 1.5, 4, "UK"),
     ("20010", "22003", "BOX",       6, T("2011-04-10 09:00"), 1.5, 4, "UK"),
     ("C20011","22003", "BOX",      -6, T("2011-04-12 09:00"), 1.5, 4, "UK"),
     # ordinary sales
     ("20012", "22004", "PEN",       2, T("2011-05-01 09:00"), 1.0, 5, "Germany"),
     ("20013", "22004", "PEN",       3, T("2011-05-02 09:00"), 1.0, 5, "Germany"),
    ]
    return pd.DataFrame(rows, columns=COLS)

def run():
    return clean_data(raw(), extreme_quantile=0.999, verbose=False)

def test_only_full_reversals_flagged():
    clean, cancel, rep = run()
    rev = clean[clean["IsReversed"]]
    assert set(rev["Invoice"]) == {"20001", "20010"}, set(rev["Invoice"])
    assert len(clean) == 8                        # nothing deleted, only flagged
    assert rep["counts"]["fully_reversed_sale_lines"] == 2
    assert rep["counts"]["fully_reversed_sale_value"] == 74000.0 + 9.0
    assert (rep["steps"]["step"] == "11. Sales cancelled in full later").any()

def test_function_directly_and_idempotent():
    clean, cancel, _ = run()
    a = flag_reversed_sales(clean.drop(columns="IsReversed"), cancel)
    b = flag_reversed_sales(clean.drop(columns="IsReversed"), cancel)
    assert a.equals(b) and int(a.sum()) == 2
    empty = flag_reversed_sales(clean.drop(columns="IsReversed"), cancel.iloc[0:0])
    assert int(empty.sum()) == 0

def test_eda_uses_net_sales():
    clean, _, _ = run()
    t = eda.build_eda_tables(clean)
    ps = t["product_stats"].set_index("StockCode")
    assert "23166" not in ps.index                # the giant reversed order is gone from products
    assert ps.loc["22003", "units"] == 6          # only the surviving BOX sale
    net = clean[~clean["IsReversed"]]
    assert abs(t["summary"]["total_revenue"] - net["TotalPrice"].sum()) < 0.01
    assert t["summary"]["reversed_lines_excluded"] == 2
    f = eda.eda_findings(t)
    assert any("Net sales only" in x for x in f["daily"] + f["best"] + f["monthly"])
    assert set(f) == {k for k, _ in eda.EDA_CHARTS}

def test_least_selling_axis_is_integer():
    clean, _, _ = run()
    t = eda.build_eda_tables(clean)
    fig = eda.make_chart("least", t)
    assert fig.layout.xaxis.tickformat == ",d"

if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("PASS", name)
