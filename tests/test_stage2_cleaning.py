"""
Stage 2 tests. The 17-row DataFrame below is a SYNTHETIC TEST FIXTURE: each row
triggers exactly one cleaning rule. It is NOT project data and no project
result is taken from it.
Run:  python tests/test_stage2_cleaning.py
"""
import os, sys, tempfile
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.data_preprocessing import (clean_data, validate_clean_data, investigate_raw_data,
        outlier_summary, outlier_sensitivity, flag_extreme_lines, save_cleaned_data,
        missing_value_table)

T = pd.Timestamp
def fixture():
    rows = [
     # Invoice, Stock, Desc, Qty, Date, Price, Cust, Country
     ("10001","85123A","WHITE HANGING HEART",6,T("2010-01-04 09:00"),2.5,1,"UK"),          # r1 good
     ("10001","85123A","WHITE HANGING HEART",6,T("2010-01-04 09:00"),2.5,1,"UK"),          # r2 exact duplicate
     ("C10002","85123A","WHITE HANGING HEART",-2,T("2010-01-05 09:00"),2.5,1,"UK"),        # r3 cancellation (product)
     ("A10003","B","Adjust bad debt",1,T("2010-01-06 09:00"),-100.0,np.nan,"UK"),          # r4 invoice letter A
     ("10004","POST","POSTAGE",1,T("2010-01-07 09:00"),18.0,2,"UK"),                       # r5 non-product code
     ("10005","22139","RETROSPOT TEA SET",-5,T("2010-01-08 09:00"),1.0,np.nan,"UK"),      # r6 qty<=0 (not C)
     ("10006","22139","RETROSPOT TEA SET",3,T("2010-01-09 09:00"),0.0,np.nan,"UK"),       # r7 price 0
     ("10007","22139"," retrospot tea set ",4,T("2010-01-10 09:00"),1.0,np.nan,"UK"),     # r8 kept, guest, messy text
     ("10008","22139","RETROSPOT TEA SET",2,T("2010-01-11 09:00"),1.0,3,"UK"),            # r9 kept
     ("10009","22139","RETRO SPOT TEA SET",1,T("2010-01-12 09:00"),1.0,3,"UK"),          # r10 kept, other spelling
     ("10011","20725",np.nan,1,T("2010-01-13 09:00"),1.0,4,"UK"),                          # r11 kept, description filled
     ("10012","20725","LUNCH BAG RED",2,T("2010-01-14 09:00"),1.0,4,"UK"),                # r12 kept
     ("10013","20726",np.nan,1,T("2010-01-15 09:00"),1.0,4,"UK"),                          # r13 no description anywhere
     ("10014","85123a","WHITE HANGING HEART",1,T("2010-01-16 09:00"),2.5,5,"France"),     # r14 lowercase code kept
     ("10015","85123A","WHITE HANGING HEART",1,"garbage",2.5,5,"UK"),                      # r15 invalid date
     ("10016","21212","PACK OF 72 CAKE CASES",100000,T("2010-01-18 09:00"),1.0,5,"UK"),  # r16 extreme, kept
     ("C10017","D","Discount",-1,T("2010-01-19 09:00"),10.0,np.nan,"UK"),                  # r17 non-product cancellation
    ]
    return pd.DataFrame(rows, columns=["Invoice","StockCode","Description","Quantity",
                                       "InvoiceDate","UnitPrice","CustomerID","Country"])

def run():
    return clean_data(fixture(), extreme_quantile=0.9, verbose=False)

def test_rows_and_steps():
    clean, cancel, rep = run()
    steps = rep["steps"].set_index("step")["rows_removed"]
    assert steps["1. Invalid/missing key fields"] == 1          # r15
    assert steps["2. Exact duplicate rows"] == 1                # r2
    assert steps["3. Cancelled invoices ('C...')"] == 2         # r3, r17
    assert steps["4. Non-numeric invoices (e.g. 'A')"] == 1     # r4
    assert steps["5. Non-product StockCodes"] == 1              # r5
    assert steps["6. Quantity <= 0 (not cancellations)"] == 1   # r6
    assert steps["7. UnitPrice <= 0"] == 1                      # r7
    assert steps["8. No description for the StockCode anywhere"] == 1   # r13
    assert len(clean) == 8
    assert set(clean["Invoice"]) == {"10001","10007","10008","10009","10011","10012","10014","10016"}
    assert rep["counts"]["rows_before"] == 17 and rep["counts"]["rows_after"] == 8

def test_cancellations_kept_separately():
    clean, cancel, rep = run()
    assert len(cancel) == 1 and cancel.iloc[0]["Invoice"] == "C10002"
    assert cancel.iloc[0]["TotalPrice"] == -5.0

def test_guest_rows_kept_and_customer_type():
    clean, _, rep = run()
    assert clean["CustomerID"].isna().sum() == 1                # only 10007
    assert str(clean["CustomerID"].dtype) == "Int64"
    assert rep["counts"]["rows_without_customer_id"] == 1

def test_text_unification():
    clean, _, _ = run()
    tea = clean[clean["StockCode"] == "22139"]["Description"].unique()
    assert list(tea) == ["RETROSPOT TEA SET"]                   # mode wins, spaces/case fixed
    assert clean[clean["StockCode"] == "20725"]["Description"].eq("LUNCH BAG RED").all()
    assert (clean["StockCode"] == "85123A").sum() == 2          # '85123a' merged into '85123A'

def test_features_and_flags():
    clean, _, rep = run()
    assert {"TotalPrice","Date","Year","Month","YearMonth","Week","DayOfWeek","DayName","Hour","IsExtremeLine"} <= set(clean.columns)
    assert clean["IsExtremeLine"].sum() == 1
    assert clean.loc[clean["IsExtremeLine"], "Invoice"].iloc[0] == "10016"
    assert clean["InvoiceDate"].is_monotonic_increasing

def test_validation_passes_and_detects_problems():
    clean, _, _ = run()
    table, ok = validate_clean_data(clean)
    assert ok, table
    bad = clean.copy(); bad.loc[0, "Quantity"] = -1
    assert not validate_clean_data(bad)[1]

def test_investigation_and_missing_tables():
    inv = investigate_raw_data(fixture())
    d = dict(zip(inv["problem"], inv["rows"]))
    assert d["Exact duplicate rows"] == 1
    assert d["Invalid / unreadable InvoiceDate"] == 1
    assert d["Cancelled invoices (Invoice starts with 'C')"] == 2
    assert d["UnitPrice < 0"] == 1 and d["UnitPrice = 0"] == 1
    mv = missing_value_table(fixture())
    assert mv.loc[mv["column"] == "Description", "missing"].iloc[0] == 2

def test_outliers_and_sensitivity():
    clean, _, rep = run()
    s = outlier_summary(clean)
    assert s.loc[s["column"] == "Quantity", "max"].iloc[0] == 100000
    sens = outlier_sensitivity(clean)
    assert sens["extreme_lines"] == 1 and sens["share_of_revenue_%"] > 99
    # saved thresholds can be re-applied unchanged
    again, thr = flag_extreme_lines(clean, thresholds=rep["outlier_thresholds"])
    assert again["IsExtremeLine"].sum() == 1

def test_save_roundtrip():
    clean, cancel, rep = run()
    with tempfile.TemporaryDirectory() as d:
        save_cleaned_data(clean, cancel, rep, out_dir=d)
        back = pd.read_parquet(os.path.join(d, "cleaned_transactions.parquet"))
        assert len(back) == len(clean) and os.path.exists(os.path.join(d, "cleaning_report.json"))
        assert validate_clean_data(back)[1]



# ---- Regression test (bug found in the real Colab run: validation said duplicates remain) ----
def test_duplicates_created_by_description_unification_are_removed():
    d = T("2010-03-01 10:00")
    cols = ["Invoice","StockCode","Description","Quantity","InvoiceDate","UnitPrice","CustomerID","Country"]
    rows = [
      ("20001","22139","RETROSPOT TEA SET",2,d,1.0,7,"UK"),
      ("20001","22139","RETRO SPOT TEA SET",2,d,1.0,7,"UK"),   # same line, other spelling
      ("20001","22139",np.nan,2,d,1.0,7,"UK"),                  # same line, description missing
      ("20002","22139","RETROSPOT TEA SET",1,d,1.0,8,"UK"),
      ("20003","22139","RETROSPOT TEA SET",1,d,1.0,9,"UK"),
    ]
    clean, _, rep = clean_data(pd.DataFrame(rows, columns=cols), verbose=False)
    assert (clean["Invoice"] == "20001").sum() == 1
    assert len(clean) == 3
    table, ok = validate_clean_data(clean)
    assert ok, table
    step = rep["steps"].set_index("step")["rows_removed"]
    assert step["9. Duplicates revealed after unifying descriptions"] == 2


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("PASS", name)
