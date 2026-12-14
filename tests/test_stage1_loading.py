"""
Stage 1 tests: checks that the LOADING CODE works.
NOTE: the tiny DataFrames below are synthetic TEST FIXTURES that only mimic the
file format of Online Retail II. They are never used for project results.
Run with:  python -m pytest tests -q     (or)     python tests/test_stage1_loading.py
"""
import os, sys, tempfile
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.data_preprocessing import (load_raw_data, describe_columns,
                                    dataset_summary, REQUIRED_COLUMNS)

def _fixture(uci_names=True):
    cols = {"Invoice": ["10001", "C10002", "10003", "10003"],
            "StockCode": ["A1", "A1", "B2", "B2"],
            "Description": ["x", "x", "y", "y"],
            "Quantity": [2, -1, 3, 3],
            "InvoiceDate": pd.to_datetime(["2010-01-01 10:00"] * 4),
            "Price": [1.5, 1.5, 2.0, 2.0],
            "Customer ID": [1.0, 1.0, None, None],
            "Country": ["United Kingdom"] * 4}
    df = pd.DataFrame(cols)
    if not uci_names:
        df = df.rename(columns={"Invoice": "InvoiceNo", "Price": "UnitPrice",
                                "Customer ID": "CustomerID"})
    return df

def test_two_sheet_excel_uci_names():
    with tempfile.TemporaryDirectory() as d:
        with pd.ExcelWriter(os.path.join(d, "online_retail_II.xlsx")) as w:
            _fixture().iloc[:2].to_excel(w, sheet_name="Year 2009-2010", index=False)
            _fixture().iloc[2:].to_excel(w, sheet_name="Year 2010-2011", index=False)
        df = load_raw_data(data_dir=d, try_download=False)
        assert list(df.columns) == REQUIRED_COLUMNS
        assert len(df) == 4                      # both sheets stacked
        s = dataset_summary(df)
        assert s["exact_duplicate_rows"] == 1 and s["cancelled_invoice_rows"] == 1

def test_csv_kaggle_names():
    with tempfile.TemporaryDirectory() as d:
        _fixture(uci_names=False).to_csv(os.path.join(d, "data.csv"), index=False)
        df = load_raw_data(data_dir=d, try_download=False)
        assert list(df.columns) == REQUIRED_COLUMNS

def test_describe_columns():
    t = describe_columns(load_raw_data.__globals__["standardize_columns"](_fixture()))
    assert {"dtype", "missing_%", "meaning"} <= set(t.columns)
    assert t.loc[t.column == "CustomerID", "missing"].iloc[0] == 2

def test_missing_file_gives_clear_error():
    with tempfile.TemporaryDirectory() as d:
        try:
            load_raw_data(data_dir=d, try_download=False)
        except FileNotFoundError as e:
            assert "data/" in str(e); return
        raise AssertionError("expected FileNotFoundError")

def test_wrong_file_rejected():
    with tempfile.TemporaryDirectory() as d:
        pd.DataFrame({"a": [1]}).to_csv(os.path.join(d, "x.csv"), index=False)
        try:
            load_raw_data(data_dir=d, try_download=False)
        except ValueError as e:
            assert "Missing columns" in str(e); return
        raise AssertionError("expected ValueError")

if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("PASS", name)
