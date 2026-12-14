"""
data_preprocessing.py
=====================
Stage 1 : dataset loading and dataset understanding.
Stage 2 : data cleaning (clean_data and helper functions, further below).

The real dataset is UCI "Online Retail II":
https://archive.ics.uci.edu/dataset/502/online+retail+ii

The loader supports three ways to get the data (tried in this order):
  1. A local file already in the data/ folder.
  2. Automatic download from the UCI repository.
  3. A manual file that the student uploads (Colab) or places in data/.
"""

import io
import os
import json
import zipfile
import urllib.request

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------
UCI_ZIP_URL = "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"
DATA_DIR = "data"

# Names that the raw files can use  ->  the names we use in the project.
# (The UCI Excel file uses "Invoice", "Price", "Customer ID".
#  Some Kaggle copies use "InvoiceNo", "UnitPrice", "CustomerID".)
COLUMN_MAP = {
    "Invoice": "Invoice",
    "InvoiceNo": "Invoice",
    "StockCode": "StockCode",
    "Description": "Description",
    "Quantity": "Quantity",
    "InvoiceDate": "InvoiceDate",
    "Price": "UnitPrice",
    "UnitPrice": "UnitPrice",
    "Customer ID": "CustomerID",
    "CustomerID": "CustomerID",
    "Country": "Country",
}

REQUIRED_COLUMNS = [
    "Invoice", "StockCode", "Description", "Quantity",
    "InvoiceDate", "UnitPrice", "CustomerID", "Country",
]

# Plain-English description of every column (used by the notebook and report)
COLUMN_DESCRIPTIONS = {
    "Invoice": "Invoice number (nominal). A 6-digit number per transaction. "
               "If it starts with the letter 'C' the invoice is a cancellation.",
    "StockCode": "Product (item) code (nominal). A 5-digit number per product.",
    "Description": "Product name (text).",
    "Quantity": "Number of units of the product in the invoice line (integer). "
                "Negative values usually mean returns/cancellations.",
    "InvoiceDate": "Date and time when the invoice was created (datetime).",
    "UnitPrice": "Price of ONE unit in pounds sterling (float).",
    "CustomerID": "Customer number (nominal). 5-digit number; missing for "
                  "many rows (guest checkouts / not recorded).",
    "Country": "Country where the customer lives (nominal).",
}


# ----------------------------------------------------------------------
# Loading helpers
# ----------------------------------------------------------------------
def _read_excel_all_sheets(source):
    """Read every sheet of an Excel file and stack them into one DataFrame.
    The UCI file has two sheets: 'Year 2009-2010' and 'Year 2010-2011'."""
    sheets = pd.read_excel(source, sheet_name=None, engine="openpyxl")
    return pd.concat(sheets.values(), ignore_index=True)


def _read_any_file(path_or_buffer, filename):
    """Read .xlsx / .xls / .csv (also a .zip that contains one of them)."""
    name = filename.lower()
    if name.endswith((".xlsx", ".xls")):
        return _read_excel_all_sheets(path_or_buffer)
    if name.endswith(".csv"):
        # latin-1 is safe for this dataset (it has a few special characters)
        return pd.read_csv(path_or_buffer, encoding="latin-1")
    raise ValueError(f"Unsupported file type: {filename}. Use .xlsx or .csv")


def standardize_columns(df):
    """Rename columns to the project names and check nothing is missing."""
    df = df.rename(columns={c: COLUMN_MAP[c] for c in df.columns if c in COLUMN_MAP})
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(
            f"The file does not look like Online Retail II. Missing columns: {missing}. "
            f"Columns found: {list(df.columns)}"
        )
    return df[REQUIRED_COLUMNS].copy()


def download_uci_dataset(data_dir=DATA_DIR, url=UCI_ZIP_URL, timeout=120):
    """Download the zip from UCI, extract the Excel file into data_dir.
    Returns the path of the extracted file. Raises an error if it fails."""
    os.makedirs(data_dir, exist_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        zip_bytes = response.read()
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        data_files = [n for n in zf.namelist() if n.lower().endswith((".xlsx", ".csv"))]
        if not data_files:
            raise ValueError("The downloaded zip contains no .xlsx or .csv file.")
        zf.extract(data_files[0], data_dir)
        return os.path.join(data_dir, data_files[0])


def find_local_dataset(data_dir=DATA_DIR):
    """Return the path of the first .xlsx/.csv in data_dir (or None)."""
    if not os.path.isdir(data_dir):
        return None
    for name in sorted(os.listdir(data_dir)):
        if name.lower().endswith((".xlsx", ".csv")) and not name.startswith("~"):
            return os.path.join(data_dir, name)
    return None


def load_raw_data(data_dir=DATA_DIR, file_path=None, try_download=True):
    """
    Load the raw Online Retail II data.

    Order: explicit file_path -> local file in data_dir -> UCI download.
    Raises FileNotFoundError with clear instructions if everything fails
    (so the notebook can switch to the manual upload cell).
    """
    # 1) explicit path or a file that is already in data/
    path = file_path or find_local_dataset(data_dir)

    # 2) try the automatic download
    if path is None and try_download:
        try:
            print("No local file found. Downloading from UCI ...")
            path = download_uci_dataset(data_dir)
            print("Downloaded:", path)
        except Exception as error:  # network blocked, UCI down, ...
            print("Automatic download failed:", error)

    if path is None:
        raise FileNotFoundError(
            "Dataset not found. Download 'online+retail+ii.zip' from "
            "https://archive.ics.uci.edu/dataset/502/online+retail+ii , "
            "unzip it, and put online_retail_II.xlsx inside the data/ folder "
            "(in Colab: use the manual upload cell)."
        )

    print("Reading:", path)
    df = _read_any_file(path, os.path.basename(path))
    return standardize_columns(df)


def load_uploaded_file(uploaded_name, data_dir=DATA_DIR):
    """Load a file that was uploaded manually (Colab files.upload())."""
    return standardize_columns(_read_any_file(uploaded_name, uploaded_name))


# ----------------------------------------------------------------------
# Dataset understanding (Stage 1 outputs)
# ----------------------------------------------------------------------
def describe_columns(df):
    """Table with: column, data type, non-null count, missing %, unique values,
    and the plain-English meaning of the column."""
    table = pd.DataFrame({
        "column": df.columns,
        "dtype": [str(t) for t in df.dtypes],
        "non_null": df.notna().sum().values,
        "missing": df.isna().sum().values,
        "missing_%": (df.isna().mean().values * 100).round(2),
        "unique_values": df.nunique().values,
    })
    table["meaning"] = table["column"].map(COLUMN_DESCRIPTIONS)
    return table


def dataset_summary(df):
    """Small dictionary of headline facts about the raw data (all computed)."""
    dates = pd.to_datetime(df["InvoiceDate"], errors="coerce")
    return {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "unique_invoices": int(df["Invoice"].nunique()),
        "unique_products": int(df["StockCode"].nunique()),
        "unique_customers": int(df["CustomerID"].nunique()),
        "countries": int(df["Country"].nunique()),
        "first_date": str(dates.min()),
        "last_date": str(dates.max()),
        "exact_duplicate_rows": int(df.duplicated().sum()),
        "cancelled_invoice_rows": int(df["Invoice"].astype(str).str.startswith("C").sum()),
    }


# ======================================================================
# STAGE 2 : DATA CLEANING
# ======================================================================
# A real product code starts with 5 digits (e.g. 85123A, 22139, 79323LP).
# Codes such as POST, D, M, DOT, BANK CHARGES, AMAZONFEE, ADJUST, TEST001 ...
# are services/fees/adjustments, not products.
PRODUCT_CODE_PATTERN = r"^\d{5}"

CLEAN_DIR = os.path.join(DATA_DIR, "processed")


def missing_value_table(df):
    """Number and percentage of missing values per column."""
    table = pd.DataFrame({
        "missing": df.isna().sum(),
        "missing_%": (df.isna().mean() * 100).round(2),
    })
    table.index.name = "column"
    return table.reset_index()


def _standardize_types(df):
    """Convert every column to its proper type. Impossible values become NaN."""
    df = df.copy()
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
    df["Quantity"] = pd.to_numeric(df["Quantity"], errors="coerce")
    df["UnitPrice"] = pd.to_numeric(df["UnitPrice"], errors="coerce")
    df["CustomerID"] = pd.to_numeric(df["CustomerID"], errors="coerce").astype("Int64")
    return df


def _clean_text_columns(df):
    """Strip spaces and unify capitalisation (so '85123a' == '85123A')."""
    df = df.copy()
    df["Invoice"] = (df["Invoice"].astype(str).str.strip()
                     .str.replace(r"\.0$", "", regex=True))
    df["StockCode"] = (df["StockCode"].astype(str).str.strip()
                       .str.replace(r"\.0$", "", regex=True).str.upper())
    df["Country"] = df["Country"].astype(str).str.strip()
    df["Description"] = df["Description"].astype("string").str.strip().str.upper()
    return df


def investigate_raw_data(raw_df):
    """Count every data-quality problem BEFORE cleaning (nothing is removed).
    Returns a table: problem | rows | % of rows."""
    df = _clean_text_columns(_standardize_types(raw_df))
    is_cancel = df["Invoice"].str.startswith("C")
    is_other_letter = ~is_cancel & ~df["Invoice"].str.fullmatch(r"\d+")
    is_product = df["StockCode"].str.match(PRODUCT_CODE_PATTERN)
    problems = {
        "Exact duplicate rows": df.duplicated().sum(),
        "Missing CustomerID": df["CustomerID"].isna().sum(),
        "Missing Description": df["Description"].isna().sum(),
        "Invalid / unreadable InvoiceDate": df["InvoiceDate"].isna().sum(),
        "Cancelled invoices (Invoice starts with 'C')": is_cancel.sum(),
        "Other invoice letters (e.g. 'A' = bad-debt adjustment)": is_other_letter.sum(),
        "Non-product StockCode (POST, D, M, BANK CHARGES ...)": (~is_product).sum(),
        "Quantity <= 0 (all rows)": (df["Quantity"] <= 0).sum(),
        "Quantity <= 0 and NOT a cancellation": ((df["Quantity"] <= 0) & ~is_cancel).sum(),
        "UnitPrice = 0": (df["UnitPrice"] == 0).sum(),
        "UnitPrice < 0": (df["UnitPrice"] < 0).sum(),
    }
    table = pd.DataFrame({"problem": list(problems.keys()),
                          "rows": [int(v) for v in problems.values()]})
    table["% of rows"] = (table["rows"] / len(df) * 100).round(2)
    return table


def non_product_code_table(df_before_filter, top=30):
    """Which non-product StockCodes were excluded? (rows, units, money)"""
    mask = ~df_before_filter["StockCode"].str.match(PRODUCT_CODE_PATTERN)
    t = df_before_filter[mask].copy()
    t["Value"] = t["Quantity"] * t["UnitPrice"]
    out = (t.groupby("StockCode")
             .agg(rows=("Invoice", "size"),
                  example_description=("Description", "first"),
                  total_value=("Value", "sum"))
             .sort_values("rows", ascending=False).head(top).reset_index())
    out["total_value"] = out["total_value"].round(2)
    return out


def build_product_lookup(df):
    """One description per StockCode = the most frequent one.
    (The same product code sometimes has several spellings.)"""
    counts = (df.dropna(subset=["Description"])
                .groupby(["StockCode", "Description"]).size()
                .reset_index(name="n")
                .sort_values(["StockCode", "n", "Description"],
                             ascending=[True, False, True])
                .drop_duplicates("StockCode"))
    return counts.set_index("StockCode")["Description"]


def add_date_features(df):
    """Date-related features used in EDA and sales analysis."""
    df = df.copy()
    d = df["InvoiceDate"]
    df["Date"] = d.dt.normalize()
    df["Year"] = d.dt.year
    df["Month"] = d.dt.month
    df["YearMonth"] = d.dt.strftime("%Y-%m")
    df["Week"] = d.dt.isocalendar().week.astype(int)
    df["DayOfWeek"] = d.dt.dayofweek            # 0 = Monday
    df["DayName"] = d.dt.day_name()
    df["Hour"] = d.dt.hour
    return df


def outlier_summary(df, columns=("Quantity", "UnitPrice", "TotalPrice")):
    """Describe outliers with the IQR rule (Q3 + 1.5*IQR) and high percentiles."""
    rows = []
    for c in columns:
        s = df[c]
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        upper = q3 + 1.5 * (q3 - q1)
        rows.append({
            "column": c, "min": s.min(), "median": s.median(), "mean": round(s.mean(), 2),
            "Q3": q3, "IQR_upper_fence": round(upper, 2),
            "rows_above_fence": int((s > upper).sum()),
            "%_above_fence": round((s > upper).mean() * 100, 2),
            "p99": s.quantile(0.99), "p99.9": s.quantile(0.999), "max": s.max(),
        })
    return pd.DataFrame(rows)


def flag_extreme_lines(df, quantile=0.999, thresholds=None):
    """
    Flag (do NOT delete) extreme invoice lines.
    A line is 'extreme' if Quantity, UnitPrice or TotalPrice is above the given
    percentile. Thresholds are computed once on the cleaned data and returned,
    so they can be saved and reused (same rule everywhere).
    """
    df = df.copy()
    if thresholds is None:
        thresholds = {c: float(df[c].quantile(quantile))
                      for c in ("Quantity", "UnitPrice", "TotalPrice")}
        thresholds["quantile"] = quantile
    df["IsExtremeLine"] = ((df["Quantity"] > thresholds["Quantity"]) |
                           (df["UnitPrice"] > thresholds["UnitPrice"]) |
                           (df["TotalPrice"] > thresholds["TotalPrice"]))
    return df, thresholds


def outlier_sensitivity(df):
    """How much revenue depends on the flagged extreme lines?"""
    total = float(df["TotalPrice"].sum())
    extreme = float(df.loc[df["IsExtremeLine"], "TotalPrice"].sum())
    return {"total_revenue": round(total, 2),
            "revenue_of_extreme_lines": round(extreme, 2),
            "extreme_lines": int(df["IsExtremeLine"].sum()),
            "share_of_revenue_%": round(extreme / total * 100, 2) if total else 0.0}


def flag_reversed_sales(sales_df, cancel_df):
    """
    Find sale lines that were later CANCELLED IN FULL.

    The cleaning step moves 'C...' invoices out of the sales table, but the original
    sale line stays. If the customer bought 74,215 units and cancelled exactly 74,215
    units later, the sale never really happened - counting it inflates revenue,
    best-seller rankings and the Monetary value in RFM.

    Matching rule (one cancellation reverses at most one sale, and vice versa):
      same CustomerID + same StockCode + cancelled quantity == sold quantity,
      sale date <= cancellation date; the MOST RECENT unmatched sale is chosen.
    Guest lines (no CustomerID) cannot be matched safely and are never flagged.
    Partial returns (a different quantity) are NOT flagged: they stay as real sales and
    belong to the cancellation analysis.

    Returns a boolean Series aligned with sales_df.index (True = fully reversed sale).
    """
    flag = pd.Series(False, index=sales_df.index)
    if len(cancel_df) == 0 or len(sales_df) == 0:
        return flag
    sales = sales_df[sales_df["CustomerID"].notna()]
    cancels = cancel_df[cancel_df["CustomerID"].notna()].sort_values("InvoiceDate")
    if len(sales) == 0 or len(cancels) == 0:
        return flag

    # sale lines per (customer, product, quantity), oldest first
    pool = {}
    for idx, cust, code, qty, when in zip(sales.index, sales["CustomerID"], sales["StockCode"],
                                          sales["Quantity"], sales["InvoiceDate"]):
        pool.setdefault((cust, code, int(qty)), []).append((when, idx))
    for lst in pool.values():
        lst.sort(key=lambda x: x[0])

    matched = []
    for cust, code, qty, when in zip(cancels["CustomerID"], cancels["StockCode"],
                                     cancels["Quantity"], cancels["InvoiceDate"]):
        lst = pool.get((cust, code, int(abs(qty))))
        if not lst:
            continue
        # most recent unmatched sale that is not after the cancellation
        for k in range(len(lst) - 1, -1, -1):
            if lst[k][0] <= when:
                matched.append(lst.pop(k)[1])
                break
    flag.loc[matched] = True
    return flag


def clean_data(raw_df, extreme_quantile=0.999, verbose=True):
    """
    Full cleaning pipeline.

    Returns (clean_df, cancel_df, report)
      clean_df  : valid SALES lines (guest purchases kept, CustomerID may be <NA>)
      cancel_df : cancellation lines of real products (kept for analysis, not deleted)
      report    : dict with 'steps' table, 'excluded_codes', 'counts', 'outlier_thresholds'
    """
    steps = []

    def log(name, before, after, reason):
        steps.append({"step": name, "rows_removed": int(before - after),
                      "rows_remaining": int(after), "decision": reason})

    n_raw = len(raw_df)
    steps.append({"step": "0. Raw data", "rows_removed": 0,
                  "rows_remaining": n_raw, "decision": "Starting point"})
    df = _standardize_types(raw_df)

    # 1. Unreadable key values
    before = len(df)
    df = df.dropna(subset=["Invoice", "StockCode", "InvoiceDate", "Quantity", "UnitPrice", "Country"])
    log("1. Invalid/missing key fields", before, len(df),
        "Rows without a readable date, quantity, price, invoice, product or country cannot be analysed.")
    df = _clean_text_columns(df)

    # 2. Duplicates
    before = len(df)
    df = df.drop_duplicates()
    log("2. Exact duplicate rows", before, len(df),
        "Identical rows are treated as double-entered lines; the first copy is kept.")

    # 3. Cancellations -> separate table
    before = len(df)
    is_cancel = df["Invoice"].str.startswith("C")
    cancel_raw = df[is_cancel].copy()
    df = df[~is_cancel]
    log("3. Cancelled invoices ('C...')", before, len(df),
        "Cancellations are not sales. They are moved to cancel_df (kept for cancellation analysis).")

    # 4. Other invoice letters
    before = len(df)
    df = df[df["Invoice"].str.fullmatch(r"\d+")]
    log("4. Non-numeric invoices (e.g. 'A')", before, len(df),
        "Invoices starting with other letters are accounting adjustments (bad debt), not purchases.")

    # 5. Non-product stock codes
    before = len(df)
    excluded_codes = non_product_code_table(df)
    df = df[df["StockCode"].str.match(PRODUCT_CODE_PATTERN)]
    log("5. Non-product StockCodes", before, len(df),
        "Postage, discounts, fees, manual entries and test codes are not products; they would pollute product analysis and baskets.")

    # 6. Quantity
    before = len(df)
    df = df[df["Quantity"] > 0]
    log("6. Quantity <= 0 (not cancellations)", before, len(df),
        "Negative quantity outside a cancellation invoice = stock adjustment / damaged goods, not a sale.")

    # 7. Unit price
    before = len(df)
    df = df[df["UnitPrice"] > 0]
    log("7. UnitPrice <= 0", before, len(df),
        "A price of 0 or below is a free item or an adjustment; it carries no revenue information.")

    # Unify product descriptions, then drop lines still without a name
    lookup = build_product_lookup(df)
    n_codes_multi_desc = int((df.dropna(subset=["Description"])
                                .groupby("StockCode")["Description"].nunique() > 1).sum())
    n_missing_desc_before = int(df["Description"].isna().sum())
    df["Description"] = df["StockCode"].map(lookup)
    before = len(df)
    df = df.dropna(subset=["Description"])
    log("8. No description for the StockCode anywhere", before, len(df),
        f"{n_missing_desc_before} lines had no description; those whose code has a name elsewhere were filled from the product lookup.")

    # Unifying descriptions can make two different-looking rows identical
    # (e.g. same line with a different spelling, or with a missing description).
    before = len(df)
    df = df.drop_duplicates()
    log("9. Duplicates revealed after unifying descriptions", before, len(df),
        "Lines that differed only by description spelling/missing name are the same line entered twice; first copy kept.")

    # Missing CustomerID is NOT removed
    steps.append({"step": "10. Missing CustomerID", "rows_removed": 0,
                  "rows_remaining": len(df),
                  "decision": "KEPT. Guest orders are valid sales/baskets. They are only excluded from RFM and clustering."})

    # Features
    df = df.copy()
    df["TotalPrice"] = (df["Quantity"] * df["UnitPrice"]).round(2)
    df = add_date_features(df)
    df, thresholds = flag_extreme_lines(df, quantile=extreme_quantile)
    df = df.sort_values("InvoiceDate").reset_index(drop=True)

    # Cancellation table (real products only, same text cleaning)
    cancel_df = cancel_raw[cancel_raw["StockCode"].str.match(PRODUCT_CODE_PATTERN)].copy()
    cancel_df["Description"] = cancel_df["StockCode"].map(lookup).fillna(cancel_df["Description"])
    cancel_df["TotalPrice"] = (cancel_df["Quantity"] * cancel_df["UnitPrice"]).round(2)
    cancel_df = cancel_df.reset_index(drop=True)

    # Sales that were later cancelled in full (flagged, not deleted)
    df["IsReversed"] = flag_reversed_sales(df, cancel_df)
    n_rev = int(df["IsReversed"].sum())
    rev_value = float(df.loc[df["IsReversed"], "TotalPrice"].sum())
    steps.append({"step": "11. Sales cancelled in full later", "rows_removed": 0,
                  "rows_remaining": len(df),
                  "decision": f"FLAGGED (IsReversed), not deleted: {n_rev} sale lines worth {rev_value:,.2f} "
                              "were cancelled with the same customer/product/quantity. "
                              "Analyses of sales, products and RFM use only lines with IsReversed == False."})

    report = {
        "steps": pd.DataFrame(steps),
        "excluded_codes": excluded_codes,
        "outlier_thresholds": thresholds,
        "counts": {
            "rows_before": n_raw,
            "rows_after": int(len(df)),
            "rows_removed": int(n_raw - len(df)),
            "cancellation_rows_kept_separately": int(len(cancel_df)),
            "fully_reversed_sale_lines": n_rev,
            "fully_reversed_sale_value": round(rev_value, 2),
            "rows_without_customer_id": int(df["CustomerID"].isna().sum()),
            "stockcodes_with_several_descriptions": n_codes_multi_desc,
            "unique_customers": int(df["CustomerID"].nunique()),
            "unique_products": int(df["StockCode"].nunique()),
            "unique_invoices": int(df["Invoice"].nunique()),
        },
    }
    if verbose:
        print(f"Rows before cleaning: {n_raw:,}")
        print(f"Rows after cleaning : {len(df):,}")
    return df, cancel_df, report


def validate_clean_data(df):
    """Final check for remaining problems. Returns (table, all_passed)."""
    base_cols = ["Invoice", "StockCode", "Description", "Quantity",
                 "InvoiceDate", "UnitPrice", "CustomerID", "Country"]
    checks = {
        "No missing values in key columns (CustomerID excluded)":
            int(df[["Invoice", "StockCode", "Description", "Quantity",
                    "InvoiceDate", "UnitPrice", "Country"]].isna().sum().sum()) == 0,
        "All Quantity > 0": bool((df["Quantity"] > 0).all()),
        "All UnitPrice > 0": bool((df["UnitPrice"] > 0).all()),
        "No exact duplicate rows": int(df[base_cols].duplicated().sum()) == 0,
        "InvoiceDate is datetime": pd.api.types.is_datetime64_any_dtype(df["InvoiceDate"]),
        "No cancelled invoices ('C')": not df["Invoice"].str.startswith("C").any(),
        "All invoice numbers are numeric": bool(df["Invoice"].str.fullmatch(r"\d+").all()),
        "All StockCodes are product codes": bool(df["StockCode"].str.match(PRODUCT_CODE_PATTERN).all()),
        "One description per StockCode": bool((df.groupby("StockCode")["Description"].nunique() == 1).all()),
        "TotalPrice = Quantity x UnitPrice": bool(np.allclose(df["TotalPrice"], df["Quantity"] * df["UnitPrice"], atol=0.01)),
    }
    table = pd.DataFrame({"check": list(checks.keys()),
                          "passed": [bool(v) for v in checks.values()]})
    return table, bool(table["passed"].all())


def save_cleaned_data(clean_df, cancel_df, report, out_dir=CLEAN_DIR):
    """Save cleaned tables (parquet) and the cleaning report (json)."""
    os.makedirs(out_dir, exist_ok=True)
    clean_df.to_parquet(os.path.join(out_dir, "cleaned_transactions.parquet"), index=False)
    cancel_df.to_parquet(os.path.join(out_dir, "cancellations.parquet"), index=False)
    saved = {
        "counts": report["counts"],
        "outlier_thresholds": report["outlier_thresholds"],
        "steps": report["steps"].to_dict(orient="records"),
        "excluded_codes": report["excluded_codes"].to_dict(orient="records"),
    }
    with open(os.path.join(out_dir, "cleaning_report.json"), "w") as f:
        json.dump(saved, f, indent=2, default=str)
    return out_dir
