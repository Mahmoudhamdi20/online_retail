"""
Stage 4 - customer-level feature engineering.

One row per customer, built ONLY from net sales:
  * guest lines (no CustomerID) are excluded - they cannot be linked to a person;
  * sale lines cancelled in full later (IsReversed == True) are excluded.

RFM = Recency (days since last purchase), Frequency (number of invoices),
Monetary (total spend).  Three extra features describe basket value, product
variety and how long the customer has been active.

The same `build_customer_features` + saved preprocessor are used by the notebook
AND the Streamlit app, so training and inference apply identical steps.
"""
import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

RFM_COLUMNS = ["Recency", "Frequency", "Monetary"]
EXTRA_COLUMNS = ["AvgOrderValue", "UniqueProducts", "ActiveSpanDays"]
EXTENDED_COLUMNS = RFM_COLUMNS + EXTRA_COLUMNS

PROCESSED_DIR = os.path.join("data", "processed")
MODEL_DIR = "models"


# ----------------------------------------------------------------------
# 1. Customer table
# ----------------------------------------------------------------------
def net_customer_sales(df):
    """Sales that can be used for customer analysis (known customer, not fully cancelled)."""
    d = df
    if "IsReversed" in d.columns:
        d = d[~d["IsReversed"]]
    return d[d["CustomerID"].notna()]


def get_snapshot_date(df):
    """Day after the last transaction in the WHOLE dataset (the 'today' of the analysis)."""
    return df["InvoiceDate"].max().normalize() + pd.Timedelta(days=1)


def build_customer_features(df, snapshot_date=None):
    """
    Return one row per customer with RFM and extra features.

    Recency        days between the snapshot date and the customer's last purchase (>= 1)
    Frequency      number of different invoices (orders)
    Monetary       total spend on net sales (GBP)
    AvgOrderValue  Monetary / Frequency
    UniqueProducts number of different StockCodes ever bought
    ActiveSpanDays days between first and last purchase (0 = bought on one day only)
    Country        country of the customer's most frequent invoice country
    """
    if snapshot_date is None:
        snapshot_date = get_snapshot_date(df)
    snapshot_date = pd.Timestamp(snapshot_date)
    sales = net_customer_sales(df)
    if len(sales) == 0:
        raise ValueError("No sales with a CustomerID: cannot build customer features.")

    g = sales.groupby("CustomerID")
    out = pd.DataFrame({
        "last": g["InvoiceDate"].max(),
        "first": g["InvoiceDate"].min(),
        "Frequency": g["Invoice"].nunique(),
        "Monetary": g["TotalPrice"].sum(),
        "UniqueProducts": g["StockCode"].nunique(),
        "Country": g["Country"].agg(lambda s: s.mode().iloc[0]),
    })
    out["Recency"] = (snapshot_date - out["last"].dt.normalize()).dt.days
    out["ActiveSpanDays"] = (out["last"].dt.normalize() - out["first"].dt.normalize()).dt.days
    out["Monetary"] = out["Monetary"].round(2)
    out["AvgOrderValue"] = (out["Monetary"] / out["Frequency"]).round(2)
    out = out.drop(columns=["last", "first"]).reset_index()
    out["CustomerID"] = out["CustomerID"].astype(int)
    cols = ["CustomerID"] + EXTENDED_COLUMNS + ["Country"]
    return out[cols].sort_values("CustomerID").reset_index(drop=True)


def check_customer_features(features):
    """Sanity checks used by the notebook and tests. Returns (table, all_passed)."""
    f = features
    checks = {
        "One row per customer": bool(f["CustomerID"].is_unique),
        "No missing values": int(f[EXTENDED_COLUMNS].isna().sum().sum()) == 0,
        "Recency >= 1 day": bool((f["Recency"] >= 1).all()),
        "Frequency >= 1": bool((f["Frequency"] >= 1).all()),
        "Monetary > 0": bool((f["Monetary"] > 0).all()),
        "ActiveSpanDays >= 0": bool((f["ActiveSpanDays"] >= 0).all()),
        "UniqueProducts >= 1": bool((f["UniqueProducts"] >= 1).all()),
    }
    table = pd.DataFrame({"check": list(checks), "passed": [bool(v) for v in checks.values()]})
    return table, bool(table["passed"].all())


# ----------------------------------------------------------------------
# 2. Skewness, transformation and scaling
# ----------------------------------------------------------------------
def skewness_table(features, columns=RFM_COLUMNS):
    """Skewness before and after log1p. Values near 0 = symmetric; > 1 = strongly right-skewed."""
    rows = []
    for c in columns:
        rows.append({"feature": c,
                     "skew_raw": round(float(features[c].skew()), 2),
                     "skew_after_log1p": round(float(np.log1p(features[c]).skew()), 2)})
    return pd.DataFrame(rows)


def make_preprocessor():
    """log1p (tames the heavy right skew) followed by standardisation (mean 0, std 1)."""
    return Pipeline([
        ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
        ("scale", StandardScaler()),
    ])


def fit_preprocessor(features, columns=RFM_COLUMNS):
    """Fit on the customer table and return (fitted pipeline, scaled DataFrame)."""
    pipe = make_preprocessor()
    scaled = pipe.fit_transform(features[list(columns)])
    return pipe, pd.DataFrame(scaled, columns=list(columns), index=features.index)


def apply_preprocessor(pipe, values, columns=RFM_COLUMNS):
    """Transform new customers with the SAVED pipeline (inference = training)."""
    if isinstance(values, dict):
        values = pd.DataFrame([values])
    return pipe.transform(values[list(columns)])


# ----------------------------------------------------------------------
# 3. Dimensionality reduction (compared with raw features in Stage 5/8)
# ----------------------------------------------------------------------
def pca_summary(scaled_df, n_components=None):
    """Explained variance per component and the loadings of each feature."""
    pca = PCA(n_components=n_components, random_state=42).fit(scaled_df)
    n = len(pca.explained_variance_ratio_)
    var = pd.DataFrame({
        "component": [f"PC{i + 1}" for i in range(n)],
        "explained_variance_%": (pca.explained_variance_ratio_ * 100).round(2),
        "cumulative_%": (np.cumsum(pca.explained_variance_ratio_) * 100).round(2),
    })
    loadings = pd.DataFrame(pca.components_.T, index=scaled_df.columns,
                            columns=var["component"]).round(3)
    return pca, var, loadings


# ----------------------------------------------------------------------
# 4. Save / load
# ----------------------------------------------------------------------
def save_customer_artifacts(features, pipe_rfm, pipe_extended, config,
                            data_dir=PROCESSED_DIR, model_dir=MODEL_DIR):
    """Small files only: they are committed to GitHub and loaded by the app."""
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)
    features.to_csv(os.path.join(data_dir, "customer_features.csv"), index=False)
    joblib.dump(pipe_rfm, os.path.join(model_dir, "preprocessor_rfm.joblib"))
    joblib.dump(pipe_extended, os.path.join(model_dir, "preprocessor_extended.joblib"))
    with open(os.path.join(model_dir, "rfm_config.json"), "w") as f:
        json.dump(config, f, indent=2, default=str)


def load_customer_artifacts(data_dir=PROCESSED_DIR, model_dir=MODEL_DIR):
    try:
        features = pd.read_csv(os.path.join(data_dir, "customer_features.csv"))
        pipe_rfm = joblib.load(os.path.join(model_dir, "preprocessor_rfm.joblib"))
        pipe_extended = joblib.load(os.path.join(model_dir, "preprocessor_extended.joblib"))
        with open(os.path.join(model_dir, "rfm_config.json")) as f:
            config = json.load(f)
    except FileNotFoundError as e:
        raise FileNotFoundError(f"{e}. Run notebook section 6 (Stage 4) first to create these files.") from e
    return features, pipe_rfm, pipe_extended, config
