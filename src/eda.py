"""
eda.py  -  Stage 3: Exploratory Data Analysis
=============================================
Three layers (kept simple on purpose):

1. build_eda_tables(clean_df)  -> small summary tables (pandas groupby)
2. plot_*(table)               -> one Plotly figure per chart (13 charts)
3. eda_findings(tables)        -> sentences with numbers COMPUTED from the tables
                                  (nothing is typed by hand, so nothing can be invented)

The tables are saved to data/processed/eda/ so the Streamlit app can draw the
same charts WITHOUT loading the 800k-row cleaned dataset.
"""

import calendar
import json
import math
import os

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

EDA_DIR = os.path.join("data", "processed", "eda")
TEMPLATE = "plotly_white"
DAY_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
CORR_COLUMNS = ["Quantity", "UnitPrice", "TotalPrice", "Hour", "DayOfWeek", "Month"]

# (key, chart title) - 13 distinct charts
EDA_CHARTS = [
    ("monthly", "Monthly revenue trend"),
    ("daily", "Daily revenue trend"),
    ("best", "Top 10 best-selling products"),
    ("least", "Top 10 least-selling products"),
    ("country_revenue", "Top countries by revenue"),
    ("country_invoices", "Transactions (invoices) by country"),
    ("customer_orders", "Customer purchasing activity (orders per customer)"),
    ("quantity", "Distribution of quantities per invoice line"),
    ("price", "Distribution of unit prices"),
    ("invoice_revenue", "Revenue distribution (value per invoice)"),
    ("correlation", "Correlation heatmap of numerical features"),
    ("customer_spend", "Customer spending distribution"),
    ("weekday_hour", "Sales by weekday and hour"),
]


def money(x):
    return f"£{x:,.0f}"


# ======================================================================
# 1. TABLES
# ======================================================================
def log_histogram(values, bins=40):
    """Histogram with equal-width bins on a log10 scale (for skewed data)."""
    v = pd.Series(values).dropna().astype(float)
    v = v[v > 0]
    if v.min() == v.max():
        edges = np.array([v.min() * 0.9, v.min() * 1.1])
    else:
        edges = np.logspace(np.log10(v.min()), np.log10(v.max()), bins + 1)
        edges[0], edges[-1] = v.min(), v.max()   # float rounding must not drop the min/max value
    counts, _ = np.histogram(v, bins=edges)
    return pd.DataFrame({"bin_left": edges[:-1], "bin_right": edges[1:], "count": counts})


def build_eda_tables(df):
    """Create every summary table used by the EDA charts and the dashboard."""
    t = {}
    # Sales that were later cancelled in full never really happened -> excluded here.
    n_reversed, reversed_value = 0, 0.0
    if "IsReversed" in df.columns:
        n_reversed = int(df["IsReversed"].sum())
        reversed_value = round(float(df.loc[df["IsReversed"], "TotalPrice"].sum()), 2)
        df = df[~df["IsReversed"]]
    data_start, data_end = df["Date"].min(), df["Date"].max()

    # --- monthly (flag months that the data covers only partly) ---
    monthly = (df.groupby("YearMonth")
                 .agg(revenue=("TotalPrice", "sum"), invoices=("Invoice", "nunique"),
                      customers=("CustomerID", "nunique"), units=("Quantity", "sum"),
                      trading_days=("Date", "nunique"))
                 .reset_index())
    first_day = pd.to_datetime(monthly["YearMonth"] + "-01")
    last_day = first_day + pd.offsets.MonthEnd(0)
    monthly["is_partial"] = ((first_day < data_start) & (last_day >= data_start)) | (last_day > data_end)
    monthly["revenue"] = monthly["revenue"].round(2)
    t["monthly"] = monthly

    # --- daily ---
    daily = (df.groupby("Date")
               .agg(revenue=("TotalPrice", "sum"), invoices=("Invoice", "nunique"))
               .reset_index())
    daily["revenue"] = daily["revenue"].round(2)
    daily["revenue_7day_avg"] = daily["revenue"].rolling(7, min_periods=1).mean().round(2)
    t["daily"] = daily

    # --- products: units sold / transactions containing the product / revenue ---
    t["product_stats"] = (df.groupby("StockCode")
                            .agg(Description=("Description", "first"),
                                 units=("Quantity", "sum"),
                                 invoices=("Invoice", "nunique"),
                                 revenue=("TotalPrice", "sum"))
                            .reset_index())
    t["product_stats"]["revenue"] = t["product_stats"]["revenue"].round(2)

    # --- countries ---
    t["country"] = (df.groupby("Country")
                      .agg(revenue=("TotalPrice", "sum"), invoices=("Invoice", "nunique"),
                           customers=("CustomerID", "nunique"), units=("Quantity", "sum"))
                      .reset_index())
    t["country"]["revenue"] = t["country"]["revenue"].round(2)

    # --- customers (only rows that have a CustomerID) ---
    known = df[df["CustomerID"].notna()]
    t["customer"] = (known.groupby("CustomerID")
                          .agg(orders=("Invoice", "nunique"), units=("Quantity", "sum"),
                               spend=("TotalPrice", "sum"), products=("StockCode", "nunique"))
                          .reset_index())
    t["customer"]["spend"] = t["customer"]["spend"].round(2)

    # --- invoices (one row per basket / transaction) ---
    t["invoice"] = (df.groupby("Invoice")
                      .agg(InvoiceDate=("InvoiceDate", "first"), CustomerID=("CustomerID", "first"),
                           Country=("Country", "first"), lines=("StockCode", "size"),
                           units=("Quantity", "sum"), revenue=("TotalPrice", "sum"))
                      .reset_index())
    t["invoice"]["revenue"] = t["invoice"]["revenue"].round(2)

    # --- weekday x hour ---
    t["weekday_hour"] = (df.groupby(["DayName", "Hour"])
                           .agg(revenue=("TotalPrice", "sum"), invoices=("Invoice", "nunique"))
                           .reset_index())
    t["weekday_hour"]["revenue"] = t["weekday_hour"]["revenue"].round(2)

    # --- histograms (log bins) ---
    t["quantity_hist"] = log_histogram(df["Quantity"])
    t["price_hist"] = log_histogram(df["UnitPrice"])
    t["invoice_revenue_hist"] = log_histogram(t["invoice"]["revenue"])
    t["customer_spend_hist"] = log_histogram(t["customer"]["spend"])

    # --- correlation (Spearman: robust to the heavy skew of retail data) ---
    t["correlation"] = df[CORR_COLUMNS].astype(float).corr(method="spearman").round(3)

    # --- headline numbers ---
    t["summary"] = {
        "total_revenue": round(float(df["TotalPrice"].sum()), 2),
        "reversed_lines_excluded": n_reversed,
        "reversed_value_excluded": reversed_value,
        "total_units": int(df["Quantity"].sum()),
        "invoice_lines": int(len(df)),
        "invoices": int(df["Invoice"].nunique()),
        "customers": int(known["CustomerID"].nunique()),
        "products": int(df["StockCode"].nunique()),
        "countries": int(df["Country"].nunique()),
        "date_start": str(data_start.date()),
        "date_end": str(data_end.date()),
        "quantity_median": float(df["Quantity"].median()),
        "price_median": float(df["UnitPrice"].median()),
        "invoice_revenue_median": float(t["invoice"]["revenue"].median()),
        "customer_spend_median": float(t["customer"]["spend"].median()),
    }
    return t


def save_eda_tables(tables, out_dir=EDA_DIR):
    os.makedirs(out_dir, exist_ok=True)
    for name, obj in tables.items():
        if name == "summary":
            with open(os.path.join(out_dir, "summary.json"), "w") as f:
                json.dump(obj, f, indent=2)
        elif name == "correlation":
            obj.to_csv(os.path.join(out_dir, "correlation.csv"))
        else:
            obj.to_csv(os.path.join(out_dir, f"{name}.csv"), index=False)
    return out_dir


def load_eda_tables(in_dir=EDA_DIR):
    """Read the saved tables back (used by the Streamlit app)."""
    if not os.path.isdir(in_dir):
        raise FileNotFoundError(f"EDA folder not found: {in_dir}. Run the notebook first.")
    t = {}
    for file in sorted(os.listdir(in_dir)):
        name, ext = os.path.splitext(file)
        path = os.path.join(in_dir, file)
        if file == "summary.json":
            with open(path) as f:
                t["summary"] = json.load(f)
        elif name == "correlation":
            t[name] = pd.read_csv(path, index_col=0)
        elif ext == ".csv":
            t[name] = pd.read_csv(path)
    for name, cols in (("daily", ["Date"]), ("invoice", ["InvoiceDate"])):
        if name in t:
            t[name][cols[0]] = pd.to_datetime(t[name][cols[0]])
    return t


# ======================================================================
# 2. CHARTS (each returns a Plotly figure with title + axis labels)
# ======================================================================
def _style(fig, title, xlabel, ylabel, height=450):
    fig.update_layout(title=title, xaxis_title=xlabel, yaxis_title=ylabel,
                      template=TEMPLATE, height=height, margin=dict(l=60, r=30, t=70, b=60))
    return fig


def plot_monthly_revenue(monthly):
    full = monthly[~monthly["is_partial"]]
    part = monthly[monthly["is_partial"]]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=monthly["YearMonth"], y=monthly["revenue"], mode="lines",
                             line=dict(color="#4C78A8"), name="Revenue", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=full["YearMonth"], y=full["revenue"], mode="markers",
                             marker=dict(color="#4C78A8", size=8), name="Complete month"))
    if len(part):
        fig.add_trace(go.Scatter(x=part["YearMonth"], y=part["revenue"], mode="markers",
                                 marker=dict(color="#E45756", size=10, symbol="diamond"),
                                 name="Partial month (data does not cover it fully)"))
    return _style(fig, "Monthly revenue (£)", "Month", "Revenue (£)")


def plot_daily_revenue(daily):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=daily["Date"], y=daily["revenue"], mode="lines",
                             line=dict(color="#BBBBBB", width=1), name="Daily revenue"))
    fig.add_trace(go.Scatter(x=daily["Date"], y=daily["revenue_7day_avg"], mode="lines",
                             line=dict(color="#4C78A8", width=2.5), name="7 trading-day average"))
    return _style(fig, "Daily revenue (trading days only)", "Date", "Revenue (£)")


def _short(text, n=38):
    text = str(text)
    return text if len(text) <= n else text[: n - 1] + "…"


def plot_best_selling(product_stats, n=10):
    top = product_stats.nlargest(n, "units").sort_values("units")
    fig = go.Figure(go.Bar(x=top["units"], y=top["Description"].map(_short), orientation="h",
                           marker_color="#4C78A8", customdata=top[["StockCode", "invoices", "revenue"]],
                           hovertemplate="%{y}<br>Units: %{x:,}<br>Code: %{customdata[0]}<br>"
                                         "Invoices: %{customdata[1]:,}<br>Revenue: £%{customdata[2]:,.0f}<extra></extra>"))
    return _style(fig, f"Top {n} best-selling products (by units sold)", "Units sold", "Product", 480)


def plot_least_selling(product_stats, n=10):
    low = (product_stats.sort_values(["units", "invoices", "Description"]).head(n)
           .sort_values("units", ascending=False))
    fig = go.Figure(go.Bar(x=low["units"], y=low["Description"].map(_short), orientation="h",
                           marker_color="#E45756", customdata=low[["StockCode", "invoices", "revenue"]],
                           hovertemplate="%{y}<br>Units: %{x:,}<br>Code: %{customdata[0]}<br>"
                                         "Invoices: %{customdata[1]:,}<br>Revenue: £%{customdata[2]:,.2f}<extra></extra>"))
    n_tied = int((product_stats["units"] == product_stats["units"].min()).sum())
    if n_tied > n:
        title = (f"{n} of {n_tied:,} products tied at the minimum of {int(low['units'].min()):,} unit(s) "
                 f"(sample: ordered by invoices, then name)")
    else:
        title = f"{n} least-selling products (lowest units; ties ordered by invoices)"
    fig = _style(fig, title, "Units sold", "Product", 480)
    fig.update_xaxes(tickformat=",d", rangemode="tozero",
                     **({"dtick": 1} if low["units"].max() <= 10 else {}))
    return fig


def plot_country_revenue(country, n=10):
    top = country.nlargest(n, "revenue").sort_values("revenue")
    fig = go.Figure(go.Bar(x=top["revenue"], y=top["Country"], orientation="h", marker_color="#4C78A8"))
    return _style(fig, f"Top {n} countries by revenue", "Revenue (£)", "Country", 450)


def plot_country_invoices(country, n=10):
    top = country.nlargest(n, "invoices").sort_values("invoices")
    fig = go.Figure(go.Bar(x=top["invoices"], y=top["Country"], orientation="h", marker_color="#54A24B"))
    return _style(fig, f"Top {n} countries by number of transactions (invoices)",
                  "Number of invoices", "Country", 450)


def plot_customer_orders(customer, cap=20):
    orders = customer["orders"].clip(upper=cap)
    counts = orders.value_counts().sort_index()
    labels = [f"{cap}+" if k == cap else str(k) for k in counts.index]
    fig = go.Figure(go.Bar(x=labels, y=counts.values, marker_color="#F58518"))
    return _style(fig, "How many orders does each customer place?",
                  f"Number of orders per customer (capped at {cap}+)", "Number of customers")


def _log_hist_figure(hist, title, xlabel, median=None, color="#4C78A8"):
    mid = np.sqrt(hist["bin_left"] * hist["bin_right"])
    xl = np.log10(mid)
    width = float(np.log10(hist["bin_right"].iloc[0]) - np.log10(hist["bin_left"].iloc[0]))
    fig = go.Figure(go.Bar(x=xl, y=hist["count"], width=width * 0.95, marker_color=color,
                           customdata=np.stack([hist["bin_left"], hist["bin_right"]], axis=1),
                           hovertemplate="From %{customdata[0]:,.2f} to %{customdata[1]:,.2f}"
                                         "<br>Count: %{y:,}<extra></extra>"))
    lo, hi = math.floor(np.log10(hist["bin_left"].min())), math.ceil(np.log10(hist["bin_right"].max()))
    ticks = list(range(lo, hi + 1))
    fig.update_xaxes(tickvals=ticks, ticktext=[f"{10.0 ** k:g}" for k in ticks])
    if median is not None and median > 0:
        fig.add_vline(x=float(np.log10(median)), line_dash="dash", line_color="#E45756",
                      annotation_text=f"median = {median:,.2f}", annotation_position="top right")
    return _style(fig, title, xlabel + " (log scale)", "Count")


def plot_quantity_distribution(hist, median=None):
    return _log_hist_figure(hist, "Distribution of quantity per invoice line",
                            "Quantity per line", median)


def plot_price_distribution(hist, median=None):
    return _log_hist_figure(hist, "Distribution of unit prices", "Unit price (£)", median, "#54A24B")


def plot_invoice_revenue_distribution(hist, median=None):
    return _log_hist_figure(hist, "Revenue distribution: value of each invoice",
                            "Invoice value (£)", median, "#B279A2")


def plot_customer_spend_distribution(hist, median=None):
    return _log_hist_figure(hist, "Customer spending distribution: total spend per customer",
                            "Total spend per customer (£)", median, "#F58518")


def plot_correlation(corr):
    fig = px.imshow(corr, text_auto=".2f", zmin=-1, zmax=1, color_continuous_scale="RdBu_r",
                    aspect="auto")
    return _style(fig, "Spearman correlation between numerical features", "Feature", "Feature", 480)


def plot_weekday_hour(weekday_hour):
    pivot = (weekday_hour.pivot_table(index="DayName", columns="Hour", values="revenue", aggfunc="sum")
             .reindex(DAY_ORDER).fillna(0))
    fig = px.imshow(pivot, aspect="auto", color_continuous_scale="Blues",
                    labels=dict(color="Revenue (£)"))
    return _style(fig, "Revenue by weekday and hour of day (zero = no sales recorded)",
                  "Hour of day", "Weekday", 420)


def make_chart(key, tables):
    """Return the figure for one chart key (used by notebook AND dashboard)."""
    s = tables["summary"]
    if key == "monthly": return plot_monthly_revenue(tables["monthly"])
    if key == "daily": return plot_daily_revenue(tables["daily"])
    if key == "best": return plot_best_selling(tables["product_stats"])
    if key == "least": return plot_least_selling(tables["product_stats"])
    if key == "country_revenue": return plot_country_revenue(tables["country"])
    if key == "country_invoices": return plot_country_invoices(tables["country"])
    if key == "customer_orders": return plot_customer_orders(tables["customer"])
    if key == "quantity": return plot_quantity_distribution(tables["quantity_hist"], s["quantity_median"])
    if key == "price": return plot_price_distribution(tables["price_hist"], s["price_median"])
    if key == "invoice_revenue":
        return plot_invoice_revenue_distribution(tables["invoice_revenue_hist"], s["invoice_revenue_median"])
    if key == "correlation": return plot_correlation(tables["correlation"])
    if key == "customer_spend":
        return plot_customer_spend_distribution(tables["customer_spend_hist"], s["customer_spend_median"])
    if key == "weekday_hour": return plot_weekday_hour(tables["weekday_hour"])
    raise KeyError(f"Unknown chart: {key}")


# ======================================================================
# 3. FINDINGS (sentences built from the real tables)
# ======================================================================
def eda_findings(t):
    """Return {chart_key: [sentence, ...]} - every number is computed here."""
    f = {}
    s = t["summary"]

    # data basis sentence (shown on the charts that cancellations would distort)
    basis = []
    if s.get("reversed_lines_excluded"):
        basis = [f"Net sales only: {s['reversed_lines_excluded']:,} sale lines worth {money(s['reversed_value_excluded'])} "
                 f"were cancelled in full later and are excluded."]

    # 1 monthly
    m = t["monthly"]
    full = m[~m["is_partial"]]
    out = []
    if len(full):
        peak, low = full.loc[full["revenue"].idxmax()], full.loc[full["revenue"].idxmin()]
        out.append(f"Highest-revenue complete month: {peak['YearMonth']} ({money(peak['revenue'])}); "
                   f"lowest: {low['YearMonth']} ({money(low['revenue'])}).")
        out.append("Top 3 complete months by revenue: " + ", ".join(full.nlargest(3, "revenue")["YearMonth"]) + ".")
    if m["is_partial"].any():
        out.append("Partial months (excluded from the peak/low statements): "
                   + ", ".join(m.loc[m["is_partial"], "YearMonth"]) + ".")
    years = sorted(set(full["YearMonth"].str[:4].astype(int)))
    if len(years) >= 2:
        ly, py = years[-1], years[-2]
        tmp = full.assign(y=full["YearMonth"].str[:4].astype(int), mo=full["YearMonth"].str[5:].astype(int))
        a = tmp[tmp["y"] == py].set_index("mo")["revenue"]
        b = tmp[tmp["y"] == ly].set_index("mo")["revenue"]
        common = a.index.intersection(b.index)
        if len(common):
            change = b[common].sum() / a[common].sum() - 1
            names = ", ".join(calendar.month_abbr[x] for x in common)
            out.append(f"Same complete months in {py} and {ly} ({names}): revenue changed by {change:+.1%}.")
    f["monthly"] = basis + out

    # 2 daily
    d = t["daily"]
    busiest = d.loc[d["revenue"].idxmax()]
    calendar_days = (d["Date"].max() - d["Date"].min()).days + 1
    f["daily"] = basis + [
        f"Busiest day: {busiest['Date'].date()} ({money(busiest['revenue'])}).",
        f"{len(d):,} trading days out of {calendar_days:,} calendar days ({calendar_days - len(d):,} days with no sales).",
        f"Average revenue on a trading day: {money(d['revenue'].mean())}; median: {money(d['revenue'].median())}.",
    ]

    # 3 best and 4 least
    p = t["product_stats"]
    total_units = p["units"].sum()
    top = p.nlargest(10, "units")
    best = top.iloc[0]
    by_rev = p.loc[p["revenue"].idxmax()]
    same = "the same product" if by_rev["StockCode"] == best["StockCode"] else f"a different product ({by_rev['Description']})"
    f["best"] = basis + [
        f"Best-selling product by units: {best['Description']} ({int(best['units']):,} units, {best['units'] / total_units:.2%} of all units).",
        f"The top 10 products make up {top['units'].sum() / total_units:.2%} of all units sold.",
        f"The highest-revenue product is {same}.",
    ]
    min_units = p["units"].min()
    f["least"] = [
        f"The lowest total is {int(min_units):,} unit(s); {int((p['units'] == min_units).sum()):,} products tie at that value.",
        f"{int((p['units'] <= 10).sum()):,} of {len(p):,} products sold 10 units or fewer in the whole period.",
        "Many products tie, so the 10 shown are ordered by units, then by number of invoices, then by name.",
    ]

    # 5 and 6 countries
    c = t["country"]
    c_rev = c.sort_values("revenue", ascending=False)
    total_rev = c["revenue"].sum()
    f["country_revenue"] = [
        f"{len(c)} countries; the top country is {c_rev.iloc[0]['Country']} with {c_rev.iloc[0]['revenue'] / total_rev:.1%} of revenue.",
        "Top 3 by revenue: " + ", ".join(c_rev.head(3)["Country"]) + f" ({c_rev.head(3)['revenue'].sum() / total_rev:.1%} together).",
        f"{int((c['revenue'] / total_rev < 0.01).sum())} countries each contribute less than 1% of revenue.",
    ]
    c_inv = c.sort_values("invoices", ascending=False)
    enough = c[c["invoices"] >= 20].copy()
    out = [f"{c_inv.iloc[0]['Country']} has the most transactions ({int(c_inv.iloc[0]['invoices']):,}, "
           f"{c_inv.iloc[0]['invoices'] / c['invoices'].sum():.1%} of all invoices)."]
    if len(enough):
        enough["aov"] = enough["revenue"] / enough["invoices"]
        best_aov = enough.loc[enough["aov"].idxmax()]
        out.append(f"Highest average invoice value among countries with at least 20 invoices: "
                   f"{best_aov['Country']} ({money(best_aov['aov'])}).")
    f["country_invoices"] = out

    # 7 customer orders
    cu = t["customer"]
    f["customer_orders"] = [
        f"{len(cu):,} customers with an ID; median {cu['orders'].median():.0f} orders, mean {cu['orders'].mean():.1f}, max {int(cu['orders'].max()):,}.",
        f"{(cu['orders'] == 1).mean():.1%} of customers ordered only once.",
    ]

    # 8, 9 quantity and price (percentiles from the histogram tables are approximate, so use stored medians)
    q = t["quantity_hist"]; pr = t["price_hist"]
    f["quantity"] = [
        f"Median quantity per line: {s['quantity_median']:,.0f}.",
        f"Quantities range from about {q['bin_left'].min():,.0f} to {q['bin_right'].max():,.0f} units per line "
        f"(the log scale is needed because a few lines are very large).",
    ]
    f["price"] = [
        f"Median unit price: £{s['price_median']:,.2f}.",
        f"Unit prices range from about £{pr['bin_left'].min():,.3f} to £{pr['bin_right'].max():,.2f}.",
    ]

    # 10 invoice revenue
    inv = t["invoice"]["revenue"]
    f["invoice_revenue"] = [
        f"Median invoice value {money(inv.median())}, mean {money(inv.mean())}, 95th percentile {money(inv.quantile(0.95))}, max {money(inv.max())}.",
        f"The mean is {inv.mean() / inv.median():.1f}x the median, which shows a right-skewed distribution (a few very large invoices).",
    ]

    # 11 correlation
    corr = t["correlation"]
    pairs = [(a, b, corr.loc[a, b]) for i, a in enumerate(corr.index) for b in corr.columns[i + 1:]]
    a, b, v = max(pairs, key=lambda x: abs(x[2]))
    weak = [f"{x}–{y}" for x, y, val in pairs if abs(val) < 0.1]
    f["correlation"] = [
        f"Strongest relationship: {a} and {b} (Spearman = {v:+.2f}). TotalPrice is calculated from Quantity x UnitPrice, so links with it are expected.",
        f"{len(weak)} of {len(pairs)} feature pairs have |correlation| < 0.10." if pairs else "",
        "Correlation shows association only, not causation.",
    ]

    # 12 customer spending
    spend = cu["spend"].sort_values(ascending=False).values
    n = len(spend)
    top10 = spend[: max(1, math.ceil(0.10 * n))].sum() / spend.sum()
    top20 = spend[: max(1, math.ceil(0.20 * n))].sum() / spend.sum()
    f["customer_spend"] = [
        f"Median customer spend {money(np.median(spend))}, mean {money(spend.mean())}.",
        f"The top 10% of customers account for {top10:.1%} of customer revenue; the top 20% account for {top20:.1%}.",
    ]

    # 13 weekday x hour
    wh = t["weekday_hour"]
    by_day = wh.groupby("DayName")["revenue"].sum()
    by_hour = wh.groupby("Hour")["revenue"].sum()
    missing = [d for d in DAY_ORDER if d not in by_day.index]
    out = [f"Highest-revenue weekday: {by_day.idxmax()} ({by_day.max() / by_day.sum():.1%} of revenue).",
           f"Highest-revenue hour: {int(by_hour.idxmax())}:00 ({by_hour.max() / by_hour.sum():.1%} of revenue).",
           f"Sales are recorded between {int(by_hour.index.min())}:00 and {int(by_hour.index.max())}:59."]
    out.append("Weekdays with no sales recorded: " + (", ".join(missing) if missing else "none") + ".")
    f["weekday_hour"] = out

    return {k: [x for x in v if x] for k, v in f.items()}
