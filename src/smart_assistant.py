"""
smart_assistant.py - Stage 10 (bonus): Smart Data Mining Assistant.
Transparent RULE-BASED assistant (no LLM, no API key): it detects the topic from keywords and answers ONLY from the
saved project tables, so it cannot invent numbers. Every answer names its source.
ctx = dict of tables: eda, segments, profile, names, prod, rules, items, algo, kmeans_eval, method
"""
import re
import pandas as pd

from .recommendations import RuleRecommender, popularity_ranking  # noqa: F401  (kept for clarity)


def _money(x):
    return f"£{x:,.0f}"


def _find_product(q, items):
    """Longest product name that appears inside the question (case-insensitive)."""
    q = q.lower()
    best = None
    for code, desc in zip(items["StockCode"], items["Description"]):
        d = str(desc).lower()
        if len(d) > 5 and d in q and (best is None or len(d) > len(best[1])):
            best = (code, d, desc)
    return best


def answer(question, ctx):
    """Returns (text, table or None, source)."""
    q = question.lower().strip()
    if not q:
        return "Ask me about sales, customers, segments, products, rules or recommendations.", None, "-"
    eda, seg, prof, names = ctx["eda"], ctx["segments"], ctx["profile"], ctx["names"]
    pn = prof.merge(names[["Cluster", "Segment"]], on="Cluster")

    m = re.search(r"customer\s*#?\s*(\d{4,6})", q)
    if m:
        cid = int(m.group(1))
        row = seg[seg["CustomerID"].astype(float).astype(int) == cid]
        if row.empty:
            return f"Customer {cid} is not in the segmented customer table.", None, "customer_segments.csv"
        r = row.iloc[0]
        seg_name = names.set_index("Cluster").loc[int(r["KMeans_Cluster"]), "Segment"]
        return (f"Customer {cid} ({r['Country']}): last order {r['Recency']:.0f} days before the snapshot, {r['Frequency']:.0f} orders, "
                f"{_money(r['Monetary'])} spent. K-Means segment: {seg_name}; rule-based segment: {r['Baseline_Segment']}."), None, "customer_segments.csv"

    if any(w in q for w in ("recommend", "bought together", "goes with", "suggest")):
        hit = _find_product(q, ctx["items"])
        if hit:
            rr = RuleRecommender(ctx["rules"], score="confidence")
            nm = dict(zip(ctx["items"]["StockCode"], ctx["items"]["Description"]))
            out = rr.explain([hit[0]], nm, n=5, fallback=False)
            if len(out):
                return f"Products often bought with {hit[2]}:", out[["Product", "confidence", "lift", "Why"]], "recommender_rules.csv"
            return f"No association rule has {hit[2]} on its left side at the saved min_support.", None, "recommender_rules.csv"
        return "Name a product exactly as in the data (e.g. 'recommend with WHITE HANGING HEART T-LIGHT HOLDER').", None, "-"

    if any(w in q for w in ("least", "worst", "slow")):
        p = ctx["prod"].sort_values(["units", "StockCode"]).head(10)
        n_tie = int((ctx["prod"]["units"] == ctx["prod"]["units"].min()).sum())
        return (f"The minimum is {int(ctx['prod']['units'].min())} unit(s) and {n_tie} products tie; {int((ctx['prod']['units'] <= 10).sum())} "
                f"of {len(ctx['prod']):,} products sold 10 units or fewer. Sample:"), p[["Description", "units", "revenue"]], "product_summary.csv"

    if any(w in q for w in ("best", "top product", "best-selling", "most sold", "popular")):
        by = "revenue" if "revenue" in q else "units"
        p = ctx["prod"].sort_values(by, ascending=False).head(10)
        return f"Top 10 products by {by}:", p[["Description", "units", "revenue", "invoices"]], "product_summary.csv"

    if any(w in q for w in ("country", "countries", "market")):
        c = eda["country"].sort_values("revenue", ascending=False).head(8).copy()
        c["share_%"] = (c["revenue"] / eda["country"]["revenue"].sum() * 100).round(1)
        return "Revenue by country (top 8):", c[["Country", "revenue", "invoices", "share_%"]], "eda/country.csv"

    if any(w in q for w in ("month", "season", "trend", "peak")):
        mo = eda["monthly"]
        full = mo[~mo["is_partial"]]
        pk = full.loc[full["revenue"].idxmax()]
        lo = full.loc[full["revenue"].idxmin()]
        return (f"Peak complete month: {pk['YearMonth']} ({_money(pk['revenue'])}); lowest: {lo['YearMonth']} ({_money(lo['revenue'])}). "
                "The last month is partial and excluded."), mo[["YearMonth", "revenue", "invoices"]].tail(12), "eda/monthly.csv"

    if any(w in q for w in ("cluster", "segment", "vip", "champion", "rfm", "customers")):
        return "K-Means segments (k = 4):", pn[["Segment", "customers", "customers_%", "avg_Recency_days", "avg_Frequency",
                                                "avg_Monetary", "revenue_%"]], "cluster_profile.csv"

    if any(w in q for w in ("silhouette", "elbow", "why k", "how many clusters", "choose k")):
        k = ctx["kmeans_eval"]
        return "K-Means quality by k (silhouette higher = better separated; k = 4 was chosen):", k, "kmeans_evaluation.csv"

    if any(w in q for w in ("apriori", "fp-growth", "fpgrowth", "algorithm", "run time", "runtime")):
        return "Apriori vs FP-Growth (same itemsets; run time in seconds):", ctx["algo"], "algorithm_comparison.csv"

    if any(w in q for w in ("rule", "lift", "confidence", "association")):
        r = ctx["rules"].sort_values("lift", ascending=False).head(8)
        nm = dict(zip(ctx["items"]["StockCode"], ctx["items"]["Description"]))
        t = pd.DataFrame({"If bought": r["antecedents"].map(lambda s: " + ".join(nm.get(c, c) for c in sorted(s))),
                          "Then": r["consequents"].map(lambda s: " + ".join(nm.get(c, c) for c in sorted(s))),
                          "support": r["support"].round(4), "confidence": r["confidence"].round(3), "lift": r["lift"].round(1)})
        return "Strongest saved rules by lift (read lift together with support):", t, "recommender_rules.csv"

    if any(w in q for w in ("revenue", "sales", "total", "how much")):
        s = eda["summary"]
        return (f"Net revenue {_money(s['total_revenue'])} from {s['invoices']:,} invoices, {s['customers']:,} identified customers and "
                f"{s['products']:,} products, {s['date_start']} to {s['date_end']}. Sales cancelled in full later "
                f"({s['reversed_lines_excluded']:,} lines) are excluded."), None, "eda/summary.json"

    return ("I can answer about: total sales, monthly trend, countries, best/least-selling products, customer segments, "
            "'customer 12347', K-Means (silhouette), Apriori vs FP-Growth, strongest rules, or 'recommend with <product name>'."), None, "-"
