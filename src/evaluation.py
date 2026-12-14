"""
evaluation.py  -  Stage 8: evaluation, tuning, insights, limitations, future work
=================================================================================
Everything here reads the SMALL saved files (data/processed/*.csv, models/*). The raw dataset is never touched.

* RECORDED_RECOMMENDER  : hit rates measured in the real Colab run (Stage 7), kept as a fixed table.
* tune_recommender      : quick re-run on the saved basket matrix (support x confidence grid). Uses a sample of
                          baskets so it finishes in well under a minute; accuracy is not the goal here.
* build_insights        : >= 5 insights, every number is computed from the saved tables.
* LIMITATIONS / FUTURE_WORK : text for the report and the dashboard.
"""
import numpy as np
import pandas as pd

from .recommendations import split_baskets, build_recommenders, evaluate_recommenders

# measured in the real run (notebook section 9.2, 36,104 baskets, 28,883 train / 7,221 test, seed 42)
RECORDED_RECOMMENDER = pd.DataFrame([
    ("popular (baseline)", None, 100.0, 0.94, 2.29, 3.17, 5.17),
    ("rules + popular", 0.020, 100.0, 3.37, 5.92, 7.35, 9.40),
    ("rules + popular", 0.015, 100.0, 4.73, 8.46, 10.08, 12.57),
    ("rules + popular", 0.010, 100.0, 6.63, 11.59, 14.46, 18.42),
], columns=["recommender", "min_support", "answered_%", "hit@1_%", "hit@3_%", "hit@5_%", "hit@10_%"])


def load_recorded(path="data/processed/recommender_comparison.csv"):
    """Real hit rates saved by build_all.py / notebook section 9; falls back to the numbers recorded in the first Colab run."""
    try:
        d = pd.read_csv(path)
        d["recommender"] = d["recommender"].str.replace(r"\s*\(.*\)", "", regex=True)
        keep = [c for c in ("recommender", "min_support", "answered_%", "hit@1_%", "hit@3_%", "hit@5_%", "hit@10_%") if c in d.columns]
        d = d[keep]
        return d[d["recommender"].isin(["popular", "rules + popular"])].reset_index(drop=True)
    except Exception:
        return RECORDED_RECOMMENDER


def tune_recommender(basket, supports=(0.02, 0.01), confidences=(0.2, 0.3, 0.4), sample=12000, seed=42):
    """Small grid: min_support x min_confidence, scored by hit@5 of 'rules + popular' on held-out baskets.
    `sample` baskets are used (None = all) to keep it fast. Returns a table sorted by hit@5."""
    b = basket.sample(sample, seed) if sample else basket
    train, test = split_baskets(b, 0.2, seed)
    rows = []
    for ms in supports:
        for mc in confidences:
            _, rules, fns = build_recommenders(train, ms, mc, 1.2)
            names = list(fns)
            res = evaluate_recommenders(train, test, {k: fns[k] for k in (names[0], names[2])}, ns=(1, 5, 10), seed=seed)
            hyb = res.iloc[1]
            rows.append({"min_support": ms, "min_confidence": mc, "rules": len(rules),
                         "hit@1_%": hyb["hit@1_%"], "hit@5_%": hyb["hit@5_%"], "hit@10_%": hyb["hit@10_%"],
                         "baseline_hit@5_%": res.iloc[0]["hit@5_%"]})
    return pd.DataFrame(rows).sort_values("hit@5_%", ascending=False).reset_index(drop=True)


def segment_quality(method_comparison, kmeans_eval=None):
    """Plain table for the dashboard (already computed in the notebook)."""
    return method_comparison.copy()


def build_insights(tables, segments, profile, names, prod=None, rules=None):
    """Return a list of dicts {title, evidence, action}. All numbers come from the given tables.
    tables = EDA tables, segments = customer_segments.csv, profile = cluster_profile.csv,
    names = cluster_names.csv, prod = product_summary.csv, rules = association rules (optional)."""
    out = []
    prof = profile.merge(names[["Cluster", "Segment"]], on="Cluster", how="left")

    # 1 revenue concentration by segment
    top = prof.sort_values("revenue_%", ascending=False).iloc[0]
    out.append({"title": "A small group of customers carries most of the revenue",
                "evidence": f"'{top['Segment']}' is {top['customers_%']:.1f}% of customers but {top['revenue_%']:.1f}% of customer revenue.",
                "action": "Protect this segment first: early access, a named contact, an alert when a VIP stops ordering."})

    # 2 win-back
    slip = prof[prof["Segment"].str.contains("Slipping", na=False)]
    if len(slip):
        s = slip.iloc[0]
        out.append({"title": "Slipping regulars are the best win-back target",
                    "evidence": f"{int(s['customers']):,} customers ({s['customers_%']:.1f}%), silent for about {s['avg_Recency_days']:.0f} days, "
                                f"still {s['avg_Frequency']:.1f} orders and £{s['avg_Monetary']:,.0f} spend on average = {s['revenue_%']:.1f}% of revenue.",
                    "action": "Personal reminder with a hold-out group to measure the real uplift."})

    # 3 one-time buyers
    one = float((segments["Frequency"] == 1).mean() * 100)
    out.append({"title": "Many customers buy only once",
                "evidence": f"{one:.1f}% of identified customers have exactly one order.",
                "action": "Send a second-order offer (bundle taken from the association rules) 2-3 weeks after the first order."})

    # 4 seasonality
    m = tables["monthly"]
    m = m[~m["is_partial"]].copy()
    m["month"] = m["YearMonth"].str[-2:].astype(int)
    q4 = m[m["month"] >= 10]["revenue"].sum() / m["revenue"].sum() * 100
    peak = m.loc[m["revenue"].idxmax()]
    out.append({"title": "Strong Q4 seasonality",
                "evidence": f"Peak month {peak['YearMonth']} (£{peak['revenue']:,.0f}); Oct-Dec = {q4:.1f}% of complete-month revenue.",
                "action": "Build stock and staffing plans from September and start campaigns before October."})

    # 5 country concentration
    c = tables["country"].sort_values("revenue", ascending=False)
    share = c["revenue"] / c["revenue"].sum() * 100
    out.append({"title": "The business depends on one market",
                "evidence": f"{c.iloc[0]['Country']} = {share.iloc[0]:.1f}% of revenue; top 3 countries = {share.head(3).sum():.1f}%; "
                            f"{int((share < 1).sum())} of {len(c)} countries are below 1%.",
                "action": "Test export growth with wholesale-style offers in the 2nd/3rd markets rather than many small markets."})

    # 6 weekday pattern
    w = tables["weekday_hour"].groupby("DayName")["revenue"].sum()
    w = (w / w.sum() * 100).sort_values()
    out.append({"title": "Sales follow a clear weekly rhythm",
                "evidence": f"Strongest day {w.index[-1]} ({w.iloc[-1]:.1f}%), weakest day {w.index[0]} ({w.iloc[0]:.2f}%).",
                "action": "Send e-mail campaigns on the strongest days; use the weakest day for maintenance or B2B outreach."})

    # 7 cross-selling
    if rules is not None and len(rules):
        r = rules.sort_values("lift", ascending=False).iloc[0]
        rec = load_recorded()
        base = rec[rec["recommender"].str.startswith("popular")]["hit@5_%"].iloc[0]
        best = rec["hit@5_%"].max()
        out.append({"title": "Association rules beat 'show the best-sellers'",
                    "evidence": f"Recorded test: rules + popular finds the hidden product in the top 5 in {best:.1f}% of carts vs {base:.1f}% for best-sellers "
                                f"({best / base:.1f}x). Strongest rule lift in the saved rules: {r['lift']:.1f}.",
                    "action": "Show 'bought together' on product pages and 'add to your cart' suggestions at checkout."})

    # 8 product concentration
    if prod is not None and len(prod):
        p = prod.sort_values("revenue", ascending=False)
        cum = p["revenue"].cumsum() / p["revenue"].sum()
        n80 = int((cum < 0.8).sum() + 1)
        out.append({"title": "Revenue is concentrated in a minority of products",
                    "evidence": f"{n80:,} of {len(p):,} products ({n80 / len(p) * 100:.1f}%) make the first 80% of revenue; "
                                f"{int((p['units'] <= 10).sum()):,} products sold 10 units or fewer.",
                    "action": "Keep the A-products always in stock; review or clear the slow movers."})
    return out


LIMITATIONS = [
    ("Two years of data, one retailer", "Seasonality uses only two Decembers; results may not transfer to other shops or years."),
    ("Partial returns are not subtracted", "Only sales cancelled in full are removed, so Monetary can be slightly too high for some customers."),
    ("Rules are mostly obvious", "Top rules link colour variants of the same design. They are reliable, but they find few surprising cross-sells."),
    ("Offline evaluation only", "Hit rate on held-out baskets is not the same as real sales uplift; only an A/B test shows that."),
    ("Moderate cluster separation", "Silhouette 0.37: customers form a continuum, so segment borders are somewhat arbitrary."),
    ("Guests are excluded from segmentation", "About a fifth of lines have no CustomerID and cannot be segmented."),
]

FUTURE_WORK = [
    ("Lower min_support with item-to-item scoring", "Hit@5 was still rising at 1%.",
     "Extend the grid and add a similarity model; test with hit@5 on held-out baskets.", "high impact / easy"),
    ("A/B test win-back and cross-sell", "Turns offline scores into real revenue evidence.",
     "Random hold-out group; measure repeat-purchase rate and revenue per customer.", "high impact / medium"),
    ("Time-aware recommender and CLV", "Customers change over time; seasonality matters.",
     "Train on earlier months, test on later months; add a purchase-probability model (BG/NBD).", "medium impact / medium"),
    ("Subtract partial returns", "More accurate Monetary.",
     "Match returns by customer + product; compare cluster stability (ARI) before/after.", "low impact / easy"),
]
