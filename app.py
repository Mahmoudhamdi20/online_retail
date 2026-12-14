"""
Smart Retail & Customer Intelligence - Streamlit dashboard
Run in VS Code terminal:   streamlit run app.py
Reads ONLY the small files saved by the notebook (data/processed/, models/). No retraining, no raw dataset.
"""
import os
from pathlib import Path

os.chdir(Path(__file__).resolve().parent)          # so relative paths work from any VS Code working folder

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.association_rules import load_association_results
from src.customer_segmentation import load_segmentation, name_clusters, predict_cluster
from src.eda import EDA_CHARTS, eda_findings, load_eda_tables, make_chart
from src.evaluation import (FUTURE_WORK, LIMITATIONS, build_insights, load_recorded, tune_recommender)
from src.feature_engineering import RFM_COLUMNS, load_customer_artifacts
from src.recommendations import RuleRecommender
from src.smart_assistant import answer
from src.what_if_analysis import MIN_SUPPORT_FLOOR, customer_what_if, recommendation_change, support_what_if

st.set_page_config(page_title="Smart Retail Intelligence", page_icon="🛒", layout="wide")
P = Path("data/processed")


# ----------------------------------------------------------------------------- loading (cached)
@st.cache_data(show_spinner="Loading saved results ...")
def load_tables():
    need = ["customer_segments.csv", "cluster_profile.csv", "product_summary.csv", "recommender_rules.csv",
            "basket_items.csv", "algorithm_comparison.csv", "kmeans_evaluation.csv", "method_comparison.csv"]
    missing = [f for f in need if not (P / f).exists()]
    if missing or not (P / "eda").is_dir():
        return None, missing + ([] if (P / "eda").is_dir() else ["eda/ (folder)"])
    t = {"eda": load_eda_tables(), "segments": pd.read_csv(P / "customer_segments.csv"),
         "profile": pd.read_csv(P / "cluster_profile.csv"), "prod": pd.read_csv(P / "product_summary.csv", dtype={"StockCode": str}),
         "items": pd.read_csv(P / "basket_items.csv", dtype={"StockCode": str}),
         "algo": pd.read_csv(P / "algorithm_comparison.csv"), "kmeans_eval": pd.read_csv(P / "kmeans_evaluation.csv"),
         "method": pd.read_csv(P / "method_comparison.csv")}
    t["names"] = pd.read_csv(P / "cluster_names.csv") if (P / "cluster_names.csv").exists() else name_clusters(t["profile"])
    r = pd.read_csv(P / "recommender_rules.csv", dtype={"antecedents": str, "consequents": str})
    for c in ("antecedents", "consequents"):
        r[c] = [frozenset(str(x).split("|")) for x in r[c]]
    t["rules"] = r
    return t, []


@st.cache_resource(show_spinner="Loading models ...")
def load_models():
    model, cmap, _ = load_segmentation()
    _, pre, _, _ = load_customer_artifacts()
    return model, cmap, pre


@st.cache_resource(show_spinner="Loading basket matrix ...")
def load_basket():
    return load_association_results()["basket"]


@st.cache_data(show_spinner="Mining rules ...")
def cached_support_run(_basket, ms, mc, ml):
    it, rules, secs = support_what_if(_basket, ms, mc, ml)
    return it, rules, secs


T, MISSING = load_tables()
st.sidebar.title("🛒 Smart Retail Intelligence")
PAGES = ["Overview", "Sales analytics", "Customer segments", "Product recommendations", "Evaluation & insights",
         "Data mining assistant", "What-If simulator", "About & limitations"]
page = st.sidebar.radio("Go to", PAGES)
st.sidebar.caption("UCI Online Retail II · K-Means · Apriori/FP-Growth")

if T is None:
    st.error("Saved results not found. Run the notebook (or copy the `data/` and `models/` folders from Colab) first.")
    st.write("Missing:", MISSING)
    st.stop()

seg_names = T["names"].set_index("Cluster")["Segment"].to_dict()
names_map = dict(zip(T["items"]["StockCode"], T["items"]["Description"]))
name_to_code = {v: k for k, v in names_map.items()}


# ----------------------------------------------------------------------------- pages
if page == "Overview":
    s = T["eda"]["summary"]
    st.title("Smart Retail & Customer Intelligence")
    st.caption("Net sales: sales cancelled in full later are excluded.")
    c = st.columns(4)
    c[0].metric("Net revenue", f"£{s['total_revenue']:,.0f}")
    c[1].metric("Invoices", f"{s['invoices']:,}")
    c[2].metric("Customers (with ID)", f"{s['customers']:,}")
    c[3].metric("Products", f"{s['products']:,}")
    st.plotly_chart(make_chart("monthly", T["eda"]))
    prof = T["profile"].assign(Segment=T["profile"]["Cluster"].map(seg_names))
    st.subheader("Customer segments (K-Means, k = 4)")
    st.dataframe(prof[["Segment", "customers", "customers_%", "avg_Recency_days", "avg_Frequency", "avg_Monetary", "revenue_%"]],
                 hide_index=True)

elif page == "Sales analytics":
    st.title("Sales analytics")
    titles = dict(EDA_CHARTS)
    key = st.selectbox("Chart", list(titles), format_func=lambda k: titles[k])
    st.plotly_chart(make_chart(key, T["eda"]))
    with st.expander("Computed findings"):
        for line in eda_findings(T["eda"]):
            st.write("•", line)

elif page == "Customer segments":
    st.title("Customer segments")
    prof = T["profile"].assign(Segment=T["profile"]["Cluster"].map(seg_names))
    a, b = st.columns(2)
    a.plotly_chart(px.bar(prof, x="Segment", y="customers_%", title="Share of customers (%)",
                          labels={"customers_%": "Customers (%)"}))
    b.plotly_chart(px.bar(prof, x="Segment", y="revenue_%", title="Share of revenue (%)",
                          labels={"revenue_%": "Revenue (%)"}))
    seg = T["segments"].copy()
    seg["Segment"] = seg["KMeans_Cluster"].map(seg_names)
    smp = seg.sample(min(2000, len(seg)), random_state=1)
    st.plotly_chart(px.scatter(smp, x="Recency", y="Monetary", color="Segment", log_y=True, opacity=0.6,
                               title="Customers: days since last order vs total spend (log scale)",
                               labels={"Recency": "Days since last order", "Monetary": "Total spend (£, log)"}),
                    )
    st.dataframe(T["names"], hide_index=True)

    st.subheader("Which segment is a new customer?")
    st.caption("Uses the saved preprocessing (log + scaling) and the saved K-Means model, the same as in training.")
    try:
        model, cmap, pre = load_models()
        c = st.columns(3)
        r = c[0].number_input("Days since last order", min_value=0, max_value=800, value=30)
        f = c[1].number_input("Number of orders", min_value=1, max_value=400, value=5)
        m = c[2].number_input("Total spend (£)", min_value=1.0, max_value=600000.0, value=1500.0)
        cl = int(predict_cluster(model, pre, {"Recency": r, "Frequency": f, "Monetary": m}, cmap)[0])
        st.success(f"Segment: **{seg_names.get(cl, cl)}**")
        act = T["names"].set_index("Cluster")["Action"].get(cl, "")
        if act:
            st.info(f"Suggested action: {act}")
    except Exception as e:
        st.error(f"Could not load the saved model: {e}")

elif page == "Product recommendations":
    st.title("Product recommendations")
    st.caption("Association rules (Apriori/FP-Growth) with a best-seller fallback.")
    ranking = T["items"].sort_values("baskets", ascending=False)[["StockCode", "baskets"]]
    rr = RuleRecommender(T["rules"], ranking, score="confidence")
    options = sorted(name_to_code)
    cart_names = st.multiselect("Products in the cart", options, default=options[:0])
    n = st.slider("How many suggestions", 1, 10, 5)
    if not cart_names:
        st.info("Pick one or more products to get suggestions.")
        top = T["items"].sort_values("baskets", ascending=False).head(10)[["Description", "baskets", "support"]]
        st.write("Meanwhile, the most frequently bought products:")
        st.dataframe(top, hide_index=True)
    else:
        cart = [name_to_code[x] for x in cart_names]
        out = rr.explain(cart, names_map, n=n, fallback=True)
        st.dataframe(out, hide_index=True)
        ruled = out[out["source"] == "rule"]
        if len(ruled):
            st.plotly_chart(px.bar(ruled, x="confidence", y="Product", orientation="h", title="Confidence of the rule behind each suggestion",
                                   labels={"confidence": "Confidence", "Product": ""}))
        else:
            st.warning("No association rule matches this cart; showing best-sellers instead.")
    st.subheader("Strongest rules")
    r = T["rules"].sort_values("lift", ascending=False).head(15)
    st.dataframe(pd.DataFrame({"If bought": r["antecedents"].map(lambda s: " + ".join(names_map.get(c, c) for c in sorted(s))),
                               "Then": r["consequents"].map(lambda s: " + ".join(names_map.get(c, c) for c in sorted(s))),
                               "support": r["support"].round(4), "confidence": r["confidence"].round(3), "lift": r["lift"].round(1)}),
                 hide_index=True)

elif page == "Evaluation & insights":
    st.title("Evaluation & insights")
    st.subheader("Clustering: K-Means vs Hierarchical vs rule-based RFM")
    st.dataframe(T["method"], hide_index=True)
    st.plotly_chart(px.line(T["kmeans_eval"], x="k", y="silhouette", markers=True, title="K-Means silhouette by k",
                            labels={"silhouette": "Silhouette", "k": "Number of clusters"}))
    st.subheader("Apriori vs FP-Growth")
    st.dataframe(T["algo"], hide_index=True)
    st.subheader("Recommender: hit rate on held-out baskets (recorded real run)")
    st.dataframe(load_recorded(), hide_index=True)
    rec = load_recorded().assign(label=lambda d: d["recommender"] + " " + d["min_support"].map(lambda x: "" if pd.isna(x) else f"{x:.1%}"))
    st.plotly_chart(px.bar(rec, x="label", y="hit@5_%", title="Hidden product found in the top 5 (%)",
                           labels={"label": "Recommender", "hit@5_%": "Hit@5 (%)"}))
    with st.expander("Quick tuning grid (re-runs on a sample of saved baskets, about a minute)"):
        if st.button("Run tuning"):
            try:
                with st.spinner("Tuning ..."):
                    st.dataframe(tune_recommender(load_basket(), supports=(0.02, 0.01, 0.0075), confidences=(0.2, 0.3, 0.4)),
                                 hide_index=True)
            except Exception as e:
                st.error(f"Tuning failed: {e}")
    st.subheader("Evidence-based insights")
    for i, ins in enumerate(build_insights(T["eda"], T["segments"], T["profile"], T["names"], T["prod"], T["rules"]), 1):
        st.markdown(f"**{i}. {ins['title']}**  \n{ins['evidence']}  \n*Action:* {ins['action']}")

elif page == "Data mining assistant":
    st.title("Smart Data Mining Assistant")
    st.caption("Rule-based (no LLM): it recognises the topic and answers only from the saved project tables, and names the source file.")
    st.write("Try: *How much revenue?* · *Which countries sell most?* · *Best-selling products* · *Customer segments* · "
             "*Customer 12347* · *Apriori vs FP-Growth* · *Strongest rules* · *Recommend with WHITE HANGING HEART T-LIGHT HOLDER*")
    q = st.text_input("Your question")
    if q:
        text, table, source = answer(q, T)
        st.write(text)
        if table is not None:
            st.dataframe(table, hide_index=True)
        st.caption(f"Source: {source}")

elif page == "What-If simulator":
    st.title("What-If simulator")
    st.warning("These results show what the saved model would predict. They do not prove cause and effect.")
    tab1, tab2 = st.tabs(["Customer scenarios (Recency / Frequency / Monetary)", "Rule scenario (min_support)"])

    with tab1:
        try:
            model, cmap, pre = load_models()
        except Exception as e:
            st.error(f"Could not load the saved model: {e}")
            st.stop()
        seg = T["segments"]
        presets = {"Custom": None,
                   "Scenario 1: re-activate a customer (Recency → 20 days)": {"Recency": 20},
                   "Scenario 2: double orders and spend": {"Frequency": "x2", "Monetary": "x2"},
                   "Scenario 3: customer goes silent (Recency → 400 days)": {"Recency": 400}}
        preset = st.selectbox("Scenario", list(presets))
        label = st.selectbox("Start from a segment", ["(typical customer of the segment)"] + [seg_names[c] for c in sorted(seg_names)])
        if label.startswith("("):
            base_row = seg.median(numeric_only=True)
        else:
            cl = {v: k for k, v in seg_names.items()}[label]
            base_row = seg[seg["KMeans_Cluster"] == cl].median(numeric_only=True)
        base = {"Recency": float(base_row["Recency"]), "Frequency": float(max(1, base_row["Frequency"])), "Monetary": float(base_row["Monetary"])}
        ch = {}
        p = presets[preset] or {}
        for k, v in p.items():
            ch[k] = base[k] * 2 if v == "x2" else v
        c = st.columns(3)
        rv = c[0].slider("Recency (days)", 0, 800, int(ch.get("Recency", base["Recency"])))
        fv = c[1].slider("Frequency (orders)", 1, 200, int(ch.get("Frequency", base["Frequency"])))
        mv = c[2].slider("Monetary (£)", 10, 100000, int(min(100000, ch.get("Monetary", base["Monetary"]))))
        try:
            a, b, mod = customer_what_if(model, pre, cmap, base, {"Recency": rv, "Frequency": fv, "Monetary": mv})
            st.markdown(f"**Original:** {seg_names.get(a, a)} → **Modified:** {seg_names.get(b, b)}")
            if a == b:
                st.info("The segment does not change for this scenario.")
            comp = pd.DataFrame({"Feature": RFM_COLUMNS * 2, "Version": ["Original"] * 3 + ["Modified"] * 3,
                                 "Value": [base[k] for k in RFM_COLUMNS] + [mod[k] for k in RFM_COLUMNS]})
            fig = px.bar(comp, x="Feature", y="Value", color="Version", barmode="group", log_y=True,
                         title="Original vs modified customer (log scale)")
            st.plotly_chart(fig)
        except ValueError as e:
            st.error(str(e))

    with tab2:
        st.caption("Re-mines the itemsets and rules from the saved basket matrix with the exact fast miner (itemsets up to 3 items).")
        c = st.columns(3)
        ms = c[0].slider("New min_support (%)", MIN_SUPPORT_FLOOR * 100, 5.0, 1.0, 0.25) / 100
        mc = c[1].slider("min_confidence", 0.1, 0.9, 0.3, 0.05)
        ml = c[2].slider("min_lift", 1.0, 5.0, 1.2, 0.1)
        try:
            basket = load_basket()
            base_it, base_rules, base_s = cached_support_run(basket, 0.02, 0.30, 1.2)
            new_it, new_rules, new_s = cached_support_run(basket, round(ms, 5), mc, ml)
            comp = pd.DataFrame({"Version": ["Original (2%)", f"Modified ({ms:.2%})"],
                                 "Itemsets": [len(base_it), len(new_it)], "Rules": [len(base_rules), len(new_rules)],
                                 "Seconds": [round(base_s, 2), round(new_s, 2)]})
            st.dataframe(comp, hide_index=True)
            st.plotly_chart(px.bar(comp.melt(id_vars="Version", value_vars=["Itemsets", "Rules"]), x="variable", y="value",
                                   color="Version", barmode="group", title="Original vs modified: itemsets and rules",
                                   labels={"variable": "", "value": "Count"}))
            cart_name = st.selectbox("Compare recommendations for a cart containing", sorted(name_to_code),
                                     index=sorted(name_to_code).index("WHITE HANGING HEART T-LIGHT HOLDER") if "WHITE HANGING HEART T-LIGHT HOLDER" in name_to_code else 0)
            st.dataframe(recommendation_change(base_rules, new_rules, [name_to_code[cart_name]], names_map), hide_index=True)
        except Exception as e:
            st.error(f"Could not run the scenario: {e}")

else:
    st.title("About & limitations")
    st.markdown("**Data:** UCI Online Retail II (2009-2011). **Methods:** RFM baseline, K-Means, Hierarchical (Ward), Apriori, FP-Growth, "
                "rule-based recommender. All heavy work is done once in the notebook; this app only loads saved results.")
    st.subheader("Limitations")
    for t, d in LIMITATIONS:
        st.markdown(f"- **{t}:** {d}")
    st.subheader("Future improvements")
    st.dataframe(pd.DataFrame(FUTURE_WORK, columns=["Improvement", "Why", "How / metric to test", "Priority"]),
                 hide_index=True)
