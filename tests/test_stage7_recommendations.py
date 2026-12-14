"""
Stage 7 tests (product analysis + recommenders). SYNTHETIC data, hand-computed expectations. No project result is taken from them.
Run:  python tests/test_stage7_recommendations.py
"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.association_rules import build_basket_matrix, mine_itemsets, generate_rules
from src.recommendations import *

try:
    import plotly
    REAL_PLOTLY = not getattr(plotly, "IS_STUB", False)
except ImportError:
    REAL_PLOTLY = False


def sales_df():
    """Hand-made lines. Product A: 3 lines on 2 invoices; B: 2 lines; C: 1 line (cancelled in full later -> excluded); D: 1 line."""
    rows = [("I1", "A", "ALPHA", 2, 5.0, 1.0), ("I1", "B", "BETA", 1, 10.0, 1.0), ("I2", "A", "ALPHA", 4, 5.0, 2.0),
            ("I2", "B", "BETA", 1, 10.0, 2.0), ("I3", "A", "ALPHA", 1, 5.0, np.nan), ("I3", "D", "DELTA", 1, 1.0, np.nan),
            ("I4", "C", "GAMMA", 9, 100.0, 3.0)]
    df = pd.DataFrame(rows, columns=["Invoice", "StockCode", "Description", "Quantity", "UnitPrice", "CustomerID"])
    df["TotalPrice"] = df["Quantity"] * df["UnitPrice"]
    df["IsReversed"] = df["StockCode"] == "C"
    return df


def test_product_summary_hand_computed():
    s = product_summary(sales_df()).set_index("StockCode")
    assert set(s.index) == {"A", "B", "D"}                                   # reversed product C is not a sale
    assert s.loc["A", "units"] == 7 and s.loc["A", "revenue"] == 35.0 and s.loc["A", "invoices"] == 3
    assert s.loc["A", "customers"] == 2                                      # guest line has no CustomerID
    assert s.loc["B", "revenue"] == 20.0 and s.loc["D", "revenue"] == 1.0
    assert s.loc["A", "avg_unit_price"] == 5.0
    assert abs(s["revenue_share_%"].sum() - 100) < 0.01 and abs(s["units_share_%"].sum() - 100) < 0.01
    assert list(product_summary(sales_df())["StockCode"]) == ["A", "B", "D"]  # best revenue first


def test_pareto_abc_and_findings():
    summary = pd.DataFrame({"StockCode": list("wxyz"), "revenue": [60.0, 25.0, 10.0, 5.0]})
    t = pareto_table(summary)
    assert list(t["cum_share_%"]) == [60.0, 85.0, 95.0, 100.0]
    assert list(t["abc"]) == ["A", "A", "B", "C"]                            # the product that crosses 80 % is still class A
    assert list(t["product_rank_%"]) == [25.0, 50.0, 75.0, 100.0]
    f = pareto_findings(t)
    assert "2 of 4 products (50.0 %)" in f[0] and "1 products (25.0 %)" in f[2]


def test_best_least_and_slow_movers():
    s = product_summary(sales_df())
    bu, br, bi, least = best_and_least(s, n=2)
    assert list(bu["StockCode"]) == ["A", "B"] and list(br["StockCode"]) == ["A", "B"] and bi.iloc[0]["StockCode"] == "A"
    assert least.iloc[0]["StockCode"] == "D"                                 # 1 unit
    assert list(slow_movers(s, max_units=1)["StockCode"]) == ["D"]


def make_basket(n=4000, seed=5):
    """40 noise products (each in ~10 % of the baskets) + 5 planted pairs (each pair together in 6 % of the baskets):
    the planted products are LESS popular than the noise, so only rules can find them."""
    rng = np.random.default_rng(seed)
    noise = [f"N{i:02d}" for i in range(40)]
    pairs = [(f"P{i}a", f"P{i}b") for i in range(5)]
    rows = []
    for i in range(n):
        items = {c for c in noise if rng.random() < 0.10}
        for a, b in pairs:
            if rng.random() < 0.06:
                items |= {a, b}
        if len(items) < 2:
            items |= {noise[0], noise[1]}
        for it in items:
            rows.append({"Invoice": f"B{i}", "StockCode": it, "Description": f"ITEM {it}", "Quantity": 1, "UnitPrice": 1.0,
                         "CustomerID": float(i % 60), "Country": "United Kingdom", "IsReversed": False})
    return build_basket_matrix(pd.DataFrame(rows), min_item_support=0.01), pairs


def test_popularity_baseline_excludes_cart():
    basket, _ = make_basket()
    rk = popularity_ranking(basket)
    assert rk["baskets"].is_monotonic_decreasing and set(rk["StockCode"]) == set(basket.items)
    top = rk["StockCode"].iloc[0]
    rec = recommend_popular(rk, [top], 3)
    assert top not in rec and rec == list(rk["StockCode"].iloc[1:4])


def hand_rules():
    def r(a, c, conf, lift, sup):
        return {"antecedents": frozenset(a), "consequents": frozenset(c), "confidence": conf, "lift": lift, "support": sup}
    return pd.DataFrame([r(["A"], ["B"], 0.50, 3.0, 0.05), r(["A", "X"], ["B"], 0.90, 6.0, 0.02),
                         r(["A"], ["C"], 0.60, 2.0, 0.04), r(["Y"], ["D"], 0.95, 9.0, 0.01),
                         r(["C"], ["A"], 0.40, 2.0, 0.04)])


def test_rule_recommender_logic():
    rr = RuleRecommender(hand_rules(), ranking=pd.DataFrame({"StockCode": ["Z", "A", "C", "Q"], "baskets": [9, 8, 7, 6]}))
    rec = rr.recommend(["A"], n=5)
    assert list(rec["StockCode"]) == ["C", "B"]                              # A,X rule does not fire (X missing); by confidence
    assert rr.recommend(["A", "X"])["StockCode"].iloc[0] == "B" and rr.recommend(["A", "X"])["confidence"].iloc[0] == 0.90   # best rule per product
    assert rr.recommend(["C"])["StockCode"].tolist() == ["A"]                # C->A is the only rule that fires
    assert list(rr.recommend(["C", "A"])["StockCode"]) == ["B"]              # C->A and A->C are already in the cart
    assert rr.recommend(["nothing"]).empty and rr.recommend([]).empty
    fb = rr.recommend(["A"], n=4, fallback=True)
    assert list(fb["StockCode"]) == ["C", "B", "Z", "Q"] and list(fb["source"]) == ["rule", "rule", "popular", "popular"]
    assert "A" not in fb["StockCode"].tolist()                               # fallback never repeats the cart
    by_lift = RuleRecommender(hand_rules(), score="lift").recommend(["A"])
    assert list(by_lift["StockCode"]) == ["B", "C"]
    assert rr.coverage() == 4                                                # B, C, D, A
    try:
        RuleRecommender(hand_rules(), score="magic"); assert False
    except ValueError:
        pass


def test_explanations_use_the_rule_numbers():
    rr = RuleRecommender(hand_rules(), ranking=pd.DataFrame({"StockCode": ["Z"], "baskets": [1]}))
    names = {"A": "ALPHA MUG", "B": "BETA BOWL", "C": "GAMMA CUP", "Z": "ZETA POT"}
    e = rr.explain(["A"], names, n=3, fallback=True)
    first = e.iloc[0]
    assert first["Product"] == "GAMMA CUP" and "60% of the baskets with [ALPHA MUG]" in first["Why"] and "lift 2.0" in first["Why"]
    assert e.iloc[-1]["Product"] == "ZETA POT" and "best-selling" in e.iloc[-1]["Why"]
    bt = bought_together(hand_rules(), "A", names, n=5)
    assert list(bt["Product"]) == ["BETA BOWL", "GAMMA CUP"] and bt["lift"].tolist() == [3.0, 2.0]


def test_split_is_disjoint_and_deterministic():
    basket, _ = make_basket(1000)
    tr, te = split_baskets(basket, 0.2, seed=1)
    assert tr.n_baskets + te.n_baskets == basket.n_baskets and te.n_baskets == 200
    total = np.asarray(basket.matrix.sum(axis=0)).ravel()
    assert (np.asarray(tr.matrix.sum(axis=0)).ravel() + np.asarray(te.matrix.sum(axis=0)).ravel() == total).all()
    tr2, te2 = split_baskets(basket, 0.2, seed=1)
    assert (te.matrix != te2.matrix).nnz == 0 and (tr.matrix != tr2.matrix).nnz == 0
    assert tr.info["split"] == "train" and te.info["split"] == "test"


def test_leave_one_out_hides_exactly_one_item():
    basket, _ = make_basket(600)
    _, te = split_baskets(basket, 0.5, seed=2)
    from src.recommendations import _loo_cases
    cases = _loo_cases(te, min_items=2, seed=3)
    sizes = np.asarray(te.matrix.sum(axis=1)).ravel()
    assert len(cases) == int((sizes >= 2).sum())
    assert all(hidden not in cart and len(cart) >= 1 for cart, hidden in cases)
    assert cases == _loo_cases(te, min_items=2, seed=3)                      # deterministic


def test_rules_beat_popularity_on_planted_pairs_without_leakage():
    basket, pairs = make_basket(6000)
    tr, te = split_baskets(basket, 0.2, seed=7)
    rr, rules, fns = build_recommenders(tr, 0.03, 0.30, 1.2)
    planted = {p for pr in pairs for p in pr}
    assert len(rules) >= 10
    assert {next(iter(c)) for c in rules["consequents"]} <= planted | {"N00", "N01"}   # planted pairs (+ N00/N01, which the generator adds together to near-empty baskets)
    res = evaluate_recommenders(tr, te, fns, ns=(1, 3, 5)).set_index("recommender")
    base = res.loc["popular (baseline)"]
    rules_only = res.loc[[i for i in res.index if i.startswith("rules only")][0]]
    hybrid = res.loc[[i for i in res.index if i.startswith("rules +")][0]]
    assert rules_only["hit@1_%"] > base["hit@1_%"] + 3                     # planted pairs are found, popularity cannot
    assert hybrid["hit@5_%"] >= rules_only["hit@5_%"] >= rules_only["hit@3_%"] >= rules_only["hit@1_%"]
    assert base["answered_%"] == 100.0 and 0 < rules_only["answered_%"] < 100
    assert hybrid["answered_%"] == 100.0
    # the recommender only knows the TRAIN baskets
    assert rr.ranking["baskets"].sum() == np.asarray(tr.matrix.sum()).item()


def test_no_leakage_when_pair_only_in_test():
    """If a pair never co-occurs in the TRAIN baskets, rules mined on train cannot recommend it."""
    rng = np.random.default_rng(0)
    rows = []
    def add(inv, items):
        for it in items:
            rows.append({"Invoice": inv, "StockCode": it, "Description": it, "Quantity": 1, "UnitPrice": 1.0,
                         "CustomerID": 1.0, "Country": "UK", "IsReversed": False})
    for i in range(400):
        add(f"T{i}", ["N1", "N2"] if i % 2 else ["N2", "N3"])
    for i in range(100):
        add(f"S{i}", ["L1", "L2"])
    b = build_basket_matrix(pd.DataFrame(rows), min_item_support=0.01)
    idx_l = [i for i, it in enumerate(b.items) if it in ("L1", "L2")]
    has_l = np.asarray(b.matrix[:, idx_l].sum(axis=1)).ravel() > 0
    from src.association_rules import Baskets
    train = Baskets(b.matrix[~has_l].tocsr(), b.items, b.names, dict(b.info, baskets=int((~has_l).sum())))
    test = Baskets(b.matrix[has_l].tocsr(), b.items, b.names, dict(b.info, baskets=int(has_l.sum())))
    rr, rules, fns = build_recommenders(train, 0.05)
    assert not any(c <= {"L1", "L2"} for c in rules["antecedents"]) and rr.recommend(["L1"]).empty
    res = evaluate_recommenders(train, test, fns, ns=(5,)).set_index("recommender")
    assert (res.loc[[i for i in res.index if i.startswith("rules only")][0], "hit@5_%"] == 0.0)


def test_compare_support_levels_table():
    basket, _ = make_basket(3000)
    tr, te = split_baskets(basket, 0.2, seed=1)
    t = compare_support_levels(tr, te, [0.05, 0.03], ns=(1, 5))
    assert t.iloc[0]["recommender"] == "popular (baseline)" and len(t) == 5
    assert {"hit@1_%", "hit@5_%", "rules", "products_recommendable", "answered_%"} <= set(t.columns)
    assert (t["test_carts"] == t["test_carts"].iloc[0]).all()


def test_charts_have_title_and_axis_labels():
    if not REAL_PLOTLY:
        print("   (skipped: real plotly not installed here - run in Colab)"); return
    t = pareto_table(product_summary(sales_df()))
    for fig in (plot_pareto(t), plot_recommender_comparison(pd.DataFrame({"recommender": ["a", "b"], "hit@5_%": [1.0, 2.0]}))):
        assert fig.layout.title.text and fig.layout.xaxis.title.text and fig.layout.yaxis.title.text


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("PASS", name)
