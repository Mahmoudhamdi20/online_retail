"""
Stage 6 tests (Apriori + FP-Growth + rules). The data are SYNTHETIC: a small hand-computed basket set (every number
below was worked out on paper first) and a random set with one planted pattern. No project result is taken from them.
Run:  python tests/test_stage6_association.py

Hand-computed baskets (8 baskets in the universe), items A=10001 B=10002 C=10003 D=10004 E=10005:
  I1 A B C | I2 A B (A on two lines) | I3 A B D | I4 A C | I5 B C | I6 A B C | I7 D E | I9 A B (guest, France)
  left out: I8 (only A) and I10 (B + a C line that was cancelled in full: IsReversed)
  support: A .75  B .75  C .5  D .25  E .125  AB .625  AC .375  BC .375  ABC .25
  A->B: confidence 5/6, lift 10/9, leverage .0625, conviction 1.5
"""
import os, sys, tempfile
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.association_rules import *
from src import association_rules as ar

A, B, C, D, E = "10001", "10002", "10003", "10004", "10005"
NAMES = {A: "ALPHA MUG", B: "BETA BOWL", C: "GAMMA CUP", D: "DELTA PLATE", E: "EPSILON JAR"}


def lines(inv, items, country="United Kingdom", cust=1.0, reversed_items=()):
    return [{"Invoice": inv, "StockCode": it, "Description": NAMES[it], "Quantity": 1, "UnitPrice": 2.0,
             "CustomerID": cust, "Country": country, "IsReversed": it in reversed_items} for it in items]


def hand_df():
    rows = (lines("I1", [A, B, C]) + lines("I2", [A, A, B]) + lines("I3", [A, B, D]) + lines("I4", [A, C])
            + lines("I5", [B, C]) + lines("I6", [A, B, C]) + lines("I7", [D, E]) + lines("I8", [A])
            + lines("I9", [A, B], country="France", cust=np.nan) + lines("I10", [B, C], reversed_items=[C]))
    return pd.DataFrame(rows)


def hand_basket(min_item_support=0.1):
    return build_basket_matrix(hand_df(), min_item_support=min_item_support)


def planted_df(n=3000, seed=3):
    rng = np.random.default_rng(seed)
    codes = [str(10100 + i) for i in range(40)]
    P1, P2 = "20001", "20002"
    rows = []
    for i in range(n):
        items = {c for c in codes if rng.random() < 0.08}
        if rng.random() < 0.25:
            items |= {P1, P2}
        elif rng.random() < 0.02:
            items.add(P2)
        if len(items) < 2:
            items |= {codes[0], codes[1]}
        for it in items:
            rows.append({"Invoice": f"P{i}", "StockCode": it, "Description": f"ITEM {it}", "Quantity": 1,
                         "UnitPrice": 1.0, "CustomerID": float(i % 50), "Country": "United Kingdom", "IsReversed": False})
    return pd.DataFrame(rows)


def rule(rules, ante, cons):
    m = rules[(rules["antecedents"] == frozenset(ante)) & (rules["consequents"] == frozenset(cons))]
    assert len(m) == 1, (ante, cons)
    return m.iloc[0]


def test_basket_matrix_rules_of_the_universe():
    b = hand_basket()
    assert b.n_baskets == 8
    assert b.info["invoices_net_sales"] == 10 and b.info["invoices_left_out_too_small"] == 2   # I8, I10
    assert list(b.items) == [A, B, C, D, E] and b.matrix.shape == (8, 5)
    sup = b.item_support()
    assert np.allclose([sup[A], sup[B], sup[C], sup[D], sup[E]], [.75, .75, .5, .25, .125])
    assert b.matrix.dtype == bool
    # the guest basket (no CustomerID) is kept, the duplicate A line in I2 counts once
    assert b.matrix.sum() == 3 + 2 + 3 + 2 + 2 + 3 + 2 + 2


def test_item_floor_country_filter_and_missing_flag():
    b = hand_basket(min_item_support=0.2)
    assert E not in set(b.items) and b.info["items_before_filter"] == 5 and b.info["items_kept"] == 4
    uk = build_basket_matrix(hand_df(), min_item_support=0.0, countries=["United Kingdom"])
    assert uk.n_baskets == 7                                                     # the France basket is gone
    big = build_basket_matrix(hand_df(), min_item_support=0.0, min_basket_size=1)
    assert big.n_baskets == 10 and big.info["invoices_left_out_too_small"] == 0
    try:
        build_basket_matrix(hand_df().drop(columns="IsReversed")); assert False
    except ValueError as e:
        assert "IsReversed" in str(e)


def test_itemsets_and_rule_metrics_match_hand_calculation():
    b = hand_basket()
    its, _ = mine_itemsets(b, 0.25, "fpgrowth", max_len=3)
    sup = dict(zip(its["itemsets"], its["support"]))
    expected = {(A,): .75, (B,): .75, (C,): .5, (D,): .25, (A, B): .625, (A, C): .375, (B, C): .375, (A, B, C): .25}
    assert {frozenset(k): v for k, v in expected.items()} == {k: round(v, 10) for k, v in sup.items()}
    assert set(its["count"]) == {6, 4, 2, 5, 3}
    rules = generate_rules(its, min_confidence=0, min_lift=0)
    assert len(rules) == 9                                                       # 6 from pairs + 3 from the triple
    r = rule(rules, [A], [B])
    assert np.isclose(r["confidence"], 5 / 6) and np.isclose(r["lift"], 10 / 9)
    assert np.isclose(r["leverage"], .0625) and np.isclose(r["conviction"], 1.5)
    assert np.isclose(rule(rules, [A, B], [C])["lift"], 0.8) and np.isclose(rule(rules, [A, B], [C])["confidence"], 0.4)
    assert np.isclose(rule(rules, [C], [A])["confidence"], .75) and np.isclose(rule(rules, [C], [A])["lift"], 1.0)
    allsplits = generate_rules(its, 0, 0, single_consequent=False)
    assert len(allsplits) == 12 and np.isclose(rule(allsplits, [A], [B, C])["confidence"], .25 / .75)
    assert len(generate_rules(its, 0.8, 0)) == 2                                 # A->B (.833), B->A (.833)
    assert len(generate_rules(its, 0, 1.2)) == 0                                 # no rule reaches lift 1.2 here


def test_apriori_equals_fpgrowth_on_random_baskets():
    b = build_basket_matrix(planted_df(), min_item_support=0.01)
    for ms in (0.05, 0.02, 0.01):
        a, _ = mine_itemsets(b, ms, "apriori", 3)
        f, _ = mine_itemsets(b, ms, "fpgrowth", 3)
        assert len(a) == len(f) > 0 and itemsets_identical(a, f)
        assert rules_identical(generate_rules(a, .2, 1.0), generate_rules(f, .2, 1.0))
    comp = compare_algorithms(b, [0.05, 0.02], max_len=3)
    assert set(comp["algorithm"]) == {"apriori", "fpgrowth"} and comp["identical_to_other"].all()
    assert (comp["seconds"] >= 0).all() and len(comp) == 4


def test_planted_pattern_is_found_with_sensible_numbers():
    df = planted_df()
    b = build_basket_matrix(df, min_item_support=0.01)
    its, _ = mine_itemsets(b, 0.02, "fpgrowth", 3)
    rules = generate_rules(its, 0.3, 1.2)
    planted = {"20001", "20002"}
    # every one of the 10 best rules by lift contains the planted pair (3-item variants of it can edge ahead of the
    # clean 2-item rule by chance on small counts, so we do not insist that the pair itself is number 1)
    assert all(planted <= {*t.antecedents, *t.consequents} for t in rules.head(10).itertuples())
    pairs = filter_rules(rules, max_antecedent_items=1)
    assert {*pairs.iloc[0]["antecedents"], *pairs.iloc[0]["consequents"]} == planted   # best 1-item rule = the pair
    r = rule(rules, ["20001"], ["20002"])
    assert r["confidence"] > 0.9 and r["lift"] > 3 and 0.2 < r["support"] < 0.3
    assert rules["lift"].is_monotonic_decreasing                                  # sorted by lift


def test_own_rules_agree_with_mlxtend():
    from mlxtend.frequent_patterns import association_rules
    b = build_basket_matrix(planted_df(), min_item_support=0.01)
    its, _ = mine_itemsets(b, 0.02, "fpgrowth", 3)
    mine = generate_rules(its, 0, 0, single_consequent=False)
    try:
        ref = association_rules(its.rename(columns={"itemsets": "itemsets"})[["support", "itemsets"]],
                                num_itemsets=b.n_baskets, metric="confidence", min_threshold=0)
    except TypeError:                                                             # older/newer mlxtend signature
        ref = association_rules(its[["support", "itemsets"]], metric="confidence", min_threshold=0)
    ref = {(r.antecedents, r.consequents): (r.confidence, r.lift) for r in ref.itertuples()}
    got = {(r.antecedents, r.consequents): (r.confidence, r.lift) for r in mine.itertuples()}
    common = set(ref) & set(got)
    assert len(common) > 20 and len(got) == len(ref)
    assert all(np.allclose(ref[k], got[k], atol=1e-9) for k in common)


def test_guard_rails():
    b = hand_basket(min_item_support=0.2)
    try:
        mine_itemsets(b, 0.05, "apriori"); assert False
    except ValueError as e:
        assert "floor" in str(e) and "min_item_support" in str(e)
    try:
        mine_itemsets(b, 0.5, "eclat"); assert False
    except ValueError as e:
        assert "algorithm" in str(e)
    empty, _ = mine_itemsets(b, 0.99, "fpgrowth")
    assert len(empty) == 0 and len(generate_rules(empty)) == 0


def test_sensitivity_and_suggested_support():
    b = build_basket_matrix(planted_df(), min_item_support=0.01)
    sens = min_support_sensitivity(b, [0.05, 0.03, 0.02, 0.01], 0.3, 1.2)
    assert list(sens["min_support"]) == [0.05, 0.03, 0.02, 0.01]
    assert sens["itemsets"].is_monotonic_increasing and sens["frequent_items"].is_monotonic_increasing
    assert (sens["rules"] >= 0).all()
    fake = pd.DataFrame({"min_support": [.02, .015, .01, .0075, .005], "rules": [10, 50, 150, 400, 900]})
    v, why = suggest_min_support(fake, min_rules=100)
    assert v == 0.01 and "150" in why
    v2, why2 = suggest_min_support(fake, min_rules=5000)
    assert v2 == 0.005 and "ignored" in why2


def test_readable_tables_and_sentence():
    b = hand_basket()
    its, _ = mine_itemsets(b, 0.25, "fpgrowth", 3)
    rules = generate_rules(its, 0, 0)
    tbl = rules_table(rules, b.names, top=3)
    assert list(tbl.columns) == ["if the basket has", "it also has", "support", "confidence", "lift"]
    assert tbl.iloc[0]["if the basket has"] in set(NAMES.values()) or "+" in tbl.iloc[0]["if the basket has"]
    s = rule_sentence(rule(rules, [A], [B]), b.names, b.n_baskets)
    assert "83%" in s and "62.50%" in s and "ALPHA MUG" in s and "BETA BOWL" in s and "5 baskets" in s
    it_tbl = itemsets_table(its, b.names, min_length=2, top=5)
    assert it_tbl["items"].min() >= 2 and it_tbl.iloc[0]["itemset"] == "ALPHA MUG + BETA BOWL"
    assert len(filter_rules(rules, min_confidence=0.7)) == len(rules[rules["confidence"] >= 0.7])
    assert filter_rules(rules, max_antecedent_items=1)["antecedents"].map(len).max() == 1


def test_save_load_roundtrip_and_what_if_mining_from_saved_matrix():
    b = hand_basket()
    its, _ = mine_itemsets(b, 0.125, "fpgrowth", 3)                              # includes E -> D with confidence 1
    rules = generate_rules(its, 0.3, 1.0)
    comp = compare_algorithms(b, [0.25, 0.125])
    sens = min_support_sensitivity(b, [0.25, 0.125], 0.3, 1.0)
    assert np.isinf(rules["conviction"]).any()
    with tempfile.TemporaryDirectory() as d:
        save_association_results(b, its, rules, comp, sens, {"min_support": 0.125, "max_len": 3}, d)
        for f in ("basket_matrix.npz", "basket_items.csv", "frequent_itemsets.csv", "association_rules.csv",
                  "algorithm_comparison.csv", "min_support_sensitivity.csv", "association_config.json"):
            assert os.path.exists(os.path.join(d, f)), f
        got = load_association_results(d)
    b2 = got["basket"]
    assert (b.matrix != b2.matrix).nnz == 0 and list(b2.items) == list(b.items)    # same column order
    assert b2.names[A] == "ALPHA MUG" and b2.info["baskets"] == 8 and got["params"]["min_support"] == 0.125
    assert itemsets_identical(got["itemsets"], its) and rules_identical(got["rules"], rules)
    assert np.isinf(got["rules"]["conviction"]).any()
    again, _ = mine_itemsets(b2, 0.125, "apriori", 3)                              # What-If #3 re-mines the SAVED matrix
    assert itemsets_identical(again, its)
    try:
        load_association_results(os.path.join(d, "nope")); assert False
    except FileNotFoundError as e:
        assert "section 8" in str(e)


def test_charts_have_titles_and_axes():
    b = build_basket_matrix(planted_df(), min_item_support=0.01)
    its, _ = mine_itemsets(b, 0.02, "fpgrowth", 3)
    rules = generate_rules(its, 0.3, 1.2)
    sens = min_support_sensitivity(b, [0.05, 0.02], 0.3, 1.2)
    comp = compare_algorithms(b, [0.05, 0.02])
    figs = [plot_support_sensitivity(sens, 0.02), plot_runtime_comparison(comp), plot_top_itemsets(its, b.names),
            plot_top_rules(rules, b.names), plot_rules_scatter(rules, b.names), plot_rules_scatter(rules)]
    for f in figs:
        assert f.layout.title.text and f.layout.xaxis.title.text and f.layout.yaxis.title.text
        assert len(f.data) >= 1


def _brute_force(basket, min_support, max_len=3):
    """Count every itemset of size <= max_len straight from the 0/1 matrix (slow, obviously correct)."""
    from itertools import combinations
    X = basket.matrix.toarray().astype(bool)
    n, m = X.shape
    out = {}
    for k in range(1, max_len + 1):
        for c in combinations(range(m), k):
            sup = X[:, list(c)].all(axis=1).sum() / n
            if sup >= min_support - 1e-12:
                out[frozenset(basket.items[list(c)])] = sup
    return out


def test_fast_miner_is_exact():
    for b, sups in ((hand_basket(0.1), (0.1, 0.25, 0.4)), (build_basket_matrix(planted_df(n=600), min_item_support=0.03), (0.03, 0.06, 0.1))):
        for ms in sups:
            fast, sec = mine_itemsets(b, ms, "fast", 3)
            ref = _brute_force(b, ms, 3)
            got = dict(zip(fast["itemsets"], fast["support"]))
            assert set(got) == set(ref), (ms, len(got), len(ref))
            assert all(abs(got[k] - ref[k]) < 1e-12 for k in ref)
            assert (fast["count"] == np.rint(fast["support"] * b.n_baskets)).all() and sec >= 0
            assert itemsets_identical(fast, mine_itemsets(b, ms, "fpgrowth", 3)[0])
    two, _ = mine_itemsets(hand_basket(0.1), 0.25, "fast", 2)
    assert two["length"].max() == 2
    try:
        mine_itemsets(hand_basket(0.1), 0.25, "fast", 4); assert False
    except ValueError as e:
        assert "at most 3" in str(e)


def test_sample_and_guard_against_endless_runs():
    b = build_basket_matrix(planted_df(), min_item_support=0.01)
    s = b.sample(1000, seed=1)
    assert s.n_baskets == 1000 and s.matrix.shape[1] == b.matrix.shape[1] and s.info["baskets_before_sampling"] == b.n_baskets
    assert (s.matrix.toarray().sum(axis=0) >= 0).all() and s.sample(5000) is s and b.sample(None) is b
    assert (b.sample(1000, seed=1).matrix != s.matrix).nnz == 0                       # same seed, same sample
    big, small = b.item_support(), s.item_support()
    assert abs(big["20001"] - small["20001"]) < 0.05                                   # sample support close to the full one
    n_pairs = count_frequent_pairs(b, 0.01)
    assert n_pairs == int((mine_itemsets(b, 0.01, "fast", 2)[0]["length"] == 2).sum())
    for algo in ("apriori", "fpgrowth"):
        try:
            mine_itemsets(b, 0.01, algo, 3, max_pairs=5); assert False
        except TooSlowError as e:
            assert "frequent pairs" in str(e) and "min_support" in str(e)
    comp = compare_algorithms(b, [0.05, 0.01], max_pairs=n_pairs - 1)                 # 0.01 skipped, 0.05 still runs
    assert set(comp["min_support"]) == {0.05} and len(comp) == 2


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("PASS", name)
