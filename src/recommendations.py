"""
Stage 7 - product analysis and product recommendations.

* `product_summary`, `pareto_table`, `slow_movers`  -> best / least selling products, concentration of sales (A15)
* `popularity_ranking`, `recommend_popular`          -> BASELINE recommender: the best-selling products (A5, A16)
* `RuleRecommender`                                  -> recommender built from the association rules of Stage 6 (A16)
* `split_baskets`, `evaluate_recommenders`           -> honest comparison: rules are mined on TRAIN baskets only,
                                                        one product of every TEST basket is hidden and must be found
                                                        (leave-one-out hit rate, no data leakage)

Everything works on the saved Stage 6 objects (`Baskets`, rules table), so the Streamlit app can call the same code.
"""
import numpy as np
import pandas as pd
import scipy.sparse as sp

from .association_rules import Baskets, mine_itemsets, generate_rules

DEFAULT_TOP_N = 5


# ----------------------------------------------------------------------
# product analysis (net sales only)
# ----------------------------------------------------------------------
def product_summary(clean_df):
    """One row per product, net sales only (lines cancelled in full later are excluded):
    units, revenue, invoices (= baskets containing it), customers, average price paid, share of units / revenue."""
    from .data_preprocessing import build_product_lookup
    df = clean_df
    if "IsReversed" in df.columns:
        df = df[~df["IsReversed"].astype(bool)]
    names = build_product_lookup(clean_df)
    g = df.groupby("StockCode")
    out = pd.DataFrame({"units": g["Quantity"].sum(), "revenue": g["TotalPrice"].sum(),
                        "invoices": g["Invoice"].nunique(), "customers": g["CustomerID"].nunique()}).reset_index()
    out["Description"] = out["StockCode"].map(names)
    out["avg_unit_price"] = (out["revenue"] / out["units"]).round(2)
    out["revenue"] = out["revenue"].round(2)
    out["units_share_%"] = (100 * out["units"] / out["units"].sum()).round(3)
    out["revenue_share_%"] = (100 * out["revenue"] / out["revenue"].sum()).round(3)
    cols = ["StockCode", "Description", "units", "revenue", "invoices", "customers", "avg_unit_price",
            "units_share_%", "revenue_share_%"]
    return out[cols].sort_values(["revenue", "StockCode"], ascending=[False, True]).reset_index(drop=True)


def pareto_table(summary, by="revenue"):
    """Cumulative share of `by` against the share of products (best first). ABC class: A = first 80 % of the value,
    B = next 15 %, C = last 5 %. Returns the table (one row per product)."""
    t = summary.sort_values([by, "StockCode"], ascending=[False, True]).reset_index(drop=True)
    total = t[by].sum()
    t["cum_share_%"] = (100 * t[by].cumsum() / total).round(3)
    t["product_rank_%"] = (100 * (np.arange(len(t)) + 1) / len(t)).round(3)
    prev = t["cum_share_%"].shift(fill_value=0.0)          # share BEFORE this product: a product that crosses 80 % is still A
    t["abc"] = np.where(prev < 80, "A", np.where(prev < 95, "B", "C"))
    return t


def pareto_findings(table, by="revenue"):
    """Computed sentences for the report (no number is typed by hand)."""
    n = len(table)
    a = int((table["abc"] == "A").sum())
    c = int((table["abc"] == "C").sum())
    top10 = table.head(max(1, int(round(0.1 * n))))
    return [f"{a:,} of {n:,} products ({100 * a / n:.1f} %) make the first 80 % of {by} (class A).",
            f"The best 10 % of products ({len(top10):,}) make {top10['cum_share_%'].iloc[-1]:.1f} % of {by}.",
            f"{c:,} products ({100 * c / n:.1f} %) together make only the last 5 % of {by} (class C)."]


def slow_movers(summary, max_units=10):
    """Products that sold at most `max_units` units in the whole period (candidates for clearance or delisting)."""
    s = summary[summary["units"] <= max_units]
    return s.sort_values(["units", "revenue", "StockCode"]).reset_index(drop=True)


def best_and_least(summary, n=10):
    """(best by units, best by revenue, best by baskets, least by units) - tables of n rows; ties are listed, not hidden."""
    best_units = summary.sort_values(["units", "StockCode"], ascending=[False, True]).head(n).reset_index(drop=True)
    best_rev = summary.sort_values(["revenue", "StockCode"], ascending=[False, True]).head(n).reset_index(drop=True)
    best_inv = summary.sort_values(["invoices", "StockCode"], ascending=[False, True]).head(n).reset_index(drop=True)
    least = summary.sort_values(["units", "invoices", "StockCode"]).head(n).reset_index(drop=True)
    return best_units, best_rev, best_inv, least


# ----------------------------------------------------------------------
# baseline: best-selling products (popularity)
# ----------------------------------------------------------------------
def popularity_ranking(basket):
    """StockCodes ordered by the number of baskets that contain them (most popular first; ties by code)."""
    counts = np.asarray(basket.matrix.sum(axis=0)).ravel()
    order = np.lexsort((basket.items, -counts))
    return pd.DataFrame({"StockCode": basket.items[order], "baskets": counts[order].astype(int)})


def recommend_popular(ranking, cart, n=DEFAULT_TOP_N):
    """The n most popular products that are not in the cart yet."""
    cart = {str(c) for c in cart}
    return [c for c in ranking["StockCode"] if c not in cart][:n]


# ----------------------------------------------------------------------
# rule-based recommender
# ----------------------------------------------------------------------
class RuleRecommender:
    """Recommend with association rules: every rule whose left side is inside the cart and whose right side is not
    votes for its right-side product. A product's score is the best rule that points to it (default: confidence;
    ties by lift, then support). With `fallback` the list is filled up with the most popular products.

    rules: table from `generate_rules` (frozenset columns) - loaded files work as well.
    ranking: optional `popularity_ranking(...)` used for the fallback."""

    SCORES = ("confidence", "lift", "support")

    def __init__(self, rules, ranking=None, score="confidence"):
        if score not in self.SCORES:
            raise ValueError(f"score must be one of {self.SCORES}")
        self.score, self.ranking = score, ranking
        r = rules.copy()
        for col in ("antecedents", "consequents"):
            r[col] = r[col].map(lambda s: frozenset(str(x) for x in s))
        r = r[r["consequents"].map(len) == 1].reset_index(drop=True)      # one product per rule on the right
        self.rules = r
        # plain python lists: the evaluation calls recommend() thousands of times
        self._ante = list(r["antecedents"])
        self._target = [next(iter(c)) for c in r["consequents"]]
        self._conf, self._lift, self._sup = (r[c].to_numpy(float) for c in ("confidence", "lift", "support"))
        self._score = r[score].to_numpy(float)
        self._by_item = {}                                               # antecedent item -> rule rows
        for i, ante in enumerate(self._ante):
            for it in ante:
                self._by_item.setdefault(it, []).append(i)

    def _candidates(self, cart):
        cart = {str(c) for c in cart}
        seen, rows = set(), []
        for it in cart:
            for i in self._by_item.get(it, ()):
                if i not in seen:
                    seen.add(i)
                    if self._ante[i] <= cart and self._target[i] not in cart:
                        rows.append(i)
        return rows

    def recommend(self, cart, n=DEFAULT_TOP_N, fallback=False):
        """Table: StockCode, score, confidence, lift, support, source ('rule' or 'popular'), rule (left side)."""
        best = {}
        for i in self._candidates(cart):
            key = (round(self._score[i], 9), round(self._lift[i], 9), round(self._sup[i], 9))
            t = self._target[i]
            if t not in best or key > best[t][0]:
                best[t] = (key, i)
        order = sorted(best.items(), key=lambda kv: (tuple(-v for v in kv[1][0]), kv[0]))
        out = [{"StockCode": t, "score": float(self._score[i]), "confidence": float(self._conf[i]),
                "lift": float(self._lift[i]), "support": float(self._sup[i]), "source": "rule",
                "rule": " + ".join(sorted(self._ante[i]))} for t, (_, i) in order[:n]]
        if fallback and len(out) < n and self.ranking is not None:
            have = {o["StockCode"] for o in out}
            for c in recommend_popular(self.ranking, set(map(str, cart)) | have, n - len(out)):
                out.append({"StockCode": c, "score": np.nan, "confidence": np.nan, "lift": np.nan,
                            "support": np.nan, "source": "popular", "rule": ""})
        return pd.DataFrame(out, columns=["StockCode", "score", "confidence", "lift", "support", "source", "rule"])

    def explain(self, cart, names, n=DEFAULT_TOP_N, fallback=False):
        """Recommendations with product names and a plain-language reason (numbers come from the rule table)."""
        rec = self.recommend(cart, n, fallback)
        rec["Product"] = rec["StockCode"].map(lambda c: str(names.get(c, c)))
        def why(r):
            if r["source"] == "popular":
                return "one of the best-selling products (no association rule matches this cart)"
            left = " + ".join(str(names.get(c, c)) for c in r["rule"].split(" + "))
            return (f"{r['confidence']:.0%} of the baskets with [{left}] also contain it "
                    f"(lift {r['lift']:.1f}, support {r['support']:.1%})")
        rec["Why"] = rec.apply(why, axis=1)
        return rec[["Product", "StockCode", "source", "confidence", "lift", "support", "Why"]]

    def coverage(self):
        """Number of distinct products that can be recommended by some rule."""
        return int(self.rules["consequents"].map(lambda s: next(iter(s))).nunique())


def bought_together(rules, stock_code, names, n=10, by="lift"):
    """Products that go with ONE product (rules with exactly that product on the left): for a product page."""
    code = str(stock_code)
    r = rules[rules["antecedents"].map(lambda s: {str(x) for x in s} == {code})]
    r = r.sort_values([by, "support"], ascending=False).head(n)
    return pd.DataFrame({"Product": r["consequents"].map(lambda s: str(names.get(next(iter(s)), next(iter(s))))),
                         "confidence": r["confidence"].round(3).to_numpy(), "lift": r["lift"].round(2).to_numpy(),
                         "support": r["support"].round(4).to_numpy()})


# ----------------------------------------------------------------------
# evaluation without leakage
# ----------------------------------------------------------------------
def split_baskets(basket, test_fraction=0.2, seed=42):
    """Random train / test split of the baskets (same items, same columns). Rules and popularity must be learned from
    the train part only."""
    n = basket.n_baskets
    rng = np.random.default_rng(seed)
    test_idx = np.sort(rng.choice(n, size=int(round(test_fraction * n)), replace=False))
    mask = np.ones(n, dtype=bool)
    mask[test_idx] = False
    def part(idx, label):
        info = dict(basket.info)
        info.update({"baskets": int(len(idx)), "split": label, "split_seed": int(seed)})
        return Baskets(matrix=basket.matrix[idx].tocsr(), items=basket.items, names=basket.names, info=info)
    return part(np.flatnonzero(mask), "train"), part(test_idx, "test")


def _loo_cases(test, min_items=2, seed=42):
    """One (cart, hidden item) pair per test basket with at least `min_items` items: a random item is hidden."""
    rng = np.random.default_rng(seed)
    X = test.matrix.tocsr()
    cases = []
    for r in range(X.shape[0]):
        cols = X.indices[X.indptr[r]:X.indptr[r + 1]]
        if len(cols) < min_items:
            continue
        hide = cols[rng.integers(len(cols))]
        cart = [test.items[c] for c in cols if c != hide]
        cases.append((cart, test.items[hide]))
    return cases


def evaluate_recommenders(train, test, recommenders, ns=(1, 3, 5, 10), min_items=2, seed=42):
    """Leave-one-out evaluation. `recommenders`: {name: function(cart, n) -> list of StockCodes}.
    For every test basket with >= min_items products one product is hidden; the recommender sees the rest and gets
    a hit at n if the hidden product is among its first n recommendations. Returns a table with hit rates and the
    share of carts for which the recommender had at least one suggestion of its own ('answered_%')."""
    cases = _loo_cases(test, min_items, seed)
    rows = []
    for name, fn in recommenders.items():
        hits = {n: 0 for n in ns}
        answered = 0
        nmax = max(ns)
        for cart, hidden in cases:
            rec = list(fn(cart, nmax))
            answered += bool(rec)
            for n in ns:
                hits[n] += hidden in rec[:n]
        total = max(len(cases), 1)
        row = {"recommender": name, "test_carts": len(cases), "answered_%": round(100 * answered / total, 1)}
        row.update({f"hit@{n}_%": round(100 * hits[n] / total, 2) for n in ns})
        rows.append(row)
    return pd.DataFrame(rows)


def build_recommenders(train, min_support, min_confidence=0.30, min_lift=1.2, score="confidence", max_len=3):
    """Fit everything on the TRAIN baskets: popularity ranking, rules (exact miner) and the three recommenders:
    popular (baseline), rules only, hybrid (rules, then popular products to fill the list)."""
    ranking = popularity_ranking(train)
    itemsets, _ = mine_itemsets(train, min_support, "fast", max_len)
    rules = generate_rules(itemsets, min_confidence, min_lift)
    rr = RuleRecommender(rules, ranking, score=score)
    fns = {"popular (baseline)": lambda cart, n: recommend_popular(ranking, cart, n),
           f"rules only (min_support {min_support:g})": lambda cart, n: rr.recommend(cart, n)["StockCode"].tolist(),
           f"rules + popular (min_support {min_support:g})":
               lambda cart, n: rr.recommend(cart, n, fallback=True)["StockCode"].tolist()}
    return rr, rules, fns


def compare_support_levels(train, test, supports, min_confidence=0.30, min_lift=1.2, ns=(1, 3, 5, 10), seed=42):
    """Hit rates of the popularity baseline and of the rule recommenders at several min_support values (train only)."""
    parts, info = [], []
    for ms in sorted(supports, reverse=True):
        rr, rules, fns = build_recommenders(train, ms, min_confidence, min_lift)
        res = evaluate_recommenders(train, test, fns, ns=ns, seed=seed)
        res.insert(1, "min_support", ms)
        res["rules"] = len(rules)
        res["products_recommendable"] = rr.coverage()
        parts.append(res)
    out = pd.concat(parts, ignore_index=True)
    base = out[out["recommender"] == "popular (baseline)"].drop_duplicates("recommender").copy()
    base[["min_support", "rules", "products_recommendable"]] = np.nan          # the baseline uses no rules
    rest = out[out["recommender"] != "popular (baseline)"]
    return pd.concat([base, rest], ignore_index=True)


# ----------------------------------------------------------------------
# charts (title + axis labels)
# ----------------------------------------------------------------------
def plot_pareto(table, by="revenue"):
    import plotly.graph_objects as go
    fig = go.Figure(go.Scatter(x=table["product_rank_%"], y=table["cum_share_%"], mode="lines", name=f"cumulative {by}"))
    fig.add_hline(y=80, line_dash="dash")
    fig.update_layout(title=f"Concentration of {by}: how few products make most of it",
                      xaxis_title="Share of products (best first, %)", yaxis_title=f"Cumulative share of {by} (%)")
    return fig


def plot_recommender_comparison(results, n_col="hit@5_%"):
    import plotly.express as px
    d = results.copy()
    d["label"] = d["recommender"]
    k = n_col.replace("hit@", "").replace("_%", "")
    fig = px.bar(d, x="label", y=n_col, text=n_col, title=f"Hidden product found in the top {k} recommendations (test baskets)")
    fig.update_layout(xaxis_title="Recommender", yaxis_title="Hit rate (% of test carts)")
    return fig
