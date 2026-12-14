"""
Stage 6 - market-basket analysis with Apriori and FP-Growth.

Definitions used in this project (all computed, nothing typed by hand):
  * basket  = one invoice (net sales only: lines cancelled in full later are excluded)
  * item    = one product (StockCode; the most frequent Description is used as its name)
  * support(X)        = share of baskets that contain every item of X
  * confidence(A->B)  = support(A and B) / support(A)   "of the baskets with A, how many also have B"
  * lift(A->B)        = confidence / support(B)          > 1: A and B appear together more often than by chance
  * leverage(A->B)    = support(A and B) - support(A) * support(B)
  * conviction(A->B)  = (1 - support(B)) / (1 - confidence)   (infinite when confidence = 1)

Design decisions
  * Baskets with a single product cannot show a co-purchase, so they are left out of the basket universe
    (`min_basket_size=2`); the number left out is reported. Support is therefore "share of multi-item invoices".
  * Items that appear in fewer than `min_item_support` of the baskets are dropped when the matrix is built
    (default 0.5 %). This keeps the saved matrix small, and it is also the lowest min_support that can be mined
    from it (a lower value raises an error that says so).
  * Both algorithms come from `mlxtend` and must return the SAME frequent itemsets; only speed differs.
    Apriori is called with `low_memory=True`: identical result, but the default mode builds a huge candidate
    table and ran out of memory (killed process) on a 33,000-basket benchmark.
  * Rules are generated here (not with mlxtend.association_rules) so that every formula is visible in the report and
    the code does not depend on the version-specific signature of that function; a test cross-checks both.
  * `max_len=3` by default: rules with up to 2 items on the left and 1 on the right are enough for recommendations
    and keep the run time and the number of rules manageable.

Speed (added after the first real run, where section 8.2 ran for tens of minutes and had to be interrupted:
1,558 items x 36,000 baskets at min_support 0.5 % means a huge number of frequent pairs/triples)
  * `Baskets.sample(n)`: random sample of baskets. Supports are unbiased estimates of the full-data supports
    (standard error about 0.3 percentage points at 10 % support for 12,000 baskets); rules are "close enough".
  * `fast_itemsets`: EXACT frequent itemsets up to size 3 with sparse matrix products (seconds instead of minutes).
    Used for the min_support sensitivity table; tests compare it with brute-force counting.
  * `mine_itemsets(..., max_pairs=...)`: a guard for the two mlxtend algorithms. If min_support would give more
    frequent pairs than `max_pairs` the call stops at once with a clear message instead of running "forever".
"""
import json
import os
import time
from dataclasses import dataclass, field
from itertools import combinations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import scipy.sparse as sp
from mlxtend.frequent_patterns import apriori, fpgrowth

ALGORITHMS = ("apriori", "fpgrowth")
DEFAULT_MIN_ITEM_SUPPORT = 0.005      # floor of the saved basket matrix
DEFAULT_MAX_LEN = 3
DEFAULT_MIN_CONFIDENCE = 0.30
DEFAULT_MIN_LIFT = 1.2
DEFAULT_SUPPORTS = (0.03, 0.02, 0.015, 0.01)
DEFAULT_MAX_PAIRS = 15_000             # guard: more frequent pairs than this makes Apriori (mlxtend) take minutes
ASSOC_DIR = os.path.join("data", "processed")
SEP = "|"                              # separates StockCodes inside one saved cell


# ----------------------------------------------------------------------
# baskets
# ----------------------------------------------------------------------
@dataclass
class Baskets:
    """Boolean basket x item matrix (scipy CSR) plus the item names and a short report."""
    matrix: sp.csr_matrix
    items: np.ndarray                              # StockCode of every column
    names: pd.Series                               # StockCode -> product name
    info: dict = field(default_factory=dict)

    @property
    def n_baskets(self):
        return int(self.matrix.shape[0])

    def item_support(self):
        sup = np.asarray(self.matrix.mean(axis=0)).ravel()
        return pd.Series(sup, index=self.items, name="support")

    def item_table(self, sort=True):
        """One row per item. sort=False keeps the matrix column order (needed when saving)."""
        counts = np.asarray(self.matrix.sum(axis=0)).ravel()
        out = pd.DataFrame({"StockCode": self.items, "Description": self.names.reindex(self.items).values,
                            "baskets": counts.astype(int), "support": counts / max(self.n_baskets, 1)})
        if sort:
            out = out.sort_values(["baskets", "StockCode"], ascending=[False, True])
        return out.reset_index(drop=True)

    def sample(self, n_baskets, seed=42):
        """Random sample of baskets (same items). Supports stay unbiased; run times drop roughly in proportion."""
        if n_baskets is None or n_baskets >= self.n_baskets:
            return self
        idx = np.sort(np.random.default_rng(seed).choice(self.n_baskets, size=int(n_baskets), replace=False))
        info = dict(self.info)
        info.update({"baskets_before_sampling": int(self.n_baskets), "baskets": int(len(idx)), "sample_seed": int(seed),
                     "avg_items_per_basket_after_filter": round(float(self.matrix[idx].sum(axis=1).mean()), 2),
                     "baskets_with_2plus_kept_items": int((np.asarray(self.matrix[idx].sum(axis=1)).ravel() >= 2).sum())})
        return Baskets(matrix=self.matrix[idx].tocsr(), items=self.items, names=self.names, info=info)

    def to_frame(self):
        """Sparse boolean DataFrame (columns = StockCode) in the format mlxtend expects."""
        return pd.DataFrame.sparse.from_spmatrix(self.matrix, columns=[str(i) for i in self.items])


def build_basket_matrix(clean_df, min_item_support=DEFAULT_MIN_ITEM_SUPPORT, min_basket_size=2, countries=None):
    """One basket per invoice from the cleaned data (net sales only; guests are kept: no CustomerID is needed)."""
    from .data_preprocessing import build_product_lookup
    if "IsReversed" not in clean_df.columns:
        raise ValueError("The cleaned data has no 'IsReversed' column: re-run notebook section 4 (Stage 2/3b) first.")
    df = clean_df
    n_lines_total = len(df)
    df = df[~df["IsReversed"].astype(bool)]
    n_lines_net = len(df)
    if countries is not None:
        df = df[df["Country"].isin(list(countries))]
    names = build_product_lookup(clean_df)
    names.index = names.index.astype(str)           # same type as the StockCodes used below
    pairs = df[["Invoice", "StockCode"]].astype({"Invoice": str, "StockCode": str}).drop_duplicates()
    n_invoices_net = int(pairs["Invoice"].nunique())

    size = pairs.groupby("Invoice")["StockCode"].transform("size")
    universe = pairs[size >= min_basket_size]
    n_baskets = int(universe["Invoice"].nunique())
    if n_baskets == 0:
        raise ValueError("No basket has enough items: check the country filter and min_basket_size.")

    inv_codes, inv_idx = np.unique(universe["Invoice"].to_numpy(), return_inverse=True)
    item_codes, item_idx = np.unique(universe["StockCode"].to_numpy(), return_inverse=True)
    full = sp.csr_matrix((np.ones(len(universe), dtype=bool), (inv_idx, item_idx)),
                         shape=(len(inv_codes), len(item_codes)))
    support = np.asarray(full.mean(axis=0)).ravel()
    keep = np.flatnonzero(support >= min_item_support - 1e-12)
    if len(keep) == 0:
        raise ValueError(f"No item reaches the item support floor of {min_item_support:.2%}.")
    matrix = full[:, keep].tocsr()
    items = item_codes[keep]
    info = {"lines_in_cleaned_data": int(n_lines_total), "lines_net_sales": int(n_lines_net),
            "countries": list(countries) if countries is not None else "all",
            "invoices_net_sales": n_invoices_net, "min_basket_size": int(min_basket_size),
            "invoices_left_out_too_small": n_invoices_net - n_baskets, "baskets": n_baskets,
            "items_before_filter": int(len(item_codes)), "min_item_support": float(min_item_support),
            "items_kept": int(len(items)), "avg_items_per_basket_after_filter": round(float(matrix.sum(axis=1).mean()), 2),
            "baskets_with_2plus_kept_items": int((np.asarray(matrix.sum(axis=1)).ravel() >= 2).sum())}
    return Baskets(matrix=matrix, items=items.astype(str), names=names.astype(str), info=info)


# ----------------------------------------------------------------------
# frequent itemsets: Apriori and FP-Growth
# ----------------------------------------------------------------------
def _check_support(basket, min_support):
    floor = basket.info.get("min_item_support", 0.0)
    if min_support < floor - 1e-12:
        raise ValueError(f"min_support {min_support:.4f} is below the floor {floor:.4f} of this basket matrix "
                         f"(items rarer than the floor were removed). Rebuild it with a lower min_item_support.")
    if not 0 < min_support <= 1:
        raise ValueError("min_support must be between 0 and 1.")


class TooSlowError(ValueError):
    """min_support gives so many frequent pairs that Apriori / FP-Growth (mlxtend) would run for minutes."""


def _pair_counts(basket, min_support):
    """(frequent item positions, boolean matrix of frequent pairs, pair-count matrix, min count) - one sparse product."""
    n = basket.n_baskets
    min_count = int(np.ceil(min_support * n - 1e-9))
    X = basket.matrix.tocsr()
    item_count = np.asarray(X.sum(axis=0)).ravel()
    freq = np.flatnonzero(item_count >= min_count)
    Xf = X[:, freq].astype(np.float32).tocsr()
    C = (Xf.T @ Xf).toarray()
    return freq, Xf, C, min_count


def count_frequent_pairs(basket, min_support):
    """Number of frequent pairs at this min_support (cheap: used by the guard)."""
    freq, _, C, min_count = _pair_counts(basket, min_support)
    return int((np.triu(C >= min_count, 1)).sum())


def _make_table(itemsets, supports, n_baskets):
    table = pd.DataFrame({"itemsets": [frozenset(x) for x in itemsets], "support": np.asarray(supports, dtype=float)})
    table["length"] = table["itemsets"].map(len)
    table["count"] = np.rint(table["support"] * n_baskets).astype(int)
    table = table.assign(_k=table["itemsets"].map(lambda s: SEP.join(sorted(s)))).sort_values(
        ["support", "length", "_k"], ascending=[False, True, True]).drop(columns="_k").reset_index(drop=True)
    return table


def fast_itemsets(basket, min_support, max_len=DEFAULT_MAX_LEN):
    """EXACT frequent itemsets of size 1..3 with sparse matrix products (no candidate generation in Python).
    Same table format as `mine_itemsets`; returns (table, seconds). Only max_len <= 3 is supported."""
    if max_len > 3:
        raise ValueError("fast_itemsets supports itemsets of at most 3 items (use apriori/fpgrowth for more).")
    _check_support(basket, min_support)
    t0 = time.perf_counter()
    n = basket.n_baskets
    freq, Xf, C, min_count = _pair_counts(basket, min_support)
    codes = basket.items[freq]
    sets, counts = [[c] for c in codes], list(np.diag(C).astype(int))
    ok = C >= min_count
    if max_len >= 2:
        iu, ju = np.nonzero(np.triu(ok, 1))
        sets += [[codes[i], codes[j]] for i, j in zip(iu, ju)]
        counts += list(C[iu, ju].astype(int))
    if max_len >= 3:
        Xc = Xf.tocsc()
        for i in range(len(freq)):
            cols = np.flatnonzero(ok[i, i + 1:]) + i + 1       # items j > i whose pair (i, j) is frequent
            if len(cols) < 2:
                continue
            rows = Xc.indices[Xc.indptr[i]:Xc.indptr[i + 1]]    # baskets that contain item i
            sub = Xf[rows][:, cols]
            T = (sub.T @ sub).tocoo()                           # T[j, k] = baskets with i, j and k
            m = (T.row < T.col) & (T.data >= min_count)
            for a, b, c in zip(T.row[m], T.col[m], T.data[m]):
                sets.append([codes[i], codes[cols[a]], codes[cols[b]]])
                counts.append(int(c))
    table = _make_table(sets, np.asarray(counts) / n, n)
    return table, time.perf_counter() - t0


def mine_itemsets(basket, min_support, algorithm="fpgrowth", max_len=DEFAULT_MAX_LEN, max_pairs=DEFAULT_MAX_PAIRS):
    """Frequent itemsets with 'apriori' or 'fpgrowth' (mlxtend), or 'fast' (exact sparse version, size <= 3).
    Returns (table, seconds); table columns: itemsets (frozenset of StockCode), support, count, length.
    `max_pairs`: stop with TooSlowError if there would be more frequent pairs than this (None = no guard)."""
    if algorithm == "fast":
        return fast_itemsets(basket, min_support, max_len)
    if algorithm not in ALGORITHMS:
        raise ValueError(f"algorithm must be one of {ALGORITHMS + ('fast',)}, not {algorithm!r}")
    _check_support(basket, min_support)
    if max_pairs is not None:
        n_pairs = count_frequent_pairs(basket, min_support)
        if n_pairs > max_pairs:
            raise TooSlowError(f"min_support {min_support:g} gives {n_pairs:,} frequent pairs (limit {max_pairs:,}): "
                               f"{algorithm} would run for minutes. Use a higher min_support, sample fewer baskets "
                               f"(basket.sample(n)), or pass max_pairs=None to run it anyway.")
    frame = basket.to_frame()
    t0 = time.perf_counter()
    if algorithm == "apriori":
        raw = apriori(frame, min_support=min_support, use_colnames=True, max_len=max_len, low_memory=True)
    else:
        raw = fpgrowth(frame, min_support=min_support, use_colnames=True, max_len=max_len)
    seconds = time.perf_counter() - t0
    return _make_table(raw["itemsets"], raw["support"], basket.n_baskets), seconds


def itemsets_identical(a, b, tol=1e-9):
    """Same itemsets and the same supports (order does not matter)."""
    da, db = dict(zip(a["itemsets"], a["support"])), dict(zip(b["itemsets"], b["support"]))
    return set(da) == set(db) and all(abs(da[k] - db[k]) <= tol for k in da)


def compare_algorithms(basket, supports=DEFAULT_SUPPORTS, max_len=DEFAULT_MAX_LEN, max_pairs=DEFAULT_MAX_PAIRS):
    """Run both algorithms at every min_support: same result? how long? (one row per support and algorithm).
    A min_support that would make the algorithms run for minutes (see `max_pairs`) is skipped with a message."""
    rows = []
    for ms in sorted(supports, reverse=True):
        res = {}
        try:
            for algo in ALGORITHMS:
                res[algo] = mine_itemsets(basket, ms, algo, max_len, max_pairs)
        except TooSlowError as e:
            print(f"skipped min_support {ms:g}: {e}")
            continue
        same = itemsets_identical(res["apriori"][0], res["fpgrowth"][0])
        for algo in ALGORITHMS:
            table, sec = res[algo]
            rows.append({"min_support": ms, "algorithm": algo, "itemsets": len(table),
                         "seconds": round(sec, 2), "identical_to_other": same})
    return pd.DataFrame(rows, columns=["min_support", "algorithm", "itemsets", "seconds", "identical_to_other"])


# ----------------------------------------------------------------------
# rules
# ----------------------------------------------------------------------
def generate_rules(itemsets, min_confidence=DEFAULT_MIN_CONFIDENCE, min_lift=DEFAULT_MIN_LIFT, single_consequent=True):
    """Association rules from frequent itemsets (support of every part is known because all subsets of a frequent
    itemset are frequent). Columns: antecedents, consequents (frozensets), antecedent_support, consequent_support,
    support, confidence, lift, leverage, conviction."""
    sup = dict(zip(itemsets["itemsets"], itemsets["support"]))
    rows = []
    for items, s_ab in sup.items():
        if len(items) < 2:
            continue
        members = sorted(items)
        if single_consequent:
            splits = [(frozenset(set(members) - {c}), frozenset([c])) for c in members]
        else:
            splits = []
            for r in range(1, len(members)):
                for ante in combinations(members, r):
                    splits.append((frozenset(ante), frozenset(set(members) - set(ante))))
        for ante, cons in splits:
            s_a, s_b = sup.get(ante), sup.get(cons)
            if s_a is None or s_b is None:            # cannot happen for a complete itemset table
                continue
            conf = s_ab / s_a
            lift = conf / s_b
            if conf < min_confidence - 1e-12 or lift < min_lift - 1e-12:
                continue
            conv = np.inf if conf >= 1 - 1e-12 else (1 - s_b) / (1 - conf)
            rows.append({"antecedents": ante, "consequents": cons, "antecedent_support": s_a,
                         "consequent_support": s_b, "support": s_ab, "confidence": conf, "lift": lift,
                         "leverage": s_ab - s_a * s_b, "conviction": conv})
    cols = ["antecedents", "consequents", "antecedent_support", "consequent_support", "support",
            "confidence", "lift", "leverage", "conviction"]
    rules = pd.DataFrame(rows, columns=cols)
    if rules.empty:
        return rules
    key = rules["antecedents"].map(lambda s: SEP.join(sorted(s))) + ">" + rules["consequents"].map(lambda s: SEP.join(sorted(s)))
    # sort keys are rounded so that mathematically equal values (e.g. A->B and B->A have the same lift) are not
    # ordered by floating-point noise: the order is then the same on every machine
    rules = rules.assign(_k=key, _l=rules["lift"].round(9), _c=rules["confidence"].round(9),
                         _s=rules["support"].round(9))
    rules = rules.sort_values(["_l", "_c", "_s", "_k"], ascending=[False, False, False, True])
    return rules.drop(columns=["_k", "_l", "_c", "_s"]).reset_index(drop=True)


def rules_identical(a, b, tol=1e-9):
    ka = {(r.antecedents, r.consequents): (r.support, r.confidence, r.lift) for r in a.itertuples()}
    kb = {(r.antecedents, r.consequents): (r.support, r.confidence, r.lift) for r in b.itertuples()}
    return set(ka) == set(kb) and all(np.allclose(ka[k], kb[k], atol=tol) for k in ka)


def filter_rules(rules, min_support=0.0, min_confidence=0.0, min_lift=0.0, max_antecedent_items=None):
    mask = (rules["support"] >= min_support - 1e-12) & (rules["confidence"] >= min_confidence - 1e-12) & \
           (rules["lift"] >= min_lift - 1e-12)
    if max_antecedent_items is not None:
        mask &= rules["antecedents"].map(len) <= max_antecedent_items
    return rules[mask].reset_index(drop=True)


def name_items(items, names, max_len=None):
    """'Product A + Product B' for a set of StockCodes (sorted by code; truncated if max_len is given)."""
    out = " + ".join(str(names.get(c, c)) for c in sorted(items))
    return out if max_len is None or len(out) <= max_len else out[:max_len - 1] + "…"


def rules_table(rules, names, top=None, max_len=None):
    """Readable table (product names instead of codes) for the notebook and the app."""
    r = rules if top is None else rules.head(top)
    out = pd.DataFrame({
        "if the basket has": [name_items(a, names, max_len) for a in r["antecedents"]],
        "it also has": [name_items(c, names, max_len) for c in r["consequents"]],
        "support": r["support"].round(4).to_numpy(), "confidence": r["confidence"].round(3).to_numpy(),
        "lift": r["lift"].round(2).to_numpy()})
    return out.reset_index(drop=True)


def itemsets_table(itemsets, names, min_length=2, top=20, max_len=None):
    t = itemsets[itemsets["length"] >= min_length].head(top)
    return pd.DataFrame({"itemset": [name_items(s, names, max_len) for s in t["itemsets"]],
                         "items": t["length"].to_numpy(), "baskets": t["count"].to_numpy(),
                         "support": t["support"].round(4).to_numpy()}).reset_index(drop=True)


def rule_sentence(row, names, n_baskets=None):
    """One plain sentence whose numbers all come from the rule row."""
    ante, cons = name_items(row["antecedents"], names), name_items(row["consequents"], names)
    txt = (f"{row['confidence']:.0%} of the baskets with [{ante}] also contain [{cons}] "
           f"(support {row['support']:.2%}, lift {row['lift']:.1f}: {row['lift']:.1f} times more often than by chance")
    if n_baskets:
        txt += f"; {int(round(row['support'] * n_baskets)):,} baskets"
    return txt + ")."


# ----------------------------------------------------------------------
# choosing min_support
# ----------------------------------------------------------------------
def min_support_sensitivity(basket, supports=DEFAULT_SUPPORTS, min_confidence=DEFAULT_MIN_CONFIDENCE,
                            min_lift=DEFAULT_MIN_LIFT, algorithm="fast", max_len=DEFAULT_MAX_LEN):
    """How many frequent items / itemsets / rules each min_support gives (one row per value).
    algorithm="fast" (default) is the exact sparse miner; the counts are the same as with apriori / fpgrowth."""
    sup = basket.item_support()
    rows = []
    for ms in sorted(supports, reverse=True):
        table, sec = mine_itemsets(basket, ms, algorithm, max_len)
        rules = generate_rules(table, min_confidence, min_lift)
        rows.append({"min_support": ms, "frequent_items": int((sup >= ms - 1e-12).sum()), "itemsets": len(table),
                     "pairs": int((table["length"] == 2).sum()), "triples": int((table["length"] == 3).sum()),
                     "rules": len(rules), "max_lift": round(float(rules["lift"].max()), 2) if len(rules) else np.nan,
                     "seconds": round(sec, 2)})
    return pd.DataFrame(rows)


def suggest_min_support(sens, min_rules=100):
    """Highest min_support (= most reliable rules) that still gives at least `min_rules` rules. Returns (value, why)."""
    ok = sens[sens["rules"] >= min_rules]
    if len(ok):
        ms = float(ok["min_support"].max())
        n = int(ok.loc[ok["min_support"].idxmax(), "rules"])
        return ms, f"min_support = {ms:g}: the highest value that still gives at least {min_rules} rules ({n} rules)."
    ms = float(sens.loc[sens["rules"].idxmax(), "min_support"])
    return ms, (f"min_support = {ms:g}: no value reaches {min_rules} rules, so the value with the most rules is used "
                f"(rules threshold ignored).")


# ----------------------------------------------------------------------
# charts (title + axis labels on every chart)
# ----------------------------------------------------------------------
def plot_support_sensitivity(sens, chosen=None):
    fig = go.Figure()
    fig.add_scatter(x=sens["min_support"], y=sens["itemsets"], mode="lines+markers", name="frequent itemsets",
                    line=dict(color="#4C78A8"))
    fig.add_scatter(x=sens["min_support"], y=sens["rules"], mode="lines+markers", name="rules (after thresholds)",
                    line=dict(color="#F58518"))
    if chosen is not None:
        fig.add_vline(x=chosen, line_dash="dash", line_color="grey", annotation_text=f"chosen {chosen:g}")
    fig.update_layout(title="How many itemsets and rules each minimum support gives", template="plotly_white", height=420,
                      xaxis_title="Minimum support (share of baskets)", yaxis_title="Number (log scale)",
                      yaxis_type="log", xaxis_autorange="reversed")
    return fig


def plot_runtime_comparison(comp):
    fig = go.Figure()
    colors = {"apriori": "#B279A2", "fpgrowth": "#2CA02C"}
    for algo, g in comp.groupby("algorithm"):
        fig.add_scatter(x=g["min_support"], y=g["seconds"], mode="lines+markers", name=algo, line=dict(color=colors.get(algo)))
    fig.update_layout(title="Run time: Apriori vs FP-Growth (same itemsets, different speed)", template="plotly_white",
                      height=420, xaxis_title="Minimum support (share of baskets)", yaxis_title="Seconds",
                      xaxis_autorange="reversed")
    return fig


def plot_top_itemsets(itemsets, names, top=15, min_length=2):
    t = itemsets_table(itemsets, names, min_length=min_length, top=top, max_len=60).iloc[::-1]
    fig = go.Figure(go.Bar(x=t["support"] * 100, y=t["itemset"], orientation="h", marker_color="#4C78A8"))
    fig.update_layout(title=f"Most frequent product combinations (top {len(t)})", template="plotly_white",
                      height=max(380, 28 * len(t) + 140), margin=dict(l=380),
                      xaxis_title="Support (% of baskets)", yaxis_title="Product combination")
    return fig


def plot_top_rules(rules, names, top=15, by="lift"):
    r = rules.sort_values(by, ascending=False).head(top).iloc[::-1]
    labels = [f"{name_items(a, names, 38)} → {name_items(c, names, 38)}" for a, c in zip(r["antecedents"], r["consequents"])]
    fig = go.Figure(go.Bar(x=r[by], y=labels, orientation="h", marker_color="#F58518",
                           customdata=np.c_[r["support"] * 100, r["confidence"] * 100],
                           hovertemplate="%{y}<br>" + by + " %{x:.2f}<br>support %{customdata[0]:.2f}%<br>"
                                         "confidence %{customdata[1]:.1f}%<extra></extra>"))
    fig.update_layout(title=f"Top {len(r)} rules by {by}", template="plotly_white", height=max(400, 30 * len(r) + 150),
                      margin=dict(l=520), xaxis_title=by.capitalize(), yaxis_title="Rule (if → then)")
    return fig


def plot_rules_scatter(rules, names=None):
    nm = names if names is not None else {}
    text = [f"{name_items(a, nm, 50)} → {name_items(c, nm, 50)}" for a, c in
            zip(rules["antecedents"], rules["consequents"])]
    fig = go.Figure(go.Scatter(x=rules["support"] * 100, y=rules["confidence"] * 100, mode="markers", text=text,
                               marker=dict(size=7, color=rules["lift"], colorscale="Viridis", showscale=True,
                                           colorbar=dict(title="Lift"), opacity=0.75),
                               hovertemplate="%{text}<br>support %{x:.2f}%<br>confidence %{y:.1f}%<extra></extra>"))
    fig.update_layout(title="Rules: support vs confidence (colour = lift)", template="plotly_white", height=460,
                      xaxis_title="Support (% of baskets)", yaxis_title="Confidence (%)")
    return fig


# ----------------------------------------------------------------------
# save / load  (small files: the app and What-If #3 read these, no re-cleaning)
# ----------------------------------------------------------------------
def _pack(sets):
    return [SEP.join(sorted(s)) for s in sets]


def _unpack(col):
    return [frozenset(str(x).split(SEP)) for x in col]


def save_association_results(basket, itemsets, rules, comparison, sensitivity, params, data_dir=ASSOC_DIR):
    """Matrix (npz), item table, itemsets, rules, comparison + sensitivity tables, and the settings used (json)."""
    os.makedirs(data_dir, exist_ok=True)
    sp.save_npz(os.path.join(data_dir, "basket_matrix.npz"), basket.matrix.tocsr())
    basket.item_table(sort=False).to_csv(os.path.join(data_dir, "basket_items.csv"), index=False)   # = matrix column order
    it = itemsets.copy()
    it["itemsets"] = _pack(it["itemsets"])
    it.to_csv(os.path.join(data_dir, "frequent_itemsets.csv"), index=False)
    r = rules.copy()
    r["antecedents"], r["consequents"] = _pack(r["antecedents"]), _pack(r["consequents"])
    r.to_csv(os.path.join(data_dir, "association_rules.csv"), index=False)
    comparison.to_csv(os.path.join(data_dir, "algorithm_comparison.csv"), index=False)
    sensitivity.to_csv(os.path.join(data_dir, "min_support_sensitivity.csv"), index=False)
    with open(os.path.join(data_dir, "association_config.json"), "w") as f:
        json.dump({"params": params, "basket_info": basket.info}, f, indent=2, default=str)
    return data_dir


def load_association_results(data_dir=ASSOC_DIR):
    """Everything saved by `save_association_results`; clear error if the notebook section was not run."""
    try:
        matrix = sp.load_npz(os.path.join(data_dir, "basket_matrix.npz")).tocsr()
        items_tbl = pd.read_csv(os.path.join(data_dir, "basket_items.csv"), dtype={"StockCode": str})
        itemsets = pd.read_csv(os.path.join(data_dir, "frequent_itemsets.csv"), dtype={"itemsets": str})
        rules = pd.read_csv(os.path.join(data_dir, "association_rules.csv"), dtype={"antecedents": str, "consequents": str})
        with open(os.path.join(data_dir, "association_config.json")) as f:
            cfg = json.load(f)
        comparison = pd.read_csv(os.path.join(data_dir, "algorithm_comparison.csv"))
        sensitivity = pd.read_csv(os.path.join(data_dir, "min_support_sensitivity.csv"))
    except FileNotFoundError as e:
        raise FileNotFoundError(f"{e}. Run notebook section 8 (Stage 6) first to create the association results.") from e
    itemsets["itemsets"] = _unpack(itemsets["itemsets"])
    rules["antecedents"], rules["consequents"] = _unpack(rules["antecedents"]), _unpack(rules["consequents"])
    names = items_tbl.set_index("StockCode")["Description"]
    basket = Baskets(matrix=matrix, items=items_tbl["StockCode"].astype(str).to_numpy(), names=names, info=cfg["basket_info"])
    assert matrix.shape[1] == len(items_tbl), "basket_items.csv does not match basket_matrix.npz: re-run section 8"
    return {"basket": basket, "itemsets": itemsets, "rules": rules, "comparison": comparison,
            "sensitivity": sensitivity, "params": cfg["params"]}
