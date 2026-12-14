"""
what_if_analysis.py - Stage 11 (bonus): What-If simulator logic (no Streamlit inside, so it is testable).
Scenario 1/2: change a customer's Recency / Frequency / Monetary -> saved preprocessor + saved K-Means predict the segment.
Scenario 3  : change min_support -> the itemsets and rules are re-mined from the saved basket matrix.
Predictions show what the MODEL would say, they do not prove cause and effect.
"""
import pandas as pd

from .association_rules import fast_itemsets, generate_rules
from .customer_segmentation import predict_cluster
from .feature_engineering import RFM_COLUMNS
from .recommendations import RuleRecommender

MIN_SUPPORT_FLOOR = 0.005          # = item floor used when the basket matrix was built


def customer_what_if(model, preprocessor, cmap, original, changes):
    """original/changes: dicts with Recency, Frequency, Monetary. Returns (original cluster, modified cluster, modified values)."""
    mod = dict(original)
    mod.update({k: float(v) for k, v in changes.items() if k in RFM_COLUMNS})
    for k, v in mod.items():
        if k in ("Frequency",) and v < 1:
            raise ValueError("Frequency must be at least 1 order.")
        if k in ("Recency", "Monetary") and v < 0:
            raise ValueError(f"{k} cannot be negative.")
    a = int(predict_cluster(model, preprocessor, original, cmap)[0])
    b = int(predict_cluster(model, preprocessor, mod, cmap)[0])
    return a, b, mod


def support_what_if(basket, min_support, min_confidence=0.30, min_lift=1.2):
    """Re-mine with a new min_support (exact fast miner, itemsets <= 3). Returns itemsets, rules, seconds."""
    if min_support < MIN_SUPPORT_FLOOR:
        raise ValueError(f"min_support below {MIN_SUPPORT_FLOOR:.1%} is not available (items rarer than that were dropped).")
    itemsets, secs = fast_itemsets(basket, min_support, 3)
    return itemsets, generate_rules(itemsets, min_confidence, min_lift), secs


def recommendation_change(rules_a, rules_b, cart, names, n=5):
    """Top-n recommendations for the same cart under two rule sets (side by side)."""
    ra = RuleRecommender(rules_a).recommend(cart, n)
    rb = RuleRecommender(rules_b).recommend(cart, n)
    f = lambda r: [str(names.get(c, c)) for c in r["StockCode"]] + [""] * (n - len(r))
    return pd.DataFrame({"Original": f(ra), "Modified": f(rb)})
