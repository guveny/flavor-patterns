"""Frequent itemsets and association rules (RQ1).

Thin wrappers around ``mlxtend.frequent_patterns`` that handle:

* converting our list-of-ingredients recipes into the binary
  basket matrix mlxtend expects;
* returning itemsets and rules as tidy DataFrames with readable
  item names rather than frozensets of column indices.
"""
from __future__ import annotations

from typing import Iterable

import pandas as pd

# mlxtend / sklearn imports kept inside functions so the module
# can be imported for doc purposes without the full env.


def baskets_to_binary(
    baskets: Iterable[list[str]],
    min_basket_size: int = 2,
) -> pd.DataFrame:
    """Convert an iterable of ingredient lists into a one-hot DataFrame.

    Each row is a recipe (basket); each column is an ingredient.
    Values are 0/1.
    """
    from mlxtend.preprocessing import TransactionEncoder

    baskets = [b for b in baskets if len(b) >= min_basket_size]
    te = TransactionEncoder()
    te_ary = te.fit(baskets).transform(baskets)
    return pd.DataFrame(te_ary, columns=te.columns_)


def run_apriori(
    basket_df: pd.DataFrame,
    min_support: float = 0.03,
    max_len: int = 3,
) -> pd.DataFrame:
    """Find frequent itemsets at the given support threshold.

    Defaults (3% support, max itemset size 3) are the values used
    in the final deliverable. Lowering support below 1% makes the
    number of candidate itemsets explode; raising it above 5%
    collapses the output onto 3-4 ubiquitous items.
    """
    from mlxtend.frequent_patterns import apriori

    itemsets = apriori(
        basket_df,
        min_support=min_support,
        use_colnames=True,
        max_len=max_len,
    )
    print(f"[apriori] {len(itemsets)} frequent itemsets at "
          f"min_support={min_support}, max_len={max_len}")
    return itemsets


def derive_rules(
    itemsets: pd.DataFrame,
    metric: str = "lift",
    min_threshold: float = 1.5,
) -> pd.DataFrame:
    """Generate association rules from an itemsets table.

    Uses lift as the default scoring metric. Lift > 1 means the
    antecedent and consequent co-occur more than expected under
    independence; we use 1.5 as the floor for "interesting."
    """
    from mlxtend.frequent_patterns import association_rules

    rules = association_rules(
        itemsets,
        metric=metric,
        min_threshold=min_threshold,
    )
    rules = rules.sort_values("lift", ascending=False).reset_index(drop=True)
    print(f"[apriori] {len(rules)} rules with {metric} >= {min_threshold}")
    return rules


def prettify_rules(rules: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
    """Return a human-readable slice of the top-n rules by lift."""
    cols = ["antecedents", "consequents", "support", "confidence", "lift"]
    subset = rules[cols].head(top_n).copy()
    subset["antecedents"] = subset["antecedents"].apply(
        lambda s: ", ".join(sorted(s))
    )
    subset["consequents"] = subset["consequents"].apply(
        lambda s: ", ".join(sorted(s))
    )
    for col in ("support", "confidence", "lift"):
        subset[col] = subset[col].round(3)
    return subset
