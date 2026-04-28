"""Recipe cleaning rules shared across all notebooks.

Every cleaning decision made in the project is documented here and
applied by ``clean_recipes`` / ``filter_interactions``. Keeping this
in one place means the main notebook and both checkpoints see the
same 228,602-recipe dataset.
"""
from __future__ import annotations

import pandas as pd

# Hand-curated cuisine tags from Food.com's tag set. These are the
# tags we consider "cuisine labels" for RQ3. Note: "asian" and
# "mediterranean" are umbrellas, kept because they're distinct enough
# from their sub-cuisines to act as separate classes.
CUISINE_TAGS = [
    "italian", "mexican", "chinese", "indian", "japanese", "thai",
    "french", "greek", "korean", "vietnamese", "spanish", "moroccan",
    "caribbean", "german", "southern-united-states", "cajun",
    "mediterranean", "middle-eastern", "african", "asian",
]

# Ingredients that appear in >20% of all recipes and overwhelm
# Apriori at realistic support thresholds. We don't always filter
# these (sometimes the point is to observe that they dominate),
# but they're available as a toggle.
UBIQUITOUS_INGREDIENTS = {
    "salt", "butter", "sugar", "eggs", "all-purpose flour", "olive oil",
    "water", "pepper", "onion", "garlic",
}


def clean_recipes(
    recipes: pd.DataFrame,
    max_prep_minutes: int = 1440,
    max_calories: float = 5000.0,
    min_ingredients: int = 2,
) -> pd.DataFrame:
    """Apply the standard cleaning pipeline and return a new DataFrame.

    Cleaning rules, all documented in the project writeup:

    * Drop recipes with prep time > 24 h (data-entry errors).
    * Drop recipes with > 5,000 calories (outliers, not real dishes).
    * Drop recipes with fewer than ``min_ingredients`` items;
      Apriori needs baskets with at least 2 items.
    """
    before = len(recipes)
    df = recipes.copy()

    if "minutes" in df.columns:
        df = df[df["minutes"] <= max_prep_minutes]

    if "calories" in df.columns:
        df = df[df["calories"].fillna(0) <= max_calories]

    if "n_ingredients" in df.columns:
        df = df[df["n_ingredients"] >= min_ingredients]
    elif "ingredients" in df.columns:
        df = df[df["ingredients"].str.len() >= min_ingredients]

    after = len(df)
    print(f"[clean] recipes: {before:,} -> {after:,} "
          f"(dropped {before - after:,}, kept {100 * after / before:.1f}%)")

    return df.reset_index(drop=True)


def filter_interactions(
    interactions: pd.DataFrame,
    valid_recipe_ids: "pd.Series | set",
) -> pd.DataFrame:
    """Keep only interactions whose recipe_id survived cleaning."""
    before = len(interactions)
    if not isinstance(valid_recipe_ids, set):
        valid_recipe_ids = set(valid_recipe_ids)
    df = interactions[interactions["recipe_id"].isin(valid_recipe_ids)].copy()
    after = len(df)
    print(f"[clean] interactions: {before:,} -> {after:,}")
    return df.reset_index(drop=True)


def extract_cuisine_label(tags: list[str]) -> str | None:
    """Return the first tag that matches one of ``CUISINE_TAGS``.

    If a recipe has multiple cuisine tags (e.g., "italian" + "mediterranean")
    we take the first match; this is simple and consistent with how
    Food.com users typically order tags.
    """
    if not isinstance(tags, list):
        return None
    for tag in tags:
        if tag in CUISINE_TAGS:
            return tag
    return None


def add_cuisine_column(recipes: pd.DataFrame) -> pd.DataFrame:
    """Add a ``cuisine`` column derived from the ``tags`` list."""
    df = recipes.copy()
    df["cuisine"] = df["tags"].apply(extract_cuisine_label)
    n_labeled = df["cuisine"].notna().sum()
    print(f"[cuisine] {n_labeled:,} of {len(df):,} recipes tagged "
          f"({100 * n_labeled / len(df):.1f}%)")
    return df


def viable_cuisines(
    recipes: pd.DataFrame,
    min_recipes: int = 500,
) -> list[str]:
    """Return cuisine labels with at least ``min_recipes`` examples.

    We use 500 as the floor so that even after an 80/20 split,
    the test set has at least 100 samples per class, enough to get
    a stable F1 estimate.
    """
    if "cuisine" not in recipes.columns:
        raise ValueError("run add_cuisine_column first")
    counts = recipes["cuisine"].value_counts()
    return counts[counts >= min_recipes].index.tolist()


def filter_top_ingredients(
    recipes: pd.DataFrame,
    top_k: int = 200,
) -> tuple[pd.DataFrame, list[str]]:
    """Restrict each recipe's ingredient list to the top-k most frequent.

    Returns a (filtered_recipes, top_ingredient_names) tuple. We only
    keep recipes with at least 2 of those top ingredients (they're the
    only baskets that contribute edges to the co-occurrence graph).
    """
    all_ingredients = [
        ing for ings in recipes["ingredients"] for ing in ings
    ]
    top = (
        pd.Series(all_ingredients).value_counts().head(top_k).index.tolist()
    )
    top_set = set(top)

    def _subset(ings):
        return [i for i in ings if i in top_set]

    df = recipes.copy()
    df["ingredients_top"] = df["ingredients"].apply(_subset)
    df = df[df["ingredients_top"].str.len() >= 2].reset_index(drop=True)
    print(f"[top-{top_k}] {len(df):,} recipes retained; "
          f"{len(top)} unique ingredients")
    return df, top
