"""Data loading utilities.

Handles two execution contexts:

1. Local / Colab with files already on disk: just find and load them.
2. Colab fresh session: fall back to the Kaggle API to download
   the Food.com dataset on demand.

Only ``load_food_com`` is exported for the notebooks; everything
else is private helper scaffolding.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from ast import literal_eval
from pathlib import Path
from typing import Tuple

import pandas as pd

# ---------------------------------------------------------------------------
# File discovery
# ---------------------------------------------------------------------------

_CANDIDATE_ROOTS = [
    Path("."),
    Path("data"),
    Path("../data"),
    Path("/content"),
    Path("/content/data"),
    Path("/content/sample_data"),
]


def _find_file(name: str) -> Path | None:
    """Return the first existing path that matches ``name`` across
    common project / Colab locations, or ``None`` if not found."""
    for root in _CANDIDATE_ROOTS:
        candidate = root / name
        if candidate.exists():
            return candidate
        # One level of nesting (Kaggle often unzips into a subfolder)
        if root.exists():
            for sub in root.iterdir():
                if sub.is_dir():
                    nested = sub / name
                    if nested.exists():
                        return nested
    return None


# ---------------------------------------------------------------------------
# Kaggle credentials (used only if files aren't already present)
# ---------------------------------------------------------------------------

def _setup_kaggle_credentials() -> None:
    """Ensure ``~/.kaggle/kaggle.json`` exists with 600 perms.

    Looks for a repo-local ``kaggle_config.json`` first (so contributors
    can ship personal creds without committing them), falling back to
    whatever is already at the standard location.
    """
    kaggle_dir = Path.home() / ".kaggle"
    kaggle_json = kaggle_dir / "kaggle.json"

    if kaggle_json.exists():
        kaggle_json.chmod(0o600)
        return

    local = Path("kaggle_config.json")
    if local.exists():
        kaggle_dir.mkdir(parents=True, exist_ok=True)
        with local.open() as f:
            creds = json.load(f)
        with kaggle_json.open("w") as f:
            json.dump(creds, f)
        kaggle_json.chmod(0o600)
        return

    raise RuntimeError(
        "No Kaggle credentials found. Place kaggle.json at ~/.kaggle/kaggle.json "
        "OR add a kaggle_config.json to the repo root. See data/README.md."
    )


def _download_from_kaggle(slug: str, target_dir: Path) -> None:
    """Invoke the kaggle CLI to pull ``slug`` into ``target_dir``."""
    _setup_kaggle_credentials()
    target_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable, "-m", "kaggle", "datasets", "download",
        "-d", slug, "-p", str(target_dir), "--unzip",
    ]
    subprocess.run(cmd, check=True)


# ---------------------------------------------------------------------------
# Public loader
# ---------------------------------------------------------------------------

_RECIPES_FILE = "RAW_recipes.csv"
_INTERACTIONS_FILE = "RAW_interactions.csv"
_KAGGLE_SLUG = "shuyangli94/food-com-recipes-and-user-interactions"


def load_food_com(
    parse_lists: bool = True,
    verbose: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Return ``(recipes_df, interactions_df)`` as pandas DataFrames.

    Tries local disk first; falls back to the Kaggle API if needed.

    Parameters
    ----------
    parse_lists
        If True (the default), string-encoded list columns in the
        recipes DataFrame (``ingredients``, ``tags``, ``nutrition``,
        ``steps``) are parsed into real Python lists via
        ``ast.literal_eval``. This is what every downstream step
        expects, so you almost always want ``True``.
    verbose
        Print where each file was located.
    """
    recipes_path = _find_file(_RECIPES_FILE)
    interactions_path = _find_file(_INTERACTIONS_FILE)

    if recipes_path is None or interactions_path is None:
        if verbose:
            print("[data] local files not found; falling back to Kaggle API...")
        _download_from_kaggle(_KAGGLE_SLUG, Path("data"))
        recipes_path = _find_file(_RECIPES_FILE)
        interactions_path = _find_file(_INTERACTIONS_FILE)

    if recipes_path is None or interactions_path is None:
        raise FileNotFoundError(
            "Could not locate RAW_recipes.csv / RAW_interactions.csv "
            "even after attempting Kaggle download."
        )

    if verbose:
        print(f"[data] recipes      -> {recipes_path}")
        print(f"[data] interactions -> {interactions_path}")

    recipes = pd.read_csv(recipes_path)
    interactions = pd.read_csv(interactions_path)

    if parse_lists:
        for col in ("ingredients", "tags", "nutrition", "steps"):
            if col in recipes.columns:
                recipes[col] = recipes[col].apply(literal_eval)

        # Nutrition arrives as a 7-element list; unpack into named columns.
        if "nutrition" in recipes.columns and len(recipes) > 0:
            nutrition_cols = [
                "calories", "total_fat_pdv", "sugar_pdv", "sodium_pdv",
                "protein_pdv", "saturated_fat_pdv", "carbs_pdv",
            ]
            nutrition_df = pd.DataFrame(
                recipes["nutrition"].tolist(),
                columns=nutrition_cols,
                index=recipes.index,
            )
            recipes = pd.concat([recipes, nutrition_df], axis=1)

    if verbose:
        print(f"[data] recipes shape:      {recipes.shape}")
        print(f"[data] interactions shape: {interactions.shape}")

    return recipes, interactions
