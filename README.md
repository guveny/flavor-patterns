# Discovering Flavor Patterns: Mining the Hidden Structure of Recipes

> *"What makes Italian food Italian? Can an algorithm taste the difference between Mexican and Indian cooking, just from the ingredient list?"*

## Overview

This project treats **recipes as market baskets** and **ingredients as items**, applying classical data-mining techniques to 228K+ recipes from Food.com. The central insight: the same frameworks used to understand shopping carts can reveal the hidden structure of global cooking, from ubiquitous staples, to flavor communities, to cuisine-specific "fingerprints."

We built a three-stage pipeline that chains together frequent itemset mining, graph-based community detection, and supervised classification, with each stage feeding into and cross-validating the next.

---

## Start here: [`main_notebook.ipynb`](main_notebook.ipynb)

The main notebook is the curated story of the project end-to-end. It walks through the motivation, the three research questions, the executed results, and the honest limitations, all in a coherent narrative. Open this one first.

## Project Video

**Watch the 2-minute pitch:** *[https://www.youtube.com/watch?v=HmNV6Mm0xjY]*

A short walkthrough of the motivation, pipeline, and big takeaways.

---

## Research Questions

The project is structured around three tightly-connected research questions that form a pipeline:

1. **RQ1 (Association Rules).** What ingredient association rules emerge under varying support thresholds, and do high-lift rules reveal meaningful culinary pairings?
2. **RQ2 (Unsupervised Cuisine Recovery).** Can community detection on the ingredient co-occurrence graph recover cuisine-aligned flavor clusters *without using cuisine labels*?
3. **RQ3 (Supervised Cuisine Classification).** Can a gradient-boosted tree classifier predict a recipe's cuisine from its ingredient list, and which ingredients are most discriminative?

Each question builds on the last: RQ1 discovers co-occurring pairs, RQ2 finds the community structure those pairs produce, RQ3 tests whether that structure has predictive power.

---

## Data

- **Dataset:** [Food.com Recipes and User Interactions](https://www.kaggle.com/datasets/shuyangli94/food-com-recipes-and-user-interactions) (Kaggle)
- **License:** CC0 (public domain)
- **Size:** 231,637 recipes (~228,602 after cleaning), 1,132,367 user interactions, ~8,000 unique ingredients
- **Files used:** `RAW_recipes.csv`, `RAW_interactions.csv`

### Getting the data

The raw CSVs are ~600 MB combined, which is too large to commit to Git. The [`data/`](data/) folder contains instructions for downloading them via the Kaggle API. In short:

```bash
# One-time Kaggle setup
pip install kaggle
# Place kaggle.json in ~/.kaggle/ (see data/README.md for details)

# Download the dataset
kaggle datasets download -d shuyangli94/food-com-recipes-and-user-interactions
unzip food-com-recipes-and-user-interactions.zip -d data/
```

The notebooks will also auto-detect the CSVs if placed in `data/` and fall back to the Kaggle API when run in Colab.

### Preprocessing (applied in all notebooks)

- Parse string-encoded list columns (`ingredients`, `tags`, `nutrition`, `steps`) via `ast.literal_eval`.
- Drop recipes with prep time > 24 h (data-entry errors) and calorie count > 5,000.
- Drop recipes with fewer than 2 ingredients (Apriori requires baskets of at least 2 items).
- Filter interactions to retained recipes only.
- For cuisine analysis, subset to 11 cuisines with at least 500 recipes each.

The cleaning logic lives in [`src/preprocessing.py`](src/preprocessing.py) and is shared across all three notebooks.

---

## How to Reproduce

This project was developed entirely in **Google Colab**. You can reproduce it either way:

### Option A: Run in Colab (recommended)

1. Open [`main_notebook.ipynb`](main_notebook.ipynb) in Colab.
2. The first cell installs `mlxtend`, `xgboost`, `python-louvain`, and pins versions via `requirements.txt`.
3. Configure Kaggle credentials when prompted (see `data/README.md`).
4. Run all cells top-to-bottom.

### Option B: Local Jupyter

```bash
git clone https://github.com/<your-username>/FlavorPatterns.git
cd FlavorPatterns
pip install -r requirements.txt
jupyter notebook main_notebook.ipynb
```

### Run order (if running everything)

1. `checkpoints/checkpoint_1.ipynb` (Phase 1: dataset selection and EDA)
2. `checkpoints/checkpoint_2.ipynb` (Phase 2: full pipeline execution, RQ1 to RQ3)
3. `main_notebook.ipynb` (the curated narrative end-to-end, the grading notebook)

---

## Key Dependencies

Developed on **Python 3.11** (Colab default). Main packages:

| Package | Version | Used for |
|---|---|---|
| `pandas` | 2.2.0 | data loading and wrangling |
| `numpy` | 1.26.4 | numerical operations |
| `matplotlib` | 3.8.0 | plotting |
| `seaborn` | 0.13.2 | statistical plots |
| `mlxtend` | 0.23.1 | Apriori and association rules (RQ1) |
| `networkx` | 3.2.1 | ingredient co-occurrence graph (RQ2) |
| `python-louvain` | 0.16 | Louvain community detection (RQ2) |
| `scikit-learn` | 1.4.1 | decision tree, random forest, F1 (RQ3) |
| `xgboost` | 2.0.3 | gradient-boosted trees (RQ3) |
| `tqdm` | 4.66.2 | progress bars |

The complete environment (every package and exact version from the Colab session) is in [`requirements.txt`](requirements.txt).

---

## Repo Structure

```
FlavorPatterns/
├── README.md                        # you are here
├── main_notebook.ipynb              # THE MAIN DELIVERABLE (start here)
├── requirements.txt                 # exported from Colab
├── .gitignore
├── checkpoints/
│   ├── checkpoint_1.ipynb           # Phase 1: dataset selection and EDA
│   └── checkpoint_2.ipynb           # Phase 2: RQ1, RQ2, RQ3 execution
├── src/
│   ├── __init__.py
│   ├── data_loading.py              # Kaggle-aware auto-download and parsing
│   ├── preprocessing.py             # cleaning rules shared across notebooks
│   ├── apriori_analysis.py          # RQ1 helpers
│   ├── graph_analysis.py            # RQ2 helpers (graph build, PageRank, Louvain)
│   └── classification.py            # RQ3 helpers (DT, RF, XGBoost)
├── assets/                          # figures exported from notebooks
└── data/
    └── README.md                    # how to obtain the raw CSVs
```

---

## Results Summary

The three-stage pipeline produced one coherent finding: **the ingredient space is organized more by culinary role (savory, sweet/baking, Asian-aromatic) than by cuisine geography.** Three independent methods converged on this:

- **RQ1 (Apriori).** At 3% support, mining returned **121 frequent itemsets** and **116 rules** with lift at least 1.5. The top rule by lift was **baking powder to baking soda (lift 5.47)**. The top-lift list was dominated by baking staples rather than cuisine pairs, a direct consequence of the power-law ingredient distribution observed in Phase 1.
- **RQ2 (Graph + Louvain).** On a 200-node ingredient co-occurrence graph (density 0.52, 10,428 edges), Louvain found **3 communities (modularity = 0.2152)**: a large *savory-Mediterranean* cluster (124 ingredients), a *baking-staple* cluster that cuts across cuisines (62 ingredients), and a small *Asian-aromatic* cluster (14 ingredients). Modularity below 0.3 is below the conventional threshold; we report this honestly rather than tune for it.
- **RQ3 (Classification).** On 11 cuisines (44,650 labeled recipes, 80/20 split), **XGBoost reached macro-F1 = 0.41** vs. 0.26 for Random Forest and 0.20 for a single Decision Tree, a **2x gain** on the same splits. Per-cuisine F1 ranged from 0.70 (Asian, Mexican) to 0.09 (Caribbean); performance correlated strongly with sample size.

**The pipeline ties together:** RQ2's baking community is exactly the group that dominates RQ1's top-lift rules and caps RQ3's per-class F1 on cuisines that rely on those staples. One finding, three independent methods, one coherent story.

See [`main_notebook.ipynb`](main_notebook.ipynb) for the full analysis, figures, and discussion.

---

*Course project for CSCE 676 (Data Mining and Analysis), Texas A&M University*
