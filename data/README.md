# Data

The raw Food.com CSVs are too large to commit to Git (combined ~600 MB uncompressed). This folder is where the loading utilities expect them to live. Nothing is checked in here beyond this README.

## What you need

Two files from the [Food.com Recipes and User Interactions](https://www.kaggle.com/datasets/shuyangli94/food-com-recipes-and-user-interactions) dataset on Kaggle:

- `RAW_recipes.csv` (231,637 recipes with ingredient lists, tags, nutrition, steps)
- `RAW_interactions.csv` (1,132,367 user ratings and reviews)

License: **CC0** (public domain).

## Option A: Manual download

1. Go to the [dataset page](https://www.kaggle.com/datasets/shuyangli94/food-com-recipes-and-user-interactions) and click "Download."
2. Unzip the archive.
3. Drop `RAW_recipes.csv` and `RAW_interactions.csv` directly into this `data/` folder.

That's it. `src.data_loading.load_food_com()` will pick them up automatically.

## Option B: Kaggle API (works in Colab)

1. Create a Kaggle account and go to *Account, Create New API Token*. This downloads `kaggle.json`.
2. Put it at `~/.kaggle/kaggle.json` (Unix/Mac) or `%USERPROFILE%\\.kaggle\\kaggle.json` (Windows). Make sure the file is chmod 600. The Kaggle CLI will refuse to read it otherwise.
3. Install the CLI: `pip install kaggle`.
4. From the repo root, run:
```bash
kaggle datasets download -d shuyangli94/food-com-recipes-and-user-interactions -p data --unzip
```

For Colab, the notebooks handle this automatically and prompt you for credentials on first run.

## File layout after download

```
data/
├── README.md # this file
├── RAW_recipes.csv
└── RAW_interactions.csv
```

The loader also tolerates the files being one level deeper (e.g. `data/food-com-recipes-and-user-interactions/RAW_recipes.csv`), which is how the Kaggle CLI sometimes unpacks the archive.
