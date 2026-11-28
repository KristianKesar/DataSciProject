# NBA Shot Prediction and Shooter Types

**Kristian Kesar, C00296348** · SETU Data Science 1 portfolio

Can we predict whether an NBA shot goes in from where and when it was taken, and can players be grouped into shooter types by where they shoot? This project uses every NBA shot from 2000-01 to 2021-22 (about 4.6 million shots).

## Data

[NBA Shots Dataset (2000 - Present)](https://www.kaggle.com/datasets/techbaron13/nba-shots-dataset-2001-present) by techbaron13 on Kaggle: one CSV per season, one row per shot.

The data is too large to include here. To reproduce the project, download the CSVs from Kaggle into a `data/` folder next to these scripts.

## Setup

```
pip install -r requirements.txt
```

## Running it

Run everything in order with one command (charts are saved as `.png` files, and each script's output goes to `logs/`):

```
python run_all.py --from-csv     # first time: builds nba.db from the CSVs
python run_all.py                # after that: reuses nba.db
```

Close `eda.ipynb` first, or SQLite may report that the database is locked.

## Files

| Step | File | What it does |
| --- | --- | --- |
| 1 | `analyse_csvs.py` | Profiles each season CSV: rows, columns, types, missing values, duplicates |
| 1 | `find_joins.py` | Checks how the CSVs relate; showed they are one table split by season |
| 2 | `build_tables.py` | Loads all seasons into one SQLite database, `nba.db`, one season at a time |
| 2 | `check_values.py` | Lists the distinct values of each text column before cleaning |
| 3 | `check_data_issues.py` | Diagnoses score leakage and clock-format problems in the raw data |
| 3 | `clean_data.py` | Builds the model-ready `shots_clean` table, with all data fixes |
| 4 | `eda.ipynb` | Exploratory data analysis with charts and written observations |
| 5 | `train_logreg.py`, `train_random_forest.py` | Draft-stage models (kept for comparison) |
| 5 | `train_improved.py` | Final models: new features, train/validation/test split, tuning, permutation importance, ROC and calibration |
| 6 | `cluster_players.py` | Second model: k-means clustering of players into shooter types |
| 7 | `era_comparison.py` | 2000s vs modern-era shot selection and efficiency |
| 7 | `hot_zones.py` | Heat maps on a drawn court: league make % and star players vs the league |
| 7 | `era_stability.py` | Trains on the 2000s and tests every later season, against a model retrained each season |
| - | `run_all.py` | Runs steps 2-7 in order and logs the output |

## Data issues found and fixed

- **Season split:** the source files split seasons on 1 August, so the 2020 "bubble" games (the end of 2019-20) were filed under 2020-21. They are reassigned in `clean_data.py`.
- **Score margin:** the `status` column holds no numbers, so the margin is computed from the running `score` column instead.
- **Target leakage:** the score is recorded after each shot, so a made shot's own points are removed to get the margin before the shot.
- **Partial season:** 2021-22 ends on 21 March 2022.

## Outputs

Charts (`.png`) and result tables (`.csv`) are written to the project folder. The full write-up is in the portfolio document.
