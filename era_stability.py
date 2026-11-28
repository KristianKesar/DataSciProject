# Kristian Kesar, C00296348
# Does a model trained on the 2000s go stale as the game changes?
#
#   Static models:  trained ONCE on 2000-01 to 2009-10, then tested on every later season.
#   Rolling model:  retrained before each season on the 5 seasons just before it.
#
# If the static models' accuracy drifts down while the rolling model holds up,
# the changing shot mix (see the EDA) is making old models out of date.
# Run as a script, or cell by cell in VS Code ("# %%").

# %% Setup
import sqlite3

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DATABASE = "nba.db"
RANDOM_STATE = 42
STATIC_TRAIN_END = 2009      # static models train on 2000 .. 2009
ROLLING_WINDOW = 5           # rolling model trains on the 5 previous seasons
TRAIN_SAMPLE = 300_000       # sample size for each random forest fit

FEATURES = ["distance_ft", "is_three", "shot_x", "shot_y", "quarter",
            "seconds_left", "score_margin", "dist_from_centre", "shot_angle"]
TARGET = "made"

# %% Load data and add the location features
conn = sqlite3.connect(DATABASE)
shots = pd.read_sql(
    "SELECT season_start, distance_ft, is_three, shot_x, shot_y, quarter, seconds_left, "
    "score_margin, made FROM shots_clean", conn)
conn.close()
shots["dist_from_centre"] = (shots["shot_x"] - 25).abs()
shots["shot_angle"] = np.degrees(np.arctan2(shots["dist_from_centre"],
                                            (shots["shot_y"] - 5).clip(lower=0.1)))
print(f"Loaded {len(shots):,} shots")


def sample(df):
    return df.sample(min(TRAIN_SAMPLE, len(df)), random_state=RANDOM_STATE)


def forest():
    return RandomForestClassifier(n_estimators=100, max_depth=12, min_samples_leaf=50,
                                  n_jobs=-1, random_state=RANDOM_STATE)


# %% Train the static models once, on the 2000s
early = shots[shots["season_start"] <= STATIC_TRAIN_END]
static_lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
static_lr.fit(early[FEATURES], early[TARGET])
early_sample = sample(early)
static_rf = forest().fit(early_sample[FEATURES], early_sample[TARGET])
print(f"Static models trained on {len(early):,} shots from 2000-{STATIC_TRAIN_END}")

# %% Test every later season: static models vs a rolling model retrained each season
results = []
for season in sorted(shots["season_start"].unique()):
    if season <= STATIC_TRAIN_END:
        continue
    test = shots[shots["season_start"] == season]
    window = shots[(shots["season_start"] >= season - ROLLING_WINDOW) & (shots["season_start"] < season)]
    window_sample = sample(window)
    rolling_rf = forest().fit(window_sample[FEATURES], window_sample[TARGET])

    row = {"season": f"{season}-{str(season + 1)[2:]}",
           "shots": len(test),
           "three_share": test["is_three"].mean(),
           "baseline_acc": max(test[TARGET].mean(), 1 - test[TARGET].mean())}
    for name, model in [("static_lr", static_lr), ("static_rf", static_rf), ("rolling_rf", rolling_rf)]:
        prob = model.predict_proba(test[FEATURES])[:, 1]
        row[f"{name}_auc"] = roc_auc_score(test[TARGET], prob)
        row[f"{name}_acc"] = accuracy_score(test[TARGET], prob >= 0.5)
    results.append(row)
    print(f"  {row['season']}: static RF AUC {row['static_rf_auc']:.3f}, "
          f"rolling RF AUC {row['rolling_rf_auc']:.3f}")

results = pd.DataFrame(results).set_index("season")
results.round(4).to_csv("era_stability.csv")
print("\nResults by test season:")
print(results.round(3).to_string())

gap = (results["rolling_rf_auc"] - results["static_rf_auc"])
print(f"\nRolling minus static RF AUC: first test season {gap.iloc[0]:+.3f}, "
      f"last test season {gap.iloc[-1]:+.3f}")

# %% Chart: AUC and accuracy by season, with the three-point share for context
fig, axes = plt.subplots(3, 1, figsize=(10, 10), sharex=True,
                         gridspec_kw={"height_ratios": [3, 3, 1.6]})
x = results.index
styles = [("static_lr", "Static logistic regression (trained 2000s)", "#6c757d", "--"),
          ("static_rf", "Static random forest (trained 2000s)", "#c9082a", "-"),
          ("rolling_rf", f"Rolling random forest (previous {ROLLING_WINDOW} seasons)", "#17408b", "-")]
for key, label, colour, line in styles:
    axes[0].plot(x, results[f"{key}_auc"], line, color=colour, linewidth=2, marker="o", markersize=4, label=label)
    axes[1].plot(x, results[f"{key}_acc"] * 100, line, color=colour, linewidth=2, marker="o", markersize=4)
axes[1].plot(x, results["baseline_acc"] * 100, ":", color="black", linewidth=1.5, label="Baseline (always predict miss)")
axes[2].bar(x, results["three_share"] * 100, color="#f2a900")

axes[0].set_ylabel("ROC AUC")
axes[0].set_title("Do models trained on the 2000s go stale?")
axes[0].legend(fontsize=8)
axes[1].set_ylabel("Accuracy %")
axes[1].legend(fontsize=8)
axes[2].set_ylabel("3PT share %")
axes[2].tick_params(axis="x", rotation=60)
for ax in axes:
    ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("era_stability.png", dpi=150)
plt.show()
