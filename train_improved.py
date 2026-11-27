# Kristian Kesar, C00296348
# Improved shot-make models for the final portfolio:
#   1. New features
#        - dist_from_centre: |shot_x - 25|, so a linear model can use left/right location
#        - shot_angle: angle from the basket (0 = straight on, 90 = baseline/corner)
#        - player_prior_pct / player_prior_shots: the shooter's make % in EARLIER
#          seasons only (no leakage), shrunk towards the league average
#   2. Validation split for tuning: train 2000-2014, validate 2015-2017, test 2018+
#      (the test seasons are never used to choose anything)
#   3. Random forest tuning (small grid) and decision-threshold tuning on validation
#   4. Final comparison on the test seasons + permutation importance
#
# Needs the cleaned table from clean_data.py (with the pre-shot score margin).
# Run as a script, or cell by cell in VS Code ("# %%").

# %% Setup
import sqlite3
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DATABASE = "nba.db"
RANDOM_STATE = 42
TRAIN_END, VALID_END = 2014, 2017      # train <= 2014, validate 2015-2017, test >= 2018
TRAIN_SAMPLE = 500_000                 # random forest training sample
PRIOR_STRENGTH = 200                   # shots of "league average" added to each player's history

BASE_FEATURES = ["distance_ft", "is_three", "shot_x", "shot_y",
                 "quarter", "seconds_left", "score_margin"]
NEW_FEATURES = ["dist_from_centre", "shot_angle", "player_prior_pct", "player_prior_shots"]
ALL_FEATURES = BASE_FEATURES + NEW_FEATURES
TARGET = "made"

# %% Load data
conn = sqlite3.connect(DATABASE)
shots = pd.read_sql(
    f"SELECT season_start, player, {', '.join(BASE_FEATURES)}, {TARGET} FROM shots_clean", conn)
conn.close()
print(f"Loaded {len(shots):,} shots")

# %% Feature 1 + 2: location features (basket at roughly x = 25, y = 5 in feet)
shots["dist_from_centre"] = (shots["shot_x"] - 25).abs()
shots["shot_angle"] = np.degrees(np.arctan2(shots["dist_from_centre"],
                                            (shots["shot_y"] - 5).clip(lower=0.1)))

# %% Feature 3: shooter's make % from PREVIOUS seasons only
# Per player-season totals, then a running total shifted by one season, so a
# season's value only uses seasons that had already finished.
per_season = (shots.groupby(["player", "season_start"])[TARGET]
              .agg(shots="size", makes="sum").reset_index()
              .sort_values(["player", "season_start"]))
per_season["prior_shots"] = per_season.groupby("player")["shots"].cumsum() - per_season["shots"]
per_season["prior_makes"] = per_season.groupby("player")["makes"].cumsum() - per_season["makes"]

# League average from training seasons only, used to shrink small samples
league_avg = shots.loc[shots["season_start"] <= TRAIN_END, TARGET].mean()
per_season["player_prior_pct"] = ((per_season["prior_makes"] + PRIOR_STRENGTH * league_avg)
                                  / (per_season["prior_shots"] + PRIOR_STRENGTH))
per_season["player_prior_shots"] = per_season["prior_shots"]

shots = shots.merge(per_season[["player", "season_start", "player_prior_pct", "player_prior_shots"]],
                    on=["player", "season_start"], how="left")
print(f"League average make % (training seasons): {league_avg:.1%}")

# %% Split: train / validation / test by season
train = shots[shots["season_start"] <= TRAIN_END]
valid = shots[(shots["season_start"] > TRAIN_END) & (shots["season_start"] <= VALID_END)]
test = shots[shots["season_start"] > VALID_END]
train_sample = train.sample(min(TRAIN_SAMPLE, len(train)), random_state=RANDOM_STATE)
print(f"Train {len(train):,} (sample {len(train_sample):,}) | "
      f"validate {len(valid):,} | test {len(test):,}")

baseline = max(test[TARGET].mean(), 1 - test[TARGET].mean())
print(f"Test baseline (always predict the majority): {baseline:.1%}")

# %% Tune the random forest on the validation seasons (ROC AUC)
grid = [(depth, leaf) for depth in (8, 12, 16) for leaf in (20, 50, 200)]
tuning = []
for depth, leaf in grid:
    start = time.time()
    rf = RandomForestClassifier(n_estimators=100, max_depth=depth, min_samples_leaf=leaf,
                                n_jobs=-1, random_state=RANDOM_STATE)
    rf.fit(train_sample[ALL_FEATURES], train_sample[TARGET])
    auc = roc_auc_score(valid[TARGET], rf.predict_proba(valid[ALL_FEATURES])[:, 1])
    tuning.append({"max_depth": depth, "min_samples_leaf": leaf, "valid_auc": auc})
    print(f"  depth={depth:>2}, leaf={leaf:>3}: validation AUC {auc:.4f} ({time.time() - start:.0f}s)")

tuning = pd.DataFrame(tuning).sort_values("valid_auc", ascending=False)
tuning.to_csv("rf_tuning_results.csv", index=False)
best = tuning.iloc[0]
print(f"Best: max_depth={int(best.max_depth)}, min_samples_leaf={int(best.min_samples_leaf)}")

# %% Tune the decision threshold on the validation seasons (maximise accuracy)
best_rf = RandomForestClassifier(n_estimators=100, max_depth=int(best.max_depth),
                                 min_samples_leaf=int(best.min_samples_leaf),
                                 n_jobs=-1, random_state=RANDOM_STATE)
best_rf.fit(train_sample[ALL_FEATURES], train_sample[TARGET])
valid_prob = best_rf.predict_proba(valid[ALL_FEATURES])[:, 1]
thresholds = np.arange(0.30, 0.71, 0.01)
valid_acc = [accuracy_score(valid[TARGET], valid_prob >= t) for t in thresholds]
best_threshold = float(thresholds[int(np.argmax(valid_acc))])
print(f"Best threshold on validation: {best_threshold:.2f} "
      f"(accuracy {max(valid_acc):.1%} vs {accuracy_score(valid[TARGET], valid_prob >= 0.5):.1%} at 0.50)")

# %% Final models: retrain on train + validation, evaluate ONCE on test
final_train = pd.concat([train, valid]).sample(min(TRAIN_SAMPLE, len(train) + len(valid)),
                                               random_state=RANDOM_STATE)

models = {
    "Logistic regression (original features)": (
        make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)), BASE_FEATURES, 0.5),
    "Logistic regression (+ new features)": (
        make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)), ALL_FEATURES, 0.5),
    "Random forest (tuned, + new features)": (
        RandomForestClassifier(n_estimators=100, max_depth=int(best.max_depth),
                               min_samples_leaf=int(best.min_samples_leaf),
                               n_jobs=-1, random_state=RANDOM_STATE), ALL_FEATURES, best_threshold),
}

results = []
for name, (model, features, threshold) in models.items():
    model.fit(final_train[features], final_train[TARGET])
    prob = model.predict_proba(test[features])[:, 1]
    pred = prob >= threshold
    results.append({"model": name, "threshold": threshold,
                    "accuracy": accuracy_score(test[TARGET], pred),
                    "vs_baseline": accuracy_score(test[TARGET], pred) - baseline,
                    "roc_auc": roc_auc_score(test[TARGET], prob)})
    models[name] = (model, features, threshold)

comparison = pd.DataFrame(results).set_index("model")
print("\nTest-season results:")
print(comparison.round(3).to_string())
comparison.to_csv("model_comparison_final.csv")

# %% Confusion matrix for the tuned random forest
rf_model, rf_features, rf_threshold = models["Random forest (tuned, + new features)"]
ConfusionMatrixDisplay.from_predictions(
    test[TARGET], rf_model.predict_proba(test[rf_features])[:, 1] >= rf_threshold,
    display_labels=["Missed", "Made"], values_format=",", cmap="Blues")
plt.title("Tuned random forest - test seasons")
plt.tight_layout()
plt.savefig("confusion_matrix_forest_tuned.png", dpi=150)
plt.show()

# %% Logistic regression coefficients with the new features
lr_model = models["Logistic regression (+ new features)"][0]
coefficients = pd.Series(lr_model[-1].coef_[0], index=ALL_FEATURES).sort_values()
print("\nLogistic regression coefficients (standardised):")
print(coefficients.round(3).to_string())
coefficients.plot.barh(color=["#c9082a" if c < 0 else "#17408b" for c in coefficients])
plt.axvline(0, color="black", linewidth=0.8)
plt.xlabel("Coefficient (standardised)")
plt.title("Logistic regression feature effects (+ new features)")
plt.tight_layout()
plt.savefig("coefficients_logreg_improved.png", dpi=150)
plt.show()

# %% Permutation importance: how much test AUC drops when each feature is shuffled
# More reliable than the forest's built-in importance, which favours features
# with many distinct values such as coordinates.
perm_sample = test.sample(min(100_000, len(test)), random_state=RANDOM_STATE)
perm = permutation_importance(rf_model, perm_sample[rf_features], perm_sample[TARGET],
                              scoring="roc_auc", n_repeats=3, random_state=RANDOM_STATE, n_jobs=-1)
perm_importance = pd.Series(perm.importances_mean, index=rf_features).sort_values()
print("\nPermutation importance (drop in test AUC):")
print(perm_importance.round(4).to_string())
perm_importance.to_csv("permutation_importance.csv")

perm_importance.plot.barh(color="#17408b")
plt.xlabel("Drop in ROC AUC when shuffled")
plt.title("Permutation importance - tuned random forest")
plt.tight_layout()
plt.savefig("permutation_importance.png", dpi=150)
plt.show()

# %% ROC curves: how well each model ranks shots from likely to unlikely
# (the area under each curve is the ROC AUC in the results table)
from sklearn.calibration import calibration_curve
from sklearn.metrics import roc_curve

colours = ["#6c757d", "#c9082a", "#17408b"]
plt.figure(figsize=(6.5, 6))
probabilities = {}
for (name, (model, features, _)), colour in zip(models.items(), colours):
    prob = model.predict_proba(test[features])[:, 1]
    probabilities[name] = prob
    fpr, tpr, _ = roc_curve(test[TARGET], prob)
    plt.plot(fpr, tpr, color=colour, linewidth=2,
             label=f"{name} (AUC {comparison.loc[name, 'roc_auc']:.3f})")
plt.plot([0, 1], [0, 1], color="grey", linestyle="--", linewidth=1, label="Random guessing (AUC 0.5)")
plt.xlabel("False positive rate (misses predicted as makes)")
plt.ylabel("True positive rate (makes caught)")
plt.title("ROC curves - test seasons")
plt.legend(fontsize=8, loc="lower right")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("roc_curves.png", dpi=150)
plt.show()

# %% Calibration: when a model says "60% chance", do 60% of those shots go in?
plt.figure(figsize=(6.5, 6))
for (name, prob), colour in zip(probabilities.items(), colours):
    observed, predicted = calibration_curve(test[TARGET], prob, n_bins=10, strategy="quantile")
    plt.plot(predicted, observed, marker="o", color=colour, linewidth=2, label=name)
plt.plot([0, 1], [0, 1], color="grey", linestyle="--", linewidth=1, label="Perfectly calibrated")
plt.xlabel("Predicted probability of a make")
plt.ylabel("Actual share of shots made")
plt.title("Calibration - test seasons")
plt.legend(fontsize=8)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("calibration.png", dpi=150)
plt.show()
