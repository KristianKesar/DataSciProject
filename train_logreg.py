# Kristian Kesar, C00296348
# Shot-make prediction: train/test split by season + logistic regression.
#
# Run as a normal script (python train_logreg.py), or in VS Code click
# "Run Cell" above each "# %%" line to run it step by step like a notebook.

# %% Setup
import sqlite3

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DATABASE = "nba.db"
FEATURES = ["distance_ft", "is_three", "shot_x", "shot_y",
            "quarter", "seconds_left", "score_margin"]
TARGET = "made"
LAST_TRAIN_SEASON = 2017   # train on 2000-01 .. 2017-18, test on 2018-19 onwards

# %% Load only the columns the model needs (keeps memory use down)
conn = sqlite3.connect(DATABASE)
columns = ", ".join(["season_start"] + FEATURES + [TARGET])
shots = pd.read_sql(f"SELECT {columns} FROM shots_clean", conn)
conn.close()
print(f"Loaded {len(shots):,} shots")

# %% Train/test split by season
# Splitting by time (not randomly) tests whether the model can predict
# FUTURE seasons from past ones, which is the realistic use case.
train = shots[shots["season_start"] <= LAST_TRAIN_SEASON]
test = shots[shots["season_start"] > LAST_TRAIN_SEASON]

X_train, y_train = train[FEATURES], train[TARGET]
X_test, y_test = test[FEATURES], test[TARGET]

print(f"Train: {len(train):,} shots ({train['season_start'].min()}-{LAST_TRAIN_SEASON})")
print(f"Test:  {len(test):,} shots ({LAST_TRAIN_SEASON + 1}-{test['season_start'].max()})")
print(f"Make rate - train: {y_train.mean():.1%}, test: {y_test.mean():.1%}")

# %% Baseline: always predict the most common outcome (a miss)
baseline_accuracy = max(y_test.mean(), 1 - y_test.mean())
print(f"Baseline accuracy (always predict miss): {baseline_accuracy:.1%}")

# %% Train the logistic regression
# Features are on very different scales (feet vs seconds vs points),
# so standardise them first. The pipeline makes sure the scaler is
# fitted on the training data only.
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
model.fit(X_train, y_train)

# %% Evaluate on the test seasons
predictions = model.predict(X_test)
probabilities = model.predict_proba(X_test)[:, 1]

accuracy = accuracy_score(y_test, predictions)
auc = roc_auc_score(y_test, probabilities)

print(f"Model accuracy: {accuracy:.1%}  (baseline {baseline_accuracy:.1%}, "
      f"improvement {accuracy - baseline_accuracy:+.1%})")
print(f"ROC AUC: {auc:.3f}  (0.5 = guessing, 1.0 = perfect)")
print()
print(classification_report(y_test, predictions, target_names=["Missed", "Made"]))

# %% Confusion matrix
ConfusionMatrixDisplay.from_predictions(
    y_test, predictions, display_labels=["Missed", "Made"],
    values_format=",", cmap="Blues")
plt.title("Logistic regression - test seasons")
plt.tight_layout()
plt.savefig("confusion_matrix_logreg.png", dpi=150)
plt.show()

# %% Which features matter? (coefficients on the standardised scale)
# Positive = makes a shot MORE likely, negative = LESS likely.
# Because features are standardised, bigger size = stronger effect.
coefficients = pd.Series(model[-1].coef_[0], index=FEATURES).sort_values()
print(coefficients.round(3))

coefficients.plot.barh(color=["#c9082a" if c < 0 else "#17408b" for c in coefficients])
plt.axvline(0, color="black", linewidth=0.8)
plt.xlabel("Coefficient (standardised)")
plt.title("Logistic regression feature effects")
plt.tight_layout()
plt.savefig("coefficients_logreg.png", dpi=150)
plt.show()
