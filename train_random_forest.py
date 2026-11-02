# Kristian Kesar, C00296348
# Shot-make prediction: random forest, compared against logistic regression.
#
# Run as a normal script (python train_random_forest.py), or in VS Code click
# "Run Cell" above each "# %%" line to run it step by step like a notebook.

# %% Setup
import sqlite3
import time

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DATABASE = "nba.db"
FEATURES = ["distance_ft", "is_three", "shot_x", "shot_y",
            "quarter", "seconds_left", "score_margin"]
TARGET = "made"
LAST_TRAIN_SEASON = 2017     # same split as train_logreg.py
TRAIN_SAMPLE = 500_000       # random forests are slow on millions of rows
RANDOM_STATE = 42            # makes results repeatable

# %% Load data and split by season (same as the logistic regression)
conn = sqlite3.connect(DATABASE)
columns = ", ".join(["season_start"] + FEATURES + [TARGET])
shots = pd.read_sql(f"SELECT {columns} FROM shots_clean", conn)
conn.close()

train = shots[shots["season_start"] <= LAST_TRAIN_SEASON]
test = shots[shots["season_start"] > LAST_TRAIN_SEASON]

# Train on a random sample of the training seasons to keep training time
# reasonable. Testing still uses EVERY shot from the test seasons.
if len(train) > TRAIN_SAMPLE:
    train = train.sample(TRAIN_SAMPLE, random_state=RANDOM_STATE)

X_train, y_train = train[FEATURES], train[TARGET]
X_test, y_test = test[FEATURES], test[TARGET]
print(f"Training on {len(train):,} shots, testing on {len(test):,} shots")

baseline_accuracy = max(y_test.mean(), 1 - y_test.mean())
print(f"Baseline accuracy (always predict miss): {baseline_accuracy:.1%}")

# %% Train the random forest
# max_depth and min_samples_leaf stop the trees memorising the training
# data (overfitting). n_jobs=-1 uses all CPU cores.
forest = RandomForestClassifier(
    n_estimators=100,
    max_depth=12,
    min_samples_leaf=50,
    n_jobs=-1,
    random_state=RANDOM_STATE,
)
start = time.time()
forest.fit(X_train, y_train)
print(f"Random forest trained in {time.time() - start:.0f}s")

# %% Train the logistic regression on the SAME sample for a fair comparison
logreg = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
logreg.fit(X_train, y_train)

# %% Compare both models on the test seasons
results = []
for name, model in [("Logistic regression", logreg), ("Random forest", forest)]:
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]
    results.append({
        "model": name,
        "accuracy": accuracy_score(y_test, predictions),
        "vs_baseline": accuracy_score(y_test, predictions) - baseline_accuracy,
        "roc_auc": roc_auc_score(y_test, probabilities),
    })

comparison = pd.DataFrame(results).set_index("model")
print(comparison.round(3))
comparison.to_csv("model_comparison.csv")

# Also check training accuracy: a big gap between train and test = overfitting
train_accuracy = accuracy_score(y_train, forest.predict(X_train))
test_accuracy = comparison.loc["Random forest", "accuracy"]
print(f"\nRandom forest train accuracy: {train_accuracy:.1%}, test accuracy: {test_accuracy:.1%}")

# %% Confusion matrix for the random forest
ConfusionMatrixDisplay.from_predictions(
    y_test, forest.predict(X_test), display_labels=["Missed", "Made"],
    values_format=",", cmap="Blues")
plt.title("Random forest - test seasons")
plt.tight_layout()
plt.savefig("confusion_matrix_forest.png", dpi=150)
plt.show()

# %% Feature importance - which features does the forest rely on most?
importance = pd.Series(forest.feature_importances_, index=FEATURES).sort_values()
print(importance.round(3))

importance.plot.barh(color="#17408b")
plt.xlabel("Importance")
plt.title("Random forest feature importance")
plt.tight_layout()
plt.savefig("feature_importance_forest.png", dpi=150)
plt.show()
