# Kristian Kesar, C00296348
# Second model (unsupervised): k-means clustering of players into shooter types,
# based on WHERE they shoot from.
#
# Each player (with enough shots in the chosen seasons) is described by the share
# of their shots from five court zones, plus their three-point share and make %.
# K-means groups players with similar shot profiles. The number of clusters is
# chosen with the elbow method and silhouette scores.
#
# Run as a script, or cell by cell in VS Code ("# %%").

# %% Setup
import sqlite3

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

DATABASE = "nba.db"
RANDOM_STATE = 42
FIRST_SEASON, LAST_SEASON = 2015, 2021   # the modern era; change to compare eras
MIN_SHOTS = 500                          # players need enough shots for a stable profile
K_RANGE = range(2, 9)
CHOSEN_K = None                          # None = pick the best silhouette score; or set e.g. 5

ZONES = ["rim", "short_mid", "long_mid", "corner_three", "above_break_three"]

# %% Load shots and label each one with a court zone (feet, basket at about (25, 5))
conn = sqlite3.connect(DATABASE)
shots = pd.read_sql("""
    SELECT player, shot_x, shot_y, distance_ft, is_three, made
    FROM shots_clean
    WHERE season_start BETWEEN ? AND ?
""", conn, params=(FIRST_SEASON, LAST_SEASON))
conn.close()
print(f"Loaded {len(shots):,} shots from {FIRST_SEASON}-{LAST_SEASON}")

shots["zone"] = np.select(
    [
        (shots["is_three"] == 0) & (shots["distance_ft"] < 4),
        (shots["is_three"] == 0) & (shots["distance_ft"] < 14),
        (shots["is_three"] == 0),
        (shots["is_three"] == 1) & (shots["shot_y"] <= 14),
    ],
    ["rim", "short_mid", "long_mid", "corner_three"],
    default="above_break_three",
)

# %% One row per player: share of shots from each zone, plus three-point share and make %
zone_share = pd.crosstab(shots["player"], shots["zone"], normalize="index").reindex(columns=ZONES, fill_value=0)
totals = shots.groupby("player").agg(shots=("made", "size"), make_pct=("made", "mean"),
                                     three_share=("is_three", "mean"))
players = zone_share.join(totals)
players = players[players["shots"] >= MIN_SHOTS]
print(f"{len(players):,} players with at least {MIN_SHOTS} shots")

FEATURES = ZONES + ["three_share", "make_pct"]
X = StandardScaler().fit_transform(players[FEATURES])

# %% Choose k: elbow (inertia) and silhouette score
inertias, silhouettes = [], []
for k in K_RANGE:
    km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(X)
    inertias.append(km.inertia_)
    silhouettes.append(silhouette_score(X, km.labels_))
    print(f"  k={k}: inertia {km.inertia_:,.0f}, silhouette {silhouettes[-1]:.3f}")

k = CHOSEN_K or list(K_RANGE)[int(np.argmax(silhouettes))]
print(f"Using k = {k}")

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].plot(list(K_RANGE), inertias, marker="o", color="#17408b")
axes[0].set_title("Elbow method")
axes[0].set_xlabel("Number of clusters (k)")
axes[0].set_ylabel("Inertia")
axes[1].plot(list(K_RANGE), silhouettes, marker="o", color="#17408b")
axes[1].axvline(k, color="#c9082a", linestyle="--", linewidth=1)
axes[1].set_title("Silhouette score (higher = better separated)")
axes[1].set_xlabel("Number of clusters (k)")
for ax in axes:
    ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("cluster_choose_k.png", dpi=150)
plt.show()

# %% Fit the final model and describe each cluster
kmeans = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(X)
players["cluster"] = kmeans.labels_

profile = players.groupby("cluster")[FEATURES].mean()
profile["players"] = players.groupby("cluster").size()


def name_cluster(row):
    """Give each cluster a readable name from its dominant shooting zone."""
    if row["rim"] >= 0.45:
        return "Rim attackers / bigs"
    if row["three_share"] >= 0.55:
        return "Three-point specialists"
    if row["long_mid"] + row["short_mid"] >= 0.45:
        return "Mid-range shooters"
    if row["corner_three"] >= 0.12:
        return "Corner-three wings"
    return "Balanced scorers"


profile["name"] = profile.apply(name_cluster, axis=1)
# Make names unique if two clusters land on the same label
profile["name"] = profile["name"] + profile.groupby("name").cumcount().map(lambda n: "" if n == 0 else f" ({n + 1})")
players["cluster_name"] = players["cluster"].map(profile["name"])

print("\nCluster profiles (share of shots by zone):")
print((profile[FEATURES] * 100).round(1).assign(players=profile["players"], name=profile["name"]).to_string())
profile.to_csv("cluster_profiles.csv")
players.to_csv("player_clusters.csv")

# Example players: the highest-volume shooters in each cluster
print("\nExample players (most shots) in each cluster:")
for cluster, group in players.groupby("cluster"):
    names = ", ".join(group.sort_values("shots", ascending=False).index[:6])
    print(f"  {profile.loc[cluster, 'name']}: {names}")

# %% Chart: average zone profile of each cluster
colours = ["#17408b", "#c9082a", "#f2a900", "#2a9d8f", "#6c757d"]
(profile.set_index("name")[ZONES] * 100).plot.barh(stacked=True, color=colours, figsize=(10, 0.6 * k + 2))
plt.xlabel("% of shots")
plt.title("Shot profile of each shooter type")
plt.legend(title="Zone", bbox_to_anchor=(1.01, 1), loc="upper left")
plt.tight_layout()
plt.savefig("cluster_profiles.png", dpi=150)
plt.show()

# %% Chart: players in 2D (PCA) coloured by cluster
pca = PCA(n_components=2, random_state=RANDOM_STATE)
coords = pca.fit_transform(X)
plt.figure(figsize=(8, 6))
for i, (cluster, name) in enumerate(profile["name"].items()):
    mask = players["cluster"].to_numpy() == cluster
    plt.scatter(coords[mask, 0], coords[mask, 1], s=14, alpha=0.7,
                color=plt.cm.tab10(i), label=f"{name} ({mask.sum()})")
plt.xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.0%} of variance)")
plt.ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.0%} of variance)")
plt.title("Players by shot profile (PCA), coloured by cluster")
plt.legend(fontsize=8)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("cluster_pca.png", dpi=150)
plt.show()

# %% Chart: shot chart for each cluster (sample of its players' shots)
shots["cluster_name"] = shots["player"].map(players["cluster_name"])
clustered = shots.dropna(subset=["cluster_name"])
names = list(profile["name"])
cols = min(3, len(names))
rows = int(np.ceil(len(names) / cols))
fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4.6 * rows), squeeze=False)
for ax, name in zip(axes.flat, names):
    sample = clustered[clustered["cluster_name"] == name]
    sample = sample.sample(min(6000, len(sample)), random_state=RANDOM_STATE)
    ax.scatter(sample["shot_x"], sample["shot_y"], s=1.5, alpha=0.25, color="#17408b")
    ax.set_title(name, fontsize=10)
    ax.set_xlim(-2, 52)
    ax.set_ylim(-2, 35)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
for ax in list(axes.flat)[len(names):]:
    ax.axis("off")
fig.suptitle("Where each shooter type shoots from", fontsize=13)
plt.tight_layout()
plt.savefig("cluster_shot_charts.png", dpi=150)
plt.show()
