# Kristian Kesar, C00296348
# How NBA shot selection changed: 2000s vs the modern era.
#
# Compares two eras side by side:
#   1. Shot charts (where shots come from)
#   2. Share of shots by court zone
#   3. Points per shot by zone (shot efficiency), which explains WHY teams changed
#   4. Shot volume by distance, one line per era
#
# Run as a script, or cell by cell in VS Code ("# %%").

# %% Setup
import sqlite3

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DATABASE = "nba.db"
RANDOM_STATE = 42
ERAS = {"2000-01 to 2004-05": (2000, 2004), "2017-18 to 2021-22": (2017, 2021)}
ERA_COLOURS = ["#c9082a", "#17408b"]
ZONES = ["Rim (<4 ft)", "Short mid (4-14 ft)", "Long mid (14 ft-arc)", "Corner three", "Above-break three"]

# %% Load the two eras and label each shot with a court zone (feet, basket at about (25, 5))
conn = sqlite3.connect(DATABASE)
frames = []
for era, (first, last) in ERAS.items():
    df = pd.read_sql(
        "SELECT shot_x, shot_y, distance_ft, is_three, made FROM shots_clean "
        "WHERE season_start BETWEEN ? AND ?", conn, params=(first, last))
    df["era"] = era
    frames.append(df)
conn.close()
shots = pd.concat(frames, ignore_index=True)

shots["zone"] = np.select(
    [
        (shots["is_three"] == 0) & (shots["distance_ft"] < 4),
        (shots["is_three"] == 0) & (shots["distance_ft"] < 14),
        (shots["is_three"] == 0),
        (shots["is_three"] == 1) & (shots["shot_y"] <= 14),
    ],
    ZONES[:4],
    default=ZONES[4],
)
shots["points"] = shots["made"] * np.where(shots["is_three"] == 1, 3, 2)
for era in ERAS:
    print(f"{era}: {(shots['era'] == era).sum():,} shots")

# %% Summary table: share of shots, make % and points per shot by zone and era
summary = (shots.groupby(["era", "zone"])
           .agg(shots=("made", "size"), make_pct=("made", "mean"), points_per_shot=("points", "mean"))
           .reset_index())
summary["share_pct"] = summary["shots"] / summary.groupby("era")["shots"].transform("sum") * 100
summary["make_pct"] *= 100
table = summary.pivot(index="zone", columns="era", values=["share_pct", "make_pct", "points_per_shot"]).reindex(ZONES)
print("\nBy zone and era:")
print(table.round(2).to_string())
table.round(3).to_csv("era_comparison.csv")

overall = shots.groupby("era").agg(make_pct=("made", "mean"), points_per_shot=("points", "mean"),
                                   three_share=("is_three", "mean"))
print("\nOverall:")
print(overall.round(3).to_string())

# %% Chart 1: shot charts side by side
fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))
for ax, era, colour in zip(axes, ERAS, ERA_COLOURS):
    sample = shots[shots["era"] == era].sample(15000, random_state=RANDOM_STATE, replace=False) \
        if (shots["era"] == era).sum() > 15000 else shots[shots["era"] == era]
    ax.scatter(sample["shot_x"], sample["shot_y"], s=1.5, alpha=0.25, color=colour)
    three_share = overall.loc[era, "three_share"]
    ax.set_title(f"{era}\n{three_share:.0%} of shots are threes", fontsize=11)
    ax.set_xlim(-2, 52)
    ax.set_ylim(-2, 35)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
fig.suptitle("Where NBA shots come from: then vs now (15,000-shot samples)", fontsize=13)
plt.tight_layout()
plt.savefig("era_shot_charts.png", dpi=150)
plt.show()

# %% Chart 2: share of shots by zone, and points per shot by zone
share = table["share_pct"]
pps = table["points_per_shot"]
x = np.arange(len(ZONES))
width = 0.38

fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
for i, (era, colour) in enumerate(zip(ERAS, ERA_COLOURS)):
    axes[0].bar(x + (i - 0.5) * width, share[era], width, label=era, color=colour)
    axes[1].bar(x + (i - 0.5) * width, pps[era], width, label=era, color=colour)
axes[0].set_title("Share of shots by zone")
axes[0].set_ylabel("% of shots")
axes[1].set_title("Points per shot by zone")
axes[1].set_ylabel("Points per shot")
for ax in axes:
    ax.set_xticks(x)
    ax.set_xticklabels(ZONES, rotation=20, ha="right")
    ax.grid(axis="y", alpha=0.3)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False)
plt.tight_layout(rect=[0, 0, 1, 0.93])
plt.savefig("era_zones.png", dpi=150)
plt.show()

# %% Chart 3: shot volume by distance, one line per era (share of each era's shots)
fig, ax = plt.subplots(figsize=(10, 4.5))
for era, colour in zip(ERAS, ERA_COLOURS):
    era_shots = shots[(shots["era"] == era) & (shots["distance_ft"] <= 35)]
    dist = era_shots["distance_ft"].round().value_counts(normalize=True).sort_index() * 100
    ax.plot(dist.index, dist.values, color=colour, linewidth=2, label=era)
ax.axvline(23.75, color="grey", linestyle="--", linewidth=1)
ax.text(24.2, ax.get_ylim()[1] * 0.9, "3-point line", color="grey")
ax.set_title("Where shots are taken from, by distance")
ax.set_xlabel("Shot distance (ft)")
ax.set_ylabel("% of the era's shots")
ax.grid(alpha=0.3)
ax.legend()
plt.tight_layout()
plt.savefig("era_distance.png", dpi=150)
plt.show()
