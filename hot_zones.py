# Kristian Kesar, C00296348
# Shooting heat maps on a drawn half court:
#   1. League shot frequency: where shots come from
#   2. League make %: how often shots go in from each spot
#   3. Star players vs the league: each player's make % minus the league's make %
#      from the same spot, so a player is judged against the difficulty of their shots
#
# Coordinates are in feet across the 50 ft court width, basket at about (25, 5.25).
# Run as a script, or cell by cell in VS Code ("# %%").

# %% Setup
import sqlite3

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Arc, Circle, Rectangle

DATABASE = "nba.db"
FIRST_SEASON, LAST_SEASON = 2015, 2021   # which seasons to map
PLAYERS = None          # None = the 6 players with the most shots; or e.g. ["Stephen Curry", "LeBron James"]
N_PLAYERS = 6
GRID = 25               # hexagons across the court; larger = smaller hexagons
BASKET = (25, 5.25)
EXTENT = (0, 50, 0, 35)

# %% Load shots
conn = sqlite3.connect(DATABASE)
shots = pd.read_sql("""
    SELECT player, shot_x, shot_y, made
    FROM shots_clean
    WHERE season_start BETWEEN ? AND ? AND shot_y <= 35
""", conn, params=(FIRST_SEASON, LAST_SEASON))
conn.close()
seasons = f"{FIRST_SEASON}-{str(FIRST_SEASON + 1)[2:]} to {LAST_SEASON}-{str(LAST_SEASON + 1)[2:]}"
print(f"Loaded {len(shots):,} shots from {seasons}")


def draw_court(ax, colour="#444444"):
    """Draw the half-court lines (NBA dimensions in feet)."""
    lw = 1
    ax.add_patch(Circle(BASKET, 0.75, fill=False, color=colour, lw=lw))                  # rim
    ax.plot([22, 28], [4, 4], color=colour, lw=lw)                                      # backboard
    ax.add_patch(Rectangle((17, 0), 16, 19, fill=False, color=colour, lw=lw))           # paint
    ax.add_patch(Arc((25, 19), 12, 12, theta1=0, theta2=180, color=colour, lw=lw))      # free-throw circle
    ax.add_patch(Arc(BASKET, 8, 8, theta1=0, theta2=180, color=colour, lw=lw))          # restricted area
    ax.plot([3, 3], [0, 14], color=colour, lw=lw)                                       # corner three lines
    ax.plot([47, 47], [0, 14], color=colour, lw=lw)
    angle = np.degrees(np.arcsin((14 - BASKET[1]) / 23.75))
    ax.add_patch(Arc(BASKET, 47.5, 47.5, theta1=angle, theta2=180 - angle, color=colour, lw=lw))
    ax.plot([0, 50, 50, 0, 0], [0, 0, 35, 35, 0], color=colour, lw=lw)                  # outline
    ax.set_xlim(0, 50)
    ax.set_ylim(0, 35)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])


# %% Expected make % for every shot: the league's make % from the same small area
# (2 ft x 2 ft squares), so players can be compared fairly
shots["bin_x"] = (shots["shot_x"] // 2).astype(int)
shots["bin_y"] = (shots["shot_y"] // 2).astype(int)
league_bins = shots.groupby(["bin_x", "bin_y"])["made"].agg(league_pct="mean", bin_shots="size")
shots = shots.join(league_bins, on=["bin_x", "bin_y"])
shots["vs_league"] = shots["made"] - shots["league_pct"]

# %% Chart 1 + 2: league shot frequency and league make %
fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
freq = axes[0].hexbin(shots["shot_x"], shots["shot_y"], gridsize=GRID, extent=EXTENT,
                      bins="log", cmap="Blues", mincnt=1)
fig.colorbar(freq, ax=axes[0], shrink=0.8, label="Shots (log scale)")
axes[0].set_title("Where shots come from")
pct = axes[1].hexbin(shots["shot_x"], shots["shot_y"], C=shots["made"] * 100, gridsize=GRID,
                     extent=EXTENT, reduce_C_function=np.mean, mincnt=200, cmap="YlOrRd",
                     vmin=25, vmax=65)
fig.colorbar(pct, ax=axes[1], shrink=0.8, label="Make %")
axes[1].set_title("How often they go in (areas with 200+ shots)")
for ax in axes:
    draw_court(ax)
fig.suptitle(f"League shooting, {seasons}", fontsize=13)
plt.tight_layout()
plt.savefig("hot_zones_league.png", dpi=150)
plt.show()

# %% Chart 3: star players vs the league
players = PLAYERS or list(shots["player"].value_counts().index[:N_PLAYERS])
summary = (shots[shots["player"].isin(players)]
           .groupby("player")
           .agg(shots=("made", "size"), make_pct=("made", "mean"), expected_pct=("league_pct", "mean"))
           .reindex(players))
summary["vs_league_pts"] = (summary["make_pct"] - summary["expected_pct"]) * 100
print("\nPlayers vs the league (make % above what the league makes from the same spots):")
print(summary.assign(make_pct=summary["make_pct"] * 100, expected_pct=summary["expected_pct"] * 100)
      .round(1).to_string())
summary.round(4).to_csv("hot_zones_players.csv")

cols = 3
rows = int(np.ceil(len(players) / cols))
fig, axes = plt.subplots(rows, cols, figsize=(5.2 * cols, 4.4 * rows), squeeze=False)
for ax, player in zip(axes.flat, players):
    p = shots[shots["player"] == player]
    hb = ax.hexbin(p["shot_x"], p["shot_y"], C=p["vs_league"] * 100, gridsize=GRID, extent=EXTENT,
                   reduce_C_function=np.mean, mincnt=8, cmap="RdBu_r", vmin=-20, vmax=20)
    draw_court(ax)
    diff = summary.loc[player, "vs_league_pts"]
    ax.set_title(f"{player}\n{len(p):,} shots, {diff:+.1f} pts vs league", fontsize=10)
for ax in list(axes.flat)[len(players):]:
    ax.axis("off")
fig.colorbar(hb, ax=axes, shrink=0.7, label="Make % minus league make % from the same spot")
fig.suptitle(f"Hot and cold zones vs the league, {seasons} (red = better than league)", fontsize=13)
plt.savefig("hot_zones_players.png", dpi=150, bbox_inches="tight")
plt.show()
