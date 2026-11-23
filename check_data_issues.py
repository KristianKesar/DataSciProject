# Kristian Kesar, C00296348
# Diagnoses two data issues found during EDA, using the RAW `seasons` table:
#   Test 1 - Is the `score` column recorded before or after each shot? (target leakage)
#   Test 2 - Why do last-minute shots behave so differently depending on how
#            the clock time is written?
# Run this BEFORE clean_data.py and use the verdict to set SCORE_RECORDED_AFTER_SHOT.

import re
import sqlite3

import pandas as pd

from clean_data import quarter_to_number, score_parts, time_to_seconds, to_number

DATABASE = "nba.db"
SAMPLE_SEASONS = ["2005-06", "2017-18"]   # one early and one late season

conn = sqlite3.connect(DATABASE)


# ---------------------------------------------------------------------------
# Test 1: score recorded before or after the shot?
# A team's FIRST shot of a game: if the score is recorded BEFORE the shot, the
# team's own score is 0 whether the shot goes in or not. If it is recorded
# AFTER the shot, a made first shot already shows 2 or 3 points.
# ---------------------------------------------------------------------------
print("=" * 70)
print("TEST 1: Is the score recorded before or after the shot?")
print("=" * 70)

after_votes = []
for season in SAMPLE_SEASONS:
    df = pd.read_sql(
        "SELECT rowid AS row_order, match_id, team, quarter, time_remaining, score, made "
        "FROM seasons WHERE SEASON = ?", conn, params=(season,))
    if df.empty:
        print(f"{season}: not found, skipping")
        continue

    df["quarter_n"] = quarter_to_number(df["quarter"])
    df["secs"] = time_to_seconds(df["time_remaining"])
    df["own"], _ = score_parts(df["score"])
    df["made"] = df["made"].astype(int)

    # Chronological order within each game: quarter ascending, clock counting down
    df = df.sort_values(["match_id", "team", "quarter_n", "secs", "row_order"],
                        ascending=[True, True, True, False, True])
    first = df.groupby(["match_id", "team"]).head(1)

    made_first = first[first["made"] == 1]
    missed_first = first[first["made"] == 0]
    made_zero = (made_first["own"] == 0).mean()
    missed_zero = (missed_first["own"] == 0).mean()

    print(f"\n{season}: {len(first):,} team first-shots")
    print(f"  Made first shots showing own score 0:   {made_zero:.1%}")
    print(f"  Missed first shots showing own score 0: {missed_zero:.1%}")
    print("  Own score on made first shots:", made_first["own"].value_counts().head(5).to_dict())

    after_votes.append(made_zero < 0.5 and missed_zero > 0.5)

print("\nVERDICT:")
if after_votes and all(after_votes):
    print("  Score is recorded AFTER the shot -> leakage confirmed.")
    print("  Keep SCORE_RECORDED_AFTER_SHOT = True in clean_data.py")
elif after_votes and not any(after_votes):
    print("  Score is recorded BEFORE the shot -> no leakage from the score itself.")
    print("  Set SCORE_RECORDED_AFTER_SHOT = False in clean_data.py")
else:
    print("  Mixed result - send this output for a closer look before changing anything.")


# ---------------------------------------------------------------------------
# Test 2: clock formats
# Group every raw time value by its "shape" (digits replaced by 9), e.g.
# "05:32" -> "99:99", "0:45.3" -> "9:99.9", and compare how those shots behave.
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("TEST 2: Clock-time formats")
print("=" * 70)

seasons = pd.read_sql("SELECT DISTINCT SEASON FROM seasons ORDER BY SEASON", conn)["SEASON"]
parts = []
for season in seasons:
    df = pd.read_sql(
        "SELECT time_remaining, made, distance, shot_type FROM seasons WHERE SEASON = ?",
        conn, params=(season,))
    df["season"] = season
    df["pattern"] = df["time_remaining"].astype(str).map(lambda s: re.sub(r"\d", "9", s.strip()))
    df["secs"] = time_to_seconds(df["time_remaining"])
    df["last_minute"] = df["secs"] < 60
    df["whole_second"] = df["secs"] == df["secs"].round()
    df["made"] = df["made"].astype(int)
    df["distance_ft"] = to_number(df["distance"])
    df["is_three"] = df["shot_type"].astype(str).str.contains("3").astype(int)
    parts.append(df.groupby(["season", "pattern", "last_minute", "whole_second"]).agg(
        shots=("made", "size"), makes=("made", "sum"),
        dist_sum=("distance_ft", "sum"), three_sum=("is_three", "sum")).reset_index())

summary = pd.concat(parts)


def describe(group_cols, data):
    out = data.groupby(group_cols)[["shots", "makes", "dist_sum", "three_sum"]].sum()
    out["make_%"] = (out["makes"] / out["shots"] * 100).round(1)
    out["avg_distance_ft"] = (out["dist_sum"] / out["shots"]).round(1)
    out["three_%"] = (out["three_sum"] / out["shots"] * 100).round(1)
    return out[["shots", "make_%", "avg_distance_ft", "three_%"]]


print("\nAll shots by time format:")
print(describe(["pattern"], summary).sort_values("shots", ascending=False).head(10).to_string())

last = summary[summary["last_minute"]]
print("\nLast-minute shots by format and whole vs fractional seconds:")
print(describe(["pattern", "whole_second"], last).sort_values("shots", ascending=False).head(10).to_string())

print("\nLast-minute shots per season (whole vs fractional seconds):")
per_season = describe(["season", "whole_second"], last).reset_index()
print(per_season.pivot(index="season", columns="whole_second", values=["shots", "make_%"]).to_string())

print("\nExample raw rows from the last minute:")
examples = pd.read_sql(
    "SELECT SEASON, quarter, time_remaining, distance, shot_type, score, made "
    "FROM seasons WHERE SEASON = ? AND time_remaining LIKE '%.%' LIMIT 8",
    conn, params=(SAMPLE_SEASONS[-1],))
print(examples.to_string(index=False))

conn.close()
