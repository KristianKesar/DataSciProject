import sqlite3

import numpy as np
import pandas as pd

DATABASE = "nba.db"

# Kristian Kesar, C00296348
# Cleans the raw `seasons` table into a model-ready `shots_clean` table.
# score_margin comes from the running `score` column (shooting team first,
# e.g. "7-6" = leading by 1); `status` only says leads / trails / tied.


def to_number(series):
    """Pull the first number out of text, e.g. '12ft' -> 12."""
    return pd.to_numeric(series.astype(str).str.extract(r"(\d+\.?\d*)")[0], errors="coerce")


def quarter_to_number(series):
    """'1st quarter' -> 1 ... '4th quarter' -> 4, '1st overtime' -> 5, '2nd overtime' -> 6."""
    text = series.astype(str).str.lower()
    number = to_number(text)
    is_overtime = text.str.contains("ot|overtime")
    return number.where(~is_overtime, number + 4)


def time_to_seconds(series):
    """'05:32' -> 332 seconds left in the period."""
    parts = series.astype(str).str.split(":", expand=True)
    minutes = pd.to_numeric(parts[0], errors="coerce")
    seconds = pd.to_numeric(parts[1], errors="coerce")
    return minutes * 60 + seconds


def score_to_margin(series):
    """Running score, shooting team first: '7-6' -> +1, '0-2' -> -2."""
    parts = series.astype(str).str.split("-", n=1, expand=True)
    own = pd.to_numeric(parts[0], errors="coerce")
    opp = pd.to_numeric(parts[1], errors="coerce")
    return own - opp


conn = sqlite3.connect(DATABASE)
conn.execute("DROP TABLE IF EXISTS shots_clean")

seasons = pd.read_sql("SELECT DISTINCT SEASON FROM seasons ORDER BY SEASON", conn)["SEASON"]

# Clean one season at a time to keep memory use low
for season in seasons:
    df = pd.read_sql(
        "SELECT SEASON, match_id, player, team, shotX, shotY, quarter, "
        "time_remaining, distance, status, score, shot_type, made "
        "FROM seasons WHERE SEASON = ?",
        conn, params=(season,),
    )

    clean = pd.DataFrame({
        "season": df["SEASON"],
        "season_start": df["SEASON"].str[:4].astype(int),   # "2015-16" -> 2015, handy for splitting
        "match_id": df["match_id"],
        "player": df["player"],
        "team": df["team"],
        "shot_x": df["shotX"],
        "shot_y": df["shotY"],
        "distance_ft": to_number(df["distance"]),
        "is_three": df["shot_type"].astype(str).str.contains("3").astype(int),
        "quarter": quarter_to_number(df["quarter"]),
        "seconds_left": time_to_seconds(df["time_remaining"]),
        "score_margin": score_to_margin(df["score"]),
        "made": df["made"].astype(int),
    })

    # Sanity check: the margin's sign must agree with the status column
    status = df["status"].astype(str).str.lower()
    expected = status.map({"leads": 1, "trails": -1, "tied": 0})
    mismatch = (expected.notna() & (expected != np.sign(clean["score_margin"]))).sum()
    if mismatch:
        print(f"  WARNING {season}: {mismatch} rows where score and status disagree")

    # Report and drop any rows that couldn't be converted
    bad = clean.isna().any(axis=1)
    if bad.sum() > 0:
        print(f"  {season}: dropping {bad.sum()} rows that couldn't be parsed")
    clean = clean[~bad]

    clean.to_sql("shots_clean", conn, if_exists="append", index=False)
    print(f"{season}: {len(clean):,} clean shots")

# Season correction: the source files split seasons on 1 August, so the 2020
# "bubble" games that finished the COVID-paused 2019-20 season were filed
# under 2020-21. The real 2020-21 season started on 22 December 2020.
moved = conn.execute("""
    UPDATE shots_clean
    SET season = '2019-20', season_start = 2019
    WHERE SUBSTR(match_id, 1, 8) BETWEEN '20200801' AND '20201130'
""").rowcount
print(f"\nSeason correction: moved {moved:,} bubble-game shots from 2020-21 to 2019-20")

conn.execute("CREATE INDEX idx_clean_season ON shots_clean(season_start)")
conn.commit()

# Quick check of the result
print("\nSample of shots_clean:")
print(pd.read_sql("SELECT * FROM shots_clean LIMIT 5", conn).to_string(index=False))
conn.close()
