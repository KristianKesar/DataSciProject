# Kristian Kesar, C00296348
# Cleans the raw `seasons` table into a model-ready `shots_clean` table.
#
# Fixes applied (all found during EDA, see the write-up):
#   1. score_margin comes from the running `score` column (shooting team first,
#      e.g. "7-6" = leading by 1); `status` only says leads / trails / tied.
#   2. The recorded score includes the shot's own points when it was made, so
#      score_margin is converted to the margin BEFORE the shot (no target leakage).
#      Run check_data_issues.py first to confirm this applies to your data.
#   3. 2020 "bubble" games are moved from the 2020-21 file back to 2019-20.

import sqlite3

import numpy as np
import pandas as pd

DATABASE = "nba.db"

# Set from the result of check_data_issues.py (test 1).
# True  = the score column is recorded AFTER the shot -> subtract the shot's points
# False = the score is recorded BEFORE the shot -> use it as it is
SCORE_RECORDED_AFTER_SHOT = True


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
    """Seconds left in the period: '05:32' -> 332, '0:45.3' -> 45.3, '45.3' -> 45.3."""
    text = series.astype(str).str.strip()
    has_colon = text.str.contains(":")
    parts = text.str.split(":", n=1, expand=True)
    if parts.shape[1] == 1:                         # no colons at all in this batch
        parts[1] = np.nan
    minutes = pd.to_numeric(parts[0], errors="coerce")
    seconds = pd.to_numeric(parts[1], errors="coerce")
    with_colon = minutes * 60 + seconds
    without_colon = pd.to_numeric(text, errors="coerce")   # e.g. "45.3" = seconds only
    return with_colon.where(has_colon, without_colon)


def score_parts(series):
    """'7-6' -> (7, 6): shooting team's score, opponent's score."""
    parts = series.astype(str).str.split("-", n=1, expand=True)
    return pd.to_numeric(parts[0], errors="coerce"), pd.to_numeric(parts[1], errors="coerce")


def clean_season(df):
    """Turn one season of raw rows into clean numeric columns."""
    own, opp = score_parts(df["score"])
    is_three = df["shot_type"].astype(str).str.contains("3").astype(int)
    made = df["made"].astype(int)
    recorded_margin = own - opp

    clean = pd.DataFrame({
        "season": df["SEASON"],
        "season_start": df["SEASON"].str[:4].astype(int),   # "2015-16" -> 2015, used for splitting
        "match_id": df["match_id"],
        "player": df["player"],
        "team": df["team"],
        "shot_x": df["shotX"],
        "shot_y": df["shotY"],
        "distance_ft": to_number(df["distance"]),
        "is_three": is_three,
        "quarter": quarter_to_number(df["quarter"]),
        "seconds_left": time_to_seconds(df["time_remaining"]),
        "score_margin": recorded_margin,
        "made": made,
    })

    # Sanity check on the RECORDED score: its sign must agree with `status`
    status = df["status"].astype(str).str.lower()
    expected = status.map({"leads": 1, "trails": -1, "tied": 0})
    mismatch = int((expected.notna() & (expected != np.sign(recorded_margin))).sum())

    # Leakage fix: remove this shot's own points to get the margin BEFORE the shot
    if SCORE_RECORDED_AFTER_SHOT:
        clean["score_margin"] = recorded_margin - made * np.where(is_three == 1, 3, 2)

    return clean, mismatch


def main():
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
        clean, mismatch = clean_season(df)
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
    print(f"Score margin: {'pre-shot (leakage fix applied)' if SCORE_RECORDED_AFTER_SHOT else 'as recorded'}")

    conn.execute("CREATE INDEX idx_clean_season ON shots_clean(season_start)")
    conn.commit()

    print("\nSample of shots_clean:")
    print(pd.read_sql("SELECT * FROM shots_clean LIMIT 5", conn).to_string(index=False))
    conn.close()


if __name__ == "__main__":
    main()
