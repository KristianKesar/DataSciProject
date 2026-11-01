import sqlite3
import pandas as pd

DATABASE = "nba.db"

# NOTE: these parsers are based on guessed formats ("12ft", "1st quarter",
# "05:32", "led by 5", "3-pointer"). Check them against your check_values.py
# output and adjust if your data looks different.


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


def status_to_margin(series):
    """'led by 5' -> 5, 'trailed by 2' -> -2, 'tied' -> 0."""
    text = series.astype(str).str.lower()
    margin = to_number(text).fillna(0)
    return margin.where(~text.str.contains("trail"), -margin)


conn = sqlite3.connect(DATABASE)
conn.execute("DROP TABLE IF EXISTS shots_clean")

seasons = pd.read_sql("SELECT DISTINCT SEASON FROM seasons ORDER BY SEASON", conn)["SEASON"]

# Clean one season at a time to keep memory use low
for season in seasons:
    df = pd.read_sql(
        "SELECT SEASON, match_id, player, team, shotX, shotY, quarter, "
        "time_remaining, distance, status, shot_type, made "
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
        "score_margin": status_to_margin(df["status"]),
        "made": df["made"].astype(int),
    })

    # Report and drop any rows that couldn't be converted
    bad = clean.isna().any(axis=1)
    if bad.sum() > 0:
        print(f"  {season}: dropping {bad.sum()} rows that couldn't be parsed")
    clean = clean[~bad]

    clean.to_sql("shots_clean", conn, if_exists="append", index=False)
    print(f"{season}: {len(clean):,} clean shots")

conn.execute("CREATE INDEX idx_clean_season ON shots_clean(season_start)")
conn.commit()

# Quick check of the result
print("\nSample of shots_clean:")
print(pd.read_sql("SELECT * FROM shots_clean LIMIT 5", conn).to_string(index=False))
conn.close()
