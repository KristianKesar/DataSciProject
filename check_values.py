# Kristian Kesar, C00296348
import sqlite3
import pandas as pd

conn = sqlite3.connect("nba.db")

# Text columns that need converting before modelling
COLUMNS = ["distance", "quarter", "time_remaining", "status", "shot_type"]

for col in COLUMNS:
    count = pd.read_sql(f"SELECT COUNT(DISTINCT {col}) AS n FROM seasons", conn)["n"][0]
    top = pd.read_sql(
        f"SELECT {col}, COUNT(*) AS shots FROM seasons "
        f"GROUP BY {col} ORDER BY shots DESC LIMIT 15",
        conn,
    )
    print("=" * 50)
    print(f"{col}  ({count} different values)")
    print("=" * 50)
    print(top.to_string(index=False))
    print()

# How often shots go in overall - the baseline your model needs to beat
made = pd.read_sql("SELECT AVG(made) AS rate FROM seasons", conn)["rate"][0]
print(f"Overall shots made: {made:.1%}")
print(f"Always guessing 'miss' would be right {1 - made:.1%} of the time")

conn.close()
