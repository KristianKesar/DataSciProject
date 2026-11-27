# Kristian Kesar, C00296348
import glob
import os
import sqlite3
import pandas as pd

# Change this to the folder your CSVs are in
FOLDER = "data"
DATABASE = "nba.db"

# Start fresh each time
if os.path.exists(DATABASE):
    os.remove(DATABASE)

conn = sqlite3.connect(DATABASE)
total = 0

# Add one season at a time, so the whole 4.4 million rows are never in memory at once
for file in sorted(glob.glob(f"{FOLDER}/*.csv")):
    season = os.path.basename(file).replace(".csv", "")   # e.g. "2000-01"
    df = pd.read_csv(file, low_memory=False)
    df.insert(0, "SEASON", season)
    df.to_sql("seasons", conn, if_exists="append", index=False)
    total += len(df)
    print(f"{season}: added {len(df):,} rows")

# Index on SEASON so filtering by season is fast
conn.execute("CREATE INDEX idx_season ON seasons(SEASON)")
conn.commit()
conn.close()

print(f"\nSaved {DATABASE}: {total:,} rows in the 'seasons' table")

# ---------------------------------------------------------------
# How to use it in your analysis scripts:
#
#   conn = sqlite3.connect("nba.db")
#   df = pd.read_sql("SELECT * FROM seasons WHERE SEASON = '2015-16'", conn)
#
# Only load the rows and columns you need for each question.
# ---------------------------------------------------------------
