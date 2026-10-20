import pandas as pd
from pathlib import Path
from collections import defaultdict

files = sorted(Path("data").rglob("*.csv"))

groups = defaultdict(list)
for f in files:
    year, month = int(f.stem[:4]), int(f.stem[4:6])
    start = year if month >= 8 else year - 1   # Aug–Dec = new season, Jan–Jul = previous season
    groups[f"{start}-{str(start + 1)[2:]}"].append(f)

Path("by_season").mkdir(exist_ok=True)

for season, season_files in sorted(groups.items()):
    df = pd.concat((pd.read_csv(f, low_memory=False) for f in season_files), ignore_index=True)
    df.to_csv(f"by_season/{season}.csv", index=False)
    print(f"{season}: {len(season_files)} days, {len(df):,} rows")