# Kristian Kesar, C00296348
"""
analyse_csvs.py - first-pass profiling of a folder of CSVs (NBA data project).

Usage:
    python analyse_csvs.py path/to/csv_folder [--out report_folder]

What it does:
  1. Loads every .csv in the folder
  2. Per file: shape, dtypes, missing values, duplicate rows, likely ID columns,
     numeric summary stats, top values of text columns
  3. Across files: columns shared between files (candidate join keys) and how
     well their values actually overlap
  4. Writes a Markdown report + summary CSVs + a missing-values chart

Requires: pandas, matplotlib  (pip install pandas matplotlib)
"""

import argparse
import itertools
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # no display needed
import matplotlib.pyplot as plt
import pandas as pd

ID_HINTS = ("id", "key", "code", "season", "date", "abbr", "abbreviation", "name")


def load_csvs(folder: Path) -> dict[str, pd.DataFrame]:
    frames = {}
    for path in sorted(folder.glob("*.csv")):
        try:
            frames[path.stem] = pd.read_csv(path, low_memory=False)
        except UnicodeDecodeError:
            frames[path.stem] = pd.read_csv(path, low_memory=False, encoding="latin-1")
        except Exception as e:  # keep going if one file is broken
            print(f"!! Could not read {path.name}: {e}")
    return frames


def likely_id_columns(df: pd.DataFrame) -> list[str]:
    """Columns whose names look like identifiers or whose values are fully unique."""
    ids = []
    for col in df.columns:
        name = col.lower()
        if any(h in name for h in ID_HINTS) or (df[col].is_unique and df[col].notna().all()):
            ids.append(col)
    return ids


def profile_file(name: str, df: pd.DataFrame) -> tuple[str, dict]:
    lines = [f"## {name}", ""]
    rows, cols = df.shape
    dupes = int(df.duplicated().sum())
    mem_mb = df.memory_usage(deep=True).sum() / 1e6
    lines.append(f"- **Rows:** {rows:,}  |  **Columns:** {cols}  |  "
                 f"**Duplicate rows:** {dupes:,}  |  **Memory:** {mem_mb:.1f} MB")

    ids = likely_id_columns(df)
    unique_ids = [c for c in ids if df[c].is_unique]
    lines.append(f"- **Likely ID / key columns:** {', '.join(ids) or 'none found'}")
    lines.append(f"- **Columns unique per row (possible primary key):** "
                 f"{', '.join(unique_ids) or 'none - may need a composite key'}")
    lines.append("")

    # Column overview table
    overview = pd.DataFrame({
        "dtype": df.dtypes.astype(str),
        "non_null": df.notna().sum(),
        "missing_%": (df.isna().mean() * 100).round(1),
        "unique": df.nunique(dropna=True),
        "example": df.apply(lambda s: s.dropna().iloc[0] if s.notna().any() else ""),
    })
    lines.append("### Columns")
    lines.append(overview.to_markdown())
    lines.append("")

    # Numeric stats
    num = df.select_dtypes("number")
    if not num.empty:
        lines.append("### Numeric summary")
        lines.append(num.describe().T.round(2).to_markdown())
        lines.append("")

    # Text columns that may need converting or cleaning
    text = df.select_dtypes(exclude="number")
    flags = []
    for col in text.columns:
        s = text[col].dropna().astype(str)
        if s.empty:
            continue
        as_num = pd.to_numeric(s.str.replace(",", "").str.rstrip("%"), errors="coerce")
        if as_num.notna().mean() > 0.95:
            flags.append(f"`{col}` looks numeric but is stored as text")
        elif any(k in col.lower() for k in ("date", "dob", "time")):
            parsed = pd.to_datetime(s, errors="coerce")
            if parsed.notna().mean() > 0.95:
                flags.append(f"`{col}` looks like a date - parse with pd.to_datetime")
        if (s != s.str.strip()).any():
            flags.append(f"`{col}` has leading/trailing whitespace")
    if flags:
        lines.append("### Cleaning flags")
        lines += [f"- {f}" for f in flags]
        lines.append("")

    # Top values of low-cardinality text columns
    low_card = [c for c in text.columns if 1 < df[c].nunique() <= 30]
    if low_card:
        lines.append("### Categorical columns (top values)")
        for col in low_card[:8]:
            top = df[col].value_counts().head(5)
            lines.append(f"- **{col}:** " + ", ".join(f"{k} ({v})" for k, v in top.items()))
        lines.append("")

    summary = {
        "file": name, "rows": rows, "columns": cols, "duplicate_rows": dupes,
        "total_missing_%": round(df.isna().mean().mean() * 100, 1),
        "likely_keys": ", ".join(ids),
    }
    return "\n".join(lines), summary


def find_join_keys(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """For every pair of files, check shared column names and how much their values overlap."""
    records = []
    for (a, da), (b, db) in itertools.combinations(frames.items(), 2):
        shared = set(da.columns) & set(db.columns)
        for col in sorted(shared):
            va, vb = set(da[col].dropna().unique()), set(db[col].dropna().unique())
            if not va or not vb:
                continue
            overlap = len(va & vb)
            records.append({
                "file_a": a, "file_b": b, "column": col,
                "unique_in_a": len(va), "unique_in_b": len(vb), "shared_values": overlap,
                "%_of_a_in_b": round(overlap / len(va) * 100, 1),
                "%_of_b_in_a": round(overlap / len(vb) * 100, 1),
                "unique_in_a_rows": da[col].is_unique,
                "unique_in_b_rows": db[col].is_unique,
            })
    return pd.DataFrame(records)


def relationship(row) -> str:
    if row.unique_in_a_rows and row.unique_in_b_rows:
        return "one-to-one"
    if row.unique_in_a_rows:
        return "one (a) to many (b)"
    if row.unique_in_b_rows:
        return "many (a) to one (b)"
    return "many-to-many (check before joining!)"


def plot_missing(frames: dict[str, pd.DataFrame], out: Path) -> None:
    pct = pd.Series({n: df.isna().mean().mean() * 100 for n, df in frames.items()}).sort_values()
    fig, ax = plt.subplots(figsize=(8, max(3, len(pct) * 0.3)))
    pct.plot.barh(ax=ax, color="#c9082a")
    ax.set_xlabel("% of cells missing")
    ax.set_title("Missing data by file")
    fig.tight_layout()
    fig.savefig(out / "missing_by_file.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Profile a folder of CSV files.")
    parser.add_argument("folder", type=Path, help="Folder containing the CSVs")
    parser.add_argument("--out", type=Path, default=Path("csv_report"), help="Output folder")
    args = parser.parse_args()

    frames = load_csvs(args.folder)
    if not frames:
        raise SystemExit(f"No CSV files found in {args.folder}")
    args.out.mkdir(parents=True, exist_ok=True)
    print(f"Loaded {len(frames)} files")

    sections, summaries = [], []
    for name, df in frames.items():
        text, summary = profile_file(name, df)
        sections.append(text)
        summaries.append(summary)
        print(f"  profiled {name}: {df.shape[0]:,} rows x {df.shape[1]} cols")

    summary_df = pd.DataFrame(summaries).sort_values("rows", ascending=False)
    summary_df.to_csv(args.out / "file_summary.csv", index=False)

    joins = find_join_keys(frames)
    if not joins.empty:
        joins["relationship"] = joins.apply(relationship, axis=1)
        # Only keep pairs that actually link up
        joins = joins[joins["shared_values"] > 0].sort_values(
            ["%_of_a_in_b", "shared_values"], ascending=False)
        joins.to_csv(args.out / "join_keys.csv", index=False)

    plot_missing(frames, args.out)

    report = ["# CSV Profiling Report", "",
              f"{len(frames)} files profiled from `{args.folder}`.", "",
              "## Overview", summary_df.to_markdown(index=False), "",
              "![Missing data](missing_by_file.png)", "",
              "## Candidate join keys",
              "Shared column names between files, with how many values actually match. "
              "High overlap + 'one to many' is usually a safe join.", ""]
    if joins.empty:
        report.append("_No shared column names found - keys may be named differently "
                      "across files (e.g. `PLAYER_ID` vs `person_id`); check manually._")
    else:
        cols = ["file_a", "file_b", "column", "shared_values",
                "%_of_a_in_b", "%_of_b_in_a", "relationship"]
        report.append(joins[cols].head(60).to_markdown(index=False))
    report += ["", "---", ""] + sections

    (args.out / "report.md").write_text("\n".join(report), encoding="utf-8")
    print(f"\nDone. Open {args.out / 'report.md'} (plus join_keys.csv, file_summary.csv)")


if __name__ == "__main__":
    main()
