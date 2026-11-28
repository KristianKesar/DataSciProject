# Kristian Kesar, C00296348
# Runs the whole pipeline in order, saves every script's output to logs/,
# and stops at the first error.
#
# Usage (from the project folder, with eda.ipynb closed):
#   python run_all.py                 # clean -> models -> clustering -> era charts -> EDA notebook
#   python run_all.py --from-csv      # also rebuild nba.db from the season CSVs first
#   python run_all.py --skip-eda      # don't re-execute the notebook
#
# Charts are saved as .png files instead of popping up, so nothing waits for you.

import os
import subprocess
import sys
import time
from pathlib import Path

LOG_DIR = Path("logs")

STEPS = [
    ("build_tables.py", "Combine the season CSVs into nba.db", "from-csv"),
    ("check_data_issues.py", "Check score leakage and clock formats", None),
    ("clean_data.py", "Build the cleaned shots_clean table", None),
    ("train_improved.py", "New features, tuning and final model comparison", None),
    ("cluster_players.py", "K-means clustering of shooter types", None),
    ("era_comparison.py", "2000s vs modern-era shot selection", None),
    ("hot_zones.py", "Shooting heat maps: league and star players", None),
    ("era_stability.py", "Do models trained on the 2000s go stale?", None),
]


def run_step(script, description):
    LOG_DIR.mkdir(exist_ok=True)
    log_path = LOG_DIR / f"{Path(script).stem}.txt"
    print(f"\n=== {script}: {description}")
    start = time.time()
    env = {**os.environ, "MPLBACKEND": "Agg", "PYTHONIOENCODING": "utf-8"}
    with open(log_path, "w", encoding="utf-8") as log:
        process = subprocess.Popen([sys.executable, script], stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True, env=env, encoding="utf-8")
        for line in process.stdout:          # show progress live and keep a copy
            print("   " + line, end="")
            log.write(line)
        process.wait()
    minutes = (time.time() - start) / 60
    if process.returncode != 0:
        print(f"\nFAILED: {script} (see {log_path}). Fix it, then run again.")
        sys.exit(1)
    print(f"--- done in {minutes:.1f} min, output saved to {log_path}")


def run_notebook():
    print("\n=== eda.ipynb: re-running the EDA notebook")
    result = subprocess.run(
        [sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute",
         "--inplace", "eda.ipynb", "--ExecutePreprocessor.timeout=1800"],
        capture_output=True, text=True,
        # notebooks need their inline backend to keep charts, so no MPLBACKEND here
        env={k: v for k, v in os.environ.items() if k != "MPLBACKEND"})
    if result.returncode != 0:
        if "No module named" in result.stderr:
            print("--- skipped: nbconvert is not installed (pip install nbconvert ipykernel), "
                  "or open eda.ipynb and use Restart + Run All instead.")
            return
        print(result.stderr[-2000:])
        print("Notebook failed: open eda.ipynb and use Restart + Run All to see the error.")
        sys.exit(1)
    print("--- done, charts updated inside eda.ipynb")


if __name__ == "__main__":
    flags = set(sys.argv[1:])
    if not Path("nba.db").exists() and "--from-csv" not in flags:
        sys.exit("nba.db not found: run from the project folder, or add --from-csv to build it.")

    total = time.time()
    for script, description, needs_flag in STEPS:
        if needs_flag and f"--{needs_flag}" not in flags:
            continue
        if not Path(script).exists():
            sys.exit(f"Missing {script}: put it in this folder first.")
        run_step(script, description)

    if "--skip-eda" not in flags and Path("eda.ipynb").exists():
        run_notebook()

    print(f"\nAll steps finished in {(time.time() - total) / 60:.1f} min. "
          f"Logs are in {LOG_DIR}/, charts and CSVs are in this folder.")
