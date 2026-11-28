# Project log

**Kristian Kesar, C00296348** · Data Science 1 portfolio: NBA shot prediction

> Draft built from my working notes. Add what you thought, decided and struggled with each week, and fill in every [ ] with your own results.

## Week of 5 October
- Chose the topic for the spec proposal. Considered the Steam store, F1 and football; picked the NBA because good datasets are available online.
- Wrote the one-page spec proposal (technologies, data sets, questions to explore).

## Week of 19 October
- Downloaded the techbaron13 NBA shots dataset from Kaggle: one CSV per season, 2000-01 to 2021-22.
- Profiled every file (`analyse_csvs.py`): no missing values, three leftover `Unnamed` index columns, and several numeric fields stored as text.
- Checked how the files relate (`find_joins.py`) and realised they are one table split by season, so they need stacking, not joining.
- At about 4.6 million rows, the combined data is too big for one CSV, so I loaded it into SQLite (`build_tables.py`) one season at a time.
- Decided on the research question: predict whether a shot goes in (`made`) from location, time and game situation.
- Checked the text formats (`check_values.py`) and wrote the cleaning script (`clean_data.py`).
- Planned the EDA notebook sections.

## Week of 26 October
- [ ] Ran the EDA notebook: add the main findings and any problems you hit.

## Week of 2 November
- Trained the first models with a season-based split (train 2000-2017, test 2018-2021):
  - Logistic regression: 60.9% accuracy, ROC AUC 0.633 (baseline 53.8%)
  - Random forest (500k-shot sample): 62.7% accuracy, ROC AUC 0.636
- EDA findings: accuracy falls from about 69% at the rim to a flat 39-40% across mid-range; three-point share rose from about 17% to about 40%; accuracy drops from Q1 to overtime.
- Data problems found during EDA:
  - The 2020 "bubble" games were filed under 2020-21 because the source splits seasons on 1 August.
  - 2021-22 is incomplete (ends 21 March 2022).
  - Last-minute clock times come in two formats that behave very differently.
  - `score_margin` was 0 for every shot (parsing bug). After fixing it, a 12-point jump at 0 suggested the score is recorded after the shot, which would leak the answer.
- Wrote and submitted the draft portfolio (3 November).

## Week of 9 November
- Planned the final portfolio: fix the data issues, improve the features, add a second model.
- Wrote `check_data_issues.py` to confirm the leakage and investigate the clock formats.
- Updated `clean_data.py`: margin before the shot, more robust time parsing, bubble-games correction.
- [ ] Results of the leakage check and the clock-format check

## Week of 16 November
- Added new features: distance from the centre line, shot angle, and the shooter's make % from earlier seasons only.
- Changed to a train / validation / test split (2000-2014 / 2015-2017 / 2018-2021) so tuning never touches the test seasons.
- Tuned the random forest and the decision threshold on the validation seasons; added permutation importance.
- Built the second model: k-means clustering of players into shooter types from their shot zones.
- [ ] Final model results and the shooter types found

## Week of 23 November
- Added `run_all.py` to run the whole pipeline with one command and save logs.
- Added ROC and calibration charts, and an era comparison (2000s vs 2017-2021).
- Wrote the README, requirements and .gitignore, and set up the GitHub repo.
- [ ] Final write-up finished and submitted
- [ ] Presentation prepared
