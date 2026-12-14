# COSC 329 Project: Predicting At-Risk Students (OULAD)

Jonah Marvin. Project option 2, 1-person version.

Predicts, at the halfway point of a course, which students will fail or withdraw, using the
Open University Learning Analytics Dataset (OULAD) and five classifiers: random forest, XGBoost,
logistic regression, SVM and naive Bayes. The full write-up is in the report submitted on Canvas.

## Status

Complete. Every requirement of the 1-person option and every step of my project plan is done.
No known bugs. See Known issues for things to be aware of.

## Files, by step of the project plan

| Plan step | Files | Output |
| --- | --- | --- |
| Set up, download the data | requirements.txt, download_data.py | data/raw/ (the 7 OULAD tables) |
| Explore the data | load_data.py, eda.py | results/eda.txt |
| Define at-risk and the halfway cut-off | config.py, features.py (cutoff_days, students) | |
| Build the features from data up to the cut-off | features.py | data/processed/features.csv |
| Five models, SMOTE on the training folds only | models.py | |
| Full run: 10-fold cross-validation x 25 shuffled trials | evaluate.py | results/fold_scores.csv, results/run_log.txt |
| Mean and standard deviation of the 4 metrics, graphs | evaluate.py, plots.py | results/summary.csv, results/metrics.png, results/roc_curves.png |
| Interpretation: side checks, baselines and feature importance | checks.py, baselines.py, importance.py | results/checks.csv, results/checks_log.txt, results/baselines.csv, results/importance.csv, results/importance.png |
| Video and report | | submitted on Canvas |

config.py holds the settings every script shares: paths, the cut-off fraction, which results count
as at-risk, the number of folds and trials, and the random seed. The .txt files in results/ are the
saved console output of eda.py, evaluate.py and checks.py from the full run.

## How to run

Tested with Python 3.14 on Windows 11, with pandas 3.1, numpy 2.5, scikit-learn 1.9,
imbalanced-learn 0.14, xgboost 3.4 and matplotlib 3.11. requirements.txt gives the minimum versions.
From the repo folder, create an environment and install the libraries.

Windows (PowerShell):

```
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

If PowerShell says running scripts is disabled, run
`Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` first.

macOS or Linux:

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Then run the scripts in this order:

| Command | What it does | Time |
| --- | --- | --- |
| `python download_data.py` | downloads OULAD (about 45 MB) into data/raw | about a minute |
| `python eda.py` | prints an overview of the data | under a minute |
| `python features.py` | builds data/processed/features.csv | under a minute |
| `python evaluate.py` | the full experiment, see below | about an hour |
| `python checks.py` | the no-SMOTE and grouped-by-student checks | a few minutes |
| `python baselines.py` | scores three one-line rules for comparison | a few seconds |
| `python importance.py` | feature importance table and chart | under a minute |
| `python plots.py` | the metrics chart and the ROC curves | a few minutes |

If download_data.py fails (for example with a certificate error on macOS), download the zip from the
UCI page below and unzip the CSV files into data/raw.

results/ already holds the output of the full run. evaluate.py skips any trial already saved in
results/fold_scores.csv and says how many it skipped, so on a fresh clone (after features.py) it only
prints the saved summary. To run the full experiment again (about 51 minutes on 2 CPU cores, 37 on 8),
delete results/fold_scores.csv first. For a quick check instead, delete it and run:

```
python evaluate.py --trials 2 --models "Logistic Regression"
```

Every run is seeded, so rerunning on the same machine gives the same numbers. A full rerun on a
second machine matched every mean in results/summary.csv to three decimals, while a few single-fold
scores differed slightly because of floating-point differences between machines. A quick check like
the one above overwrites results/fold_scores.csv and results/summary.csv with the smaller run;
`git checkout results/` restores the saved results.

## Testing

Each script prints what it produced. Models are judged on precision, recall, F1 and ROC-AUC for the
at-risk class, from cross-validation. The report explains each test case and its result.

| Test case | Command | Pass criterion |
| --- | --- | --- |
| 1. Building the features | `python features.py` | 24,601 students, 9,216 at risk, 18 features |
| 2. Full experiment | `python evaluate.py` | all 1,250 fits finish; summary.csv matches fold_scores.csv |
| 3. Without SMOTE | `python checks.py` | compared with trial 0 on the same folds |
| 4. Grouped by student | `python checks.py` | within the fold-to-fold spread of test case 2 |
| 5. Feature importance | `python importance.py` | the three models agree on the main features |

## Known issues

- evaluate.py reuses the trials saved in results/fold_scores.csv. If features.py changes, delete
  that file first, or the old scores are reused.
- The cut-off is half the course length, rounded half to even, so a 269-day course has its cut-off
  on day 134.
- A student who submitted nothing before the cut-off gets a mean score of 0, meaning nothing
  submitted, not a score of 0. The same happens for 6 students whose scores are all missing.
- 93 students marked Withdrawn have no unregistration date, so they stay in the data as at-risk.
  2 students who registered after their course's cut-off are also kept.
- The data is not in the repo (about 450 MB unzipped, and features.csv contains student IDs).
  download_data.py gets it.

## Data source

Kuzilek, J., Hlosta, M., and Zdrahal, Z. "Open University Learning Analytics dataset",
Scientific Data 4, 170171 (2017). https://doi.org/10.1038/sdata.2017.171

Downloaded from the UCI Machine Learning Repository (dataset 349):
https://archive.ics.uci.edu/dataset/349/open+university+learning+analytics+dataset
