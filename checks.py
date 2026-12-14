import os

import pandas as pd
from imblearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, cross_validate
from sklearn.preprocessing import StandardScaler

from config import FEATURES_FILE, N_FOLDS, RESULTS_DIR, SEED
from evaluate import METRICS
from features import feature_columns
from models import MODEL_NAMES, build_model, build_pipeline

CHECKS_FILE = os.path.join(RESULTS_DIR, "checks.csv")


def without_smote(name, seed):
    return Pipeline([("scale", StandardScaler()), ("model", build_model(name, seed))])


def run(pipeline, folds, X, y, groups=None):
    result = cross_validate(pipeline, X, y, cv=folds, groups=groups, scoring=METRICS,
                            n_jobs=-1, error_score="raise")
    return {metric: result["test_" + metric].mean() for metric in METRICS}


def main():
    data = pd.read_csv(FEATURES_FILE)
    X = data[feature_columns(data)]
    y = data["at_risk"]
    folds = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    # keeps all rows of a student in one fold, since some students have more than one row
    grouped = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)

    rows = []
    for name in MODEL_NAMES:
        rows.append({"model": name, "check": "main setup", **run(build_pipeline(name, SEED), folds, X, y)})
        rows.append({"model": name, "check": "no SMOTE", **run(without_smote(name, SEED), folds, X, y)})
        rows.append({"model": name, "check": "grouped by student",
                     **run(build_pipeline(name, SEED), grouped, X, y, data["id_student"])})
        print("Done:", name)

    table = pd.DataFrame(rows)
    table.round(4).to_csv(CHECKS_FILE, index=False)
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
