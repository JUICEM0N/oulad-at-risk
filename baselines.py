import os

import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score

from config import FEATURES_FILE, RESULTS_DIR

BASELINES_FILE = os.path.join(RESULTS_DIR, "baselines.csv")


def rules(data):
    # one-line rules with no training, as a reference point for the models
    return {
        "flag anyone who missed an assessment": (data["assess_missed"] > 0).astype(int),
        "flag anyone with no clicks in the last 14 days": (data["recent_clicks"] == 0).astype(int),
        "flag every student": pd.Series(1, index=data.index),
    }


def main():
    data = pd.read_csv(FEATURES_FILE)
    y = data["at_risk"]
    rows = []
    for name, flagged in rules(data).items():
        rows.append({"rule": name, "flagged": flagged.sum(), "precision": precision_score(y, flagged),
                     "recall": recall_score(y, flagged), "f1": f1_score(y, flagged)})
    table = pd.DataFrame(rows)
    table.round(4).to_csv(BASELINES_FILE, index=False)
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
