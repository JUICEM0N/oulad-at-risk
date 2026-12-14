import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from config import FEATURES_FILE, RESULTS_DIR, SEED
from features import feature_columns
from models import build_pipeline

IMPORTANCE_FILE = os.path.join(RESULTS_DIR, "importance.csv")
IMPORTANCE_CHART = os.path.join(RESULTS_DIR, "importance.png")


def importance_table(X, y):
    table = pd.DataFrame(index=X.columns)
    for name, column in [("Random Forest", "rf_importance"), ("XGBoost", "xgb_importance")]:
        pipeline = build_pipeline(name, SEED).fit(X, y)
        table[column] = pipeline.named_steps["model"].feature_importances_
    # weights are on scaled features so their sizes compare, positive means toward at-risk
    pipeline = build_pipeline("Logistic Regression", SEED).fit(X, y)
    table["lr_weight"] = pipeline.named_steps["model"].coef_[0]
    return table.sort_values("rf_importance", ascending=False)


def chart(table):
    fig, axes = plt.subplots(1, 3, figsize=(12, 6), sharey=True)
    titles = ["Random forest importance", "XGBoost importance", "Logistic regression weight"]
    for ax, column, title in zip(axes, table.columns, titles):
        ax.barh(table.index, table[column])
        ax.set_title(title, fontsize=10)
        ax.axvline(0, color="grey", linewidth=0.8)
    axes[0].invert_yaxis()
    fig.tight_layout()
    fig.savefig(IMPORTANCE_CHART, dpi=150)
    print("Saved", IMPORTANCE_CHART)


def main():
    data = pd.read_csv(FEATURES_FILE)
    table = importance_table(data[feature_columns(data)], data["at_risk"])
    table.round(4).to_csv(IMPORTANCE_FILE)
    print(table.round(3).to_string())
    chart(table)


if __name__ == "__main__":
    main()
