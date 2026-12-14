import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from config import FEATURES_FILE, N_FOLDS, RESULTS_DIR, SEED, SUMMARY_FILE
from evaluate import METRICS
from features import feature_columns
from models import MODEL_NAMES, build_pipeline

METRICS_CHART = os.path.join(RESULTS_DIR, "metrics.png")
ROC_CHART = os.path.join(RESULTS_DIR, "roc_curves.png")
METRIC_LABELS = ["Precision", "Recall", "F1", "ROC-AUC"]


def metrics_chart():
    # error bars are the std over trials
    summary = pd.read_csv(SUMMARY_FILE, index_col="model")
    # a quick run with --models may have saved only some of the models
    names = [name for name in MODEL_NAMES if name in summary.index]
    x = np.arange(len(METRICS))
    width = 0.15
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for i, name in enumerate(names):
        means = [summary.loc[name, metric + "_mean"] for metric in METRICS]
        stds = [summary.loc[name, metric + "_std"] for metric in METRICS]
        offset = (i - (len(names) - 1) / 2) * width
        ax.bar(x + offset, means, width, yerr=stds, capsize=2, label=name)
    ax.set_xticks(x)
    ax.set_xticklabels(METRIC_LABELS)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Mean over trials")
    trials = summary["trials"].max()
    ax.set_title(f"Mean of each metric over {trials} trials of {N_FOLDS}-fold cross-validation")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=len(names), fontsize=8)
    fig.tight_layout()
    fig.savefig(METRICS_CHART, dpi=150)
    print("Saved", METRICS_CHART)


def out_of_fold_scores(name, X, y):
    folds = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    # the SVM has no probabilities, so its distance from the boundary is the score
    if name == "SVM":
        return cross_val_predict(build_pipeline(name, SEED), X, y, cv=folds, method="decision_function", n_jobs=-1)
    probabilities = cross_val_predict(build_pipeline(name, SEED), X, y, cv=folds, method="predict_proba", n_jobs=-1)
    return probabilities[:, 1]


def roc_chart():
    data = pd.read_csv(FEATURES_FILE)
    X = data[feature_columns(data)]
    y = data["at_risk"]
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    for name in MODEL_NAMES:
        scores = out_of_fold_scores(name, X, y)
        false_positive, true_positive, _ = roc_curve(y, scores)
        # pooled over all students, so it can differ slightly from the mean fold AUC
        ax.plot(false_positive, true_positive, label=f"{name} (AUC {roc_auc_score(y, scores):.3f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", label="Random guess")
    ax.set_xlabel("False positive rate (not at-risk students flagged)")
    ax.set_ylabel("True positive rate (at-risk students caught)")
    ax.set_title("ROC curves, trial 0")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(ROC_CHART, dpi=150)
    print("Saved", ROC_CHART)


def main():
    metrics_chart()
    roc_chart()


if __name__ == "__main__":
    main()
