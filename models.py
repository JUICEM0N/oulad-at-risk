from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

MODEL_NAMES = ["Random Forest", "XGBoost", "Logistic Regression", "SVM", "Naive Bayes"]


def build_model(name, seed):
    # n_jobs=1 because cross_validate already runs the folds in parallel
    if name == "Random Forest":
        return RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=1)
    if name == "XGBoost":
        return XGBClassifier(n_estimators=200, random_state=seed, n_jobs=1)
    if name == "Logistic Regression":
        return LogisticRegression(max_iter=1000)
    if name == "SVM":
        return SVC(kernel="rbf")
    if name == "Naive Bayes":
        return GaussianNB()
    raise ValueError("Unknown model: " + name)


def build_pipeline(name, seed):
    # SMOTE only runs during fit, so only the training folds are resampled
    # and the test fold keeps the real class balance
    return Pipeline([
        ("scale", StandardScaler()),
        ("smote", SMOTE(random_state=seed)),
        ("model", build_model(name, seed)),
    ])
