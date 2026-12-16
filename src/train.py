"""Stages 5-6: build, tune and save every model.   Run: python -m src.train

Tuning uses 5-fold cross-validation on train.csv, grouped by title so a
title's human and AI versions are never split across folds. val.csv is used
only to compare the tuned models; test.csv and unseen.csv are not touched here.
Output: models/<name>.joblib, reports/val_results.csv, reports/best_params.json
"""
import json
import time
from pathlib import Path

import joblib
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler

from src.features import StyleFeatures

ROOT = Path(__file__).resolve().parents[1]
DATA, MODELS, REPORTS = ROOT / "data" / "processed", ROOT / "models", ROOT / "reports"
SEED = 42


def words(max_features=50000):
    return TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=max_features,
                           sublinear_tf=True)


def style():
    return Pipeline([("style", StyleFeatures()), ("scale", StandardScaler())])


def candidates():
    """name -> (pipeline, parameter grid). The first three are the proposal's
    models; the rest are the baseline, ablations and a small neural network."""
    lr = lambda: LogisticRegression(max_iter=3000)
    return {
        "dummy": (Pipeline([("clf", DummyClassifier(strategy="most_frequent"))]), {}),
        "logreg": (Pipeline([("feats", FeatureUnion([("words", words()), ("style", style())])),
                             ("clf", lr())]),
                   {"clf__C": [1, 10, 100], "feats__words__ngram_range": [(1, 1), (1, 2)]}),
        "logreg_words_only": (Pipeline([("words", words()), ("clf", lr())]), {"clf__C": [1, 10, 100]}),
        "logreg_style_only": (Pipeline([("style", style()), ("clf", lr())]), {"clf__C": [0.1, 1, 10]}),
        "naive_bayes": (Pipeline([("words", words()), ("clf", MultinomialNB())]),
                        {"clf__alpha": [0.01, 0.1, 1.0]}),
        "random_forest": (Pipeline([("feats", FeatureUnion([("words", words(5000)), ("style", style())])),
                                    ("clf", RandomForestClassifier(n_estimators=300, n_jobs=-1,
                                                                   random_state=SEED))]),
                          {"clf__max_features": ["sqrt", 0.05], "clf__min_samples_leaf": [1, 3]}),
        # Full TF-IDF input (not compressed): an earlier version used a 300-dim SVD summary,
        # which lost information (96.3% vs 97.7% validation) and made a 116 MB file.
        "mlp": (Pipeline([("words", words()),
                          ("clf", MLPClassifier(hidden_layer_sizes=(64,), early_stopping=True,
                                                max_iter=200, random_state=SEED))]),
                {}),
    }


def main():
    MODELS.mkdir(exist_ok=True)
    REPORTS.mkdir(exist_ok=True)
    train, val = pd.read_csv(DATA / "train.csv"), pd.read_csv(DATA / "val.csv")
    rows, best_params = [], {}
    for name, (pipe, grid) in candidates().items():
        start = time.time()
        search = GridSearchCV(pipe, grid or [{}], cv=GroupKFold(5), scoring="f1", n_jobs=1)
        search.fit(train["text"], train["label"], groups=train["title"])
        model = search.best_estimator_
        joblib.dump(model, MODELS / f"{name}.joblib", compress=3)
        prob = model.predict_proba(val["text"])[:, 1]
        pred = (prob >= 0.5).astype(int)
        rows.append({"model": name, "cv_f1": round(search.best_score_, 4),
                     "val_accuracy": round(accuracy_score(val["label"], pred), 4),
                     "val_f1": round(f1_score(val["label"], pred, zero_division=0), 4),
                     "val_auc": round(roc_auc_score(val["label"], prob), 4),
                     "seconds": round(time.time() - start)})
        best_params[name] = {k: str(v) for k, v in search.best_params_.items()}
        print(rows[-1], best_params[name], flush=True)
    pd.DataFrame(rows).to_csv(REPORTS / "val_results.csv", index=False)
    (REPORTS / "best_params.json").write_text(json.dumps(best_params, indent=2))


if __name__ == "__main__":
    main()
