"""Experiment 2: train on abstracts + student essays, compare with version 1.

    python -m src.train_v2

Same models and tuning as src/train.py (GridSearchCV, GroupKFold(5) grouped by title or essay
topic), trained on train.csv + essays_train.csv. Saves models/v2_<name>.joblib.
The app model is chosen on VALIDATION data (abstracts val + essays val), never on test.
Then every v1 and v2 model is scored on all test sets. Output: reports/v2_results.csv
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import GridSearchCV, GroupKFold

from src.train import candidates

ROOT = Path(__file__).resolve().parents[1]
DATA, MODELS, REPORTS = ROOT / "data" / "processed", ROOT / "models", ROOT / "reports"
NAMES = ["logreg", "logreg_words_only", "naive_bayes"]
MAX_HUMAN_FLAG_RATE = 0.01
read = lambda name: pd.read_csv(DATA / f"{name}.csv")


def summary(model, df):
    p = model.predict_proba(df["text"])[:, 1]
    y = df["label"].to_numpy()
    pred = p >= 0.5
    out = {"accuracy": accuracy_score(y, pred)}
    if (y == 0).any():
        out["humans_flagged"] = pred[y == 0].mean()
    if (y == 1).any():
        out["ai_caught"] = pred[y == 1].mean()
    return out, p


def main():
    train = pd.concat([read("train"), read("essays_train")], ignore_index=True)
    val = {"abstracts": read("val"), "essays": read("essays_val")}
    tests = {"abstracts_test": read("test"), "unseen_ai": read("unseen"), "fresh_unseen_ai": read("unseen2"),
             "essays_test": read("essays_test"), "essays_claude": read("essays_claude_test")}
    grids = candidates()
    params, strict = {}, {}
    for name in NAMES:
        pipe, grid = grids[name]
        search = GridSearchCV(pipe, grid or [{}], cv=GroupKFold(5), scoring="f1", n_jobs=1)
        search.fit(train["text"], train["label"], groups=train["title"])
        joblib.dump(search.best_estimator_, MODELS / f"v2_{name}.joblib", compress=3)
        params[name] = {k: str(v) for k, v in search.best_params_.items()}
        print(f"trained v2_{name} {params[name]} cv_f1={search.best_score_:.4f}", flush=True)

    rows = []
    for version in ["v1", "v2"]:
        for name in NAMES:
            model = joblib.load(MODELS / (f"{name}.joblib" if version == "v1" else f"v2_{name}.joblib"))
            row = {"version": version, "model": name}
            both_val = pd.concat(val.values(), ignore_index=True)
            stats, p = summary(model, both_val)
            row["val_accuracy"] = stats["accuracy"]
            for vname, vdf in val.items():
                row[f"val_{vname}_accuracy"] = summary(model, vdf)[0]["accuracy"]
            strict[f"{version}_{name}"] = float(np.quantile(p[both_val["label"] == 0], 1 - MAX_HUMAN_FLAG_RATE)) + 1e-9
            for tname, tdf in tests.items():
                for k, v in summary(model, tdf)[0].items():
                    row[f"{tname}_{k}"] = v
            rows.append(row)
    table = pd.DataFrame(rows).round(4)
    table.to_csv(REPORTS / "v2_results.csv", index=False)
    (REPORTS / "v2_thresholds.json").write_text(json.dumps({"params": params, "strict": strict}, indent=2))
    pd.set_option("display.width", 250)
    print(table.T.to_string())


if __name__ == "__main__":
    main()
