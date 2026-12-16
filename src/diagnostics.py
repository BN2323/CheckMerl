"""Overfitting check and learning curves (course topic: W5 Training and Evaluation).

    python -m src.diagnostics

1. Overfitting: training vs validation accuracy for every saved model.
   A large gap means the model memorised training data instead of learning general patterns.
2. Learning curves: train on growing shares of the training data (grouped 5-fold CV) and
   plot training vs validation accuracy. Shows whether more data would still help.
3. Do the style features help? McNemar's test on validation: logreg (words + style) vs
   logreg_words_only.
Output: reports/overfitting.csv, reports/figures/learning_curves.png, printed summary.
"""
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import accuracy_score
from sklearn.model_selection import GroupKFold, learning_curve

from src.evaluate import mcnemar_p

ROOT = Path(__file__).resolve().parents[1]
DATA, MODELS, REPORTS = ROOT / "data" / "processed", ROOT / "models", ROOT / "reports"
CURVE_MODELS = ["logreg", "naive_bayes", "random_forest"]


def main():
    train, val = pd.read_csv(DATA / "train.csv"), pd.read_csv(DATA / "val.csv")
    models = {p.stem: joblib.load(p) for p in sorted(MODELS.glob("*.joblib"))}

    rows = []
    for name, m in models.items():
        tr = accuracy_score(train["label"], m.predict(train["text"]))
        va = accuracy_score(val["label"], m.predict(val["text"]))
        rows.append({"model": name, "train_accuracy": round(tr, 4),
                     "val_accuracy": round(va, 4), "gap": round(tr - va, 4)})
    gaps = pd.DataFrame(rows)
    gaps.to_csv(REPORTS / "overfitting.csv", index=False)
    print("Overfitting check (train vs validation accuracy):\n" + gaps.to_string(index=False))

    y = val["label"].to_numpy()
    p = mcnemar_p(y, models["logreg"].predict(val["text"]), models["logreg_words_only"].predict(val["text"]))
    print(f"\nDo style features help? McNemar p-value, logreg vs words-only on validation: {p:.4f}")

    fig, axes = plt.subplots(1, len(CURVE_MODELS), figsize=(5 * len(CURVE_MODELS), 4), sharey=True)
    for ax, name in zip(axes, CURVE_MODELS):
        sizes, tr_scores, va_scores = learning_curve(
            clone(models[name]), train["text"], train["label"], groups=train["title"],
            cv=GroupKFold(5), train_sizes=np.linspace(0.1, 1.0, 6), scoring="accuracy", n_jobs=1)
        for scores, label in [(tr_scores, "Training"), (va_scores, "Validation (CV)")]:
            ax.plot(sizes, scores.mean(1), marker="o", label=label)
            ax.fill_between(sizes, scores.mean(1) - scores.std(1), scores.mean(1) + scores.std(1), alpha=.2)
        ax.set(title=name, xlabel="Training texts")
        print(f"\nLearning curve {name}: sizes {list(sizes)}\n  train {np.round(tr_scores.mean(1), 4).tolist()}"
              f"\n  valid {np.round(va_scores.mean(1), 4).tolist()}", flush=True)
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    fig.suptitle("Learning curves: training vs validation accuracy")
    fig.tight_layout()
    fig.savefig(REPORTS / "figures" / "learning_curves.png", dpi=150)


if __name__ == "__main__":
    main()
