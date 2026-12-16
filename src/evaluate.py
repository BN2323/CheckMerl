"""Stage 6: evaluate saved models (owner: Tha Bunnaroth).

    python -m src.evaluate            # validation set: use while developing
    python -m src.evaluate --final    # test + unseen sets: run ONCE, after models are frozen

Reports accuracy, precision, recall, F1, ROC-AUC and Brier score, with 95%
bootstrap confidence intervals; McNemar's test against the chosen model;
confusion matrices; calibration curves; and, for unseen data, the detection
rate per AI model. Validation mode also picks a "strict" threshold per model
that wrongly flags at most 1% of human validation texts.
"""
import argparse
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.calibration import calibration_curve
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, brier_score_loss,
                             f1_score, precision_score, recall_score, roc_auc_score)

ROOT = Path(__file__).resolve().parents[1]
DATA, MODELS, REPORTS = ROOT / "data" / "processed", ROOT / "models", ROOT / "reports"
FIGS = REPORTS / "figures"
PROPOSAL_MODELS = ["logreg", "naive_bayes", "random_forest"]
MAX_HUMAN_FLAG_RATE = 0.01
rng = np.random.default_rng(42)


def metrics(y, prob, threshold=0.5):
    pred = (prob >= threshold).astype(int)
    return {"accuracy": accuracy_score(y, pred),
            "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred, zero_division=0),
            "f1": f1_score(y, pred, zero_division=0),
            "auc": roc_auc_score(y, prob) if len(set(y)) > 1 else np.nan,
            "brier": brier_score_loss(y, prob),
            "human_flagged": pred[y == 0].mean()}


def bootstrap_ci(y, prob, groups, n=1000):
    """95% CI for accuracy and F1, resampling whole titles (pairs stay together)."""
    index = pd.Series(np.arange(len(y))).groupby(np.asarray(groups)).apply(list).tolist()
    acc, f1 = [], []
    for _ in range(n):
        rows = np.concatenate([index[i] for i in rng.integers(0, len(index), len(index))])
        pred = (prob[rows] >= 0.5).astype(int)
        acc.append(accuracy_score(y[rows], pred))
        f1.append(f1_score(y[rows], pred, zero_division=0))
    q = lambda v: f"{np.percentile(v, 2.5):.3f}-{np.percentile(v, 97.5):.3f}"
    return q(acc), q(f1)


def mcnemar_p(y, pred_a, pred_b):
    """Exact McNemar test: do two models make significantly different errors?"""
    a_only = int(((pred_a == y) & (pred_b != y)).sum())
    b_only = int(((pred_a != y) & (pred_b == y)).sum())
    return 1.0 if a_only + b_only == 0 else binomtest(a_only, a_only + b_only, 0.5).pvalue


def strict_threshold(y, prob):
    """Lowest threshold that flags at most MAX_HUMAN_FLAG_RATE of human texts."""
    return float(np.quantile(prob[y == 0], 1 - MAX_HUMAN_FLAG_RATE)) + 1e-9


def chosen_model():
    """The best proposal model by validation F1, never by test results."""
    val = pd.read_csv(REPORTS / "val_results.csv").set_index("model")
    return val.loc[[m for m in PROPOSAL_MODELS if m in val.index], "val_f1"].idxmax()


def plot_confusions(y, probs, names, split):
    fig, axes = plt.subplots(1, len(names), figsize=(4.2 * len(names), 3.8))
    for ax, name in zip(np.atleast_1d(axes), names):
        ConfusionMatrixDisplay.from_predictions(
            y, (probs[name] >= 0.5).astype(int), display_labels=["Human", "AI"],
            cmap="Blues", colorbar=False, ax=ax)
        ax.set_title(name)
    fig.suptitle(f"Confusion matrices ({split})")
    fig.tight_layout()
    fig.savefig(FIGS / f"confusion_{split}.png", dpi=150)
    plt.close(fig)


def plot_calibration(y, probs, names, split):
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], "k--", label="Perfectly calibrated")
    for name in names:
        frac, mean = calibration_curve(y, probs[name], n_bins=10, strategy="quantile")
        ax.plot(mean, frac, marker="o", label=name)
    ax.set(xlabel="Predicted probability of AI", ylabel="Actual share of AI texts",
           title=f"Calibration ({split})")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGS / f"calibration_{split}.png", dpi=150)
    plt.close(fig)


def evaluate_split(split, models, thresholds, best):
    df = pd.read_csv(DATA / f"{split}.csv")
    y = df["label"].to_numpy()
    probs = {name: m.predict_proba(df["text"])[:, 1] for name, m in models.items()}
    rows = []
    for name, prob in probs.items():
        row = {"model": name, **{k: round(v, 4) for k, v in metrics(y, prob).items()}}
        row["accuracy_95ci"], row["f1_95ci"] = bootstrap_ci(y, prob, df["title"])
        if best in probs and name != best:
            row[f"mcnemar_p_vs_{best}"] = round(mcnemar_p(y, (probs[best] >= 0.5), (prob >= 0.5)), 4)
        if name in thresholds:
            strict = metrics(y, prob, thresholds[name])
            row["strict_recall"] = round(strict["recall"], 4)
            row["strict_human_flagged"] = round(strict["human_flagged"], 4)
        rows.append(row)
    table = pd.DataFrame(rows).sort_values("f1", ascending=False)
    table.to_csv(REPORTS / f"{split}_metrics.csv", index=False)
    print(f"\n=== {split} ===\n{table.to_string(index=False)}")

    shown = [m for m in PROPOSAL_MODELS if m in probs]
    plot_confusions(y, probs, shown, split)
    plot_calibration(y, probs, shown, split)

    if "model" in df:  # unseen set: how often each source is flagged as AI
        by_source = pd.DataFrame({name: (prob >= 0.5) for name, prob in probs.items()})
        by_source = by_source.groupby(df["model"].to_numpy()).mean().round(3).T
        by_source.to_csv(REPORTS / f"{split}_flag_rate_by_source.csv")
        print(f"\nShare flagged as AI, by source ({split}):\n{by_source.to_string()}")
    return probs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--final", action="store_true", help="evaluate on test and unseen sets")
    args = parser.parse_args()
    FIGS.mkdir(parents=True, exist_ok=True)
    models = {p.stem: joblib.load(p) for p in sorted(MODELS.glob("*.joblib"))}
    best = chosen_model()
    thresholds_file = REPORTS / "thresholds.json"

    if not args.final:
        probs = evaluate_split("val", models, {}, best)
        y = pd.read_csv(DATA / "val.csv")["label"].to_numpy()
        thresholds = {n: strict_threshold(y, p) for n, p in probs.items() if n != "dummy"}
        thresholds_file.write_text(json.dumps({"chosen_model": best, "strict": thresholds}, indent=2))
        print(f"\nChosen model (best validation F1): {best}. Strict thresholds saved.")
    else:
        thresholds = json.loads(thresholds_file.read_text())["strict"]
        for split in ["test", "unseen"]:
            evaluate_split(split, models, thresholds, best)


if __name__ == "__main__":
    main()
