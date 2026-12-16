"""Out-of-domain test: student essays instead of research abstracts.

    python -m src.essay_test

Data: Ghostbuster (Verma et al., 2024; reference [2] in the proposal),
https://github.com/vivek3141/ghostbuster-data : student essays written by humans,
by ChatGPT ("gpt") and by Claude. We take the first 300 of each. Never used for training.
Output: data/processed/essays.csv, reports/essay_metrics.csv, printed summary.
"""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.get_data import MIN_WORDS, clean, fetch

ROOT = Path(__file__).resolve().parents[1]
BASE = "https://raw.githubusercontent.com/vivek3141/ghostbuster-data/master/essay"
SOURCES, N = {"human": 0, "gpt": 1, "claude": 1}, 300
MODELS = ["logreg", "logreg_words_only", "naive_bayes", "random_forest", "mlp"]


def download():
    out = ROOT / "data" / "processed" / "essays.csv"
    if out.exists():
        return pd.read_csv(out)
    jobs = [(src, i) for src in SOURCES for i in range(1, N + 1)]
    with ThreadPoolExecutor(16) as pool:
        texts = list(pool.map(lambda j: fetch(f"{BASE}/{j[0]}/{j[1]}.txt").decode("utf8", "ignore"), jobs))
    df = pd.DataFrame({"source": [s for s, _ in jobs], "essay_id": [i for _, i in jobs], "text": texts})
    df["text"] = df["text"].map(clean)
    df["label"] = df["source"].map(SOURCES)
    df = df[df["text"].str.split().str.len() >= MIN_WORDS]
    df.to_csv(out, index=False)
    return df


def main():
    df = download()
    print("Essays:", df["source"].value_counts().to_dict(),
          "| average words:", df.groupby("source")["text"].apply(lambda s: s.str.split().str.len().mean()).round(0).to_dict())
    strict = json.loads((ROOT / "reports" / "thresholds.json").read_text())["strict"]
    y = df["label"].to_numpy()
    rows = []
    for name in MODELS:
        p = joblib.load(ROOT / "models" / f"{name}.joblib").predict_proba(df["text"])[:, 1]
        for mode, t in [("0.5", 0.5), ("strict", strict[name])]:
            pred = p >= t
            row = {"model": name, "threshold": mode, "accuracy": (pred == y).mean(),
                   "humans_flagged": pred[y == 0].mean()}
            row.update({f"caught_{s}": pred[(df["source"] == s).to_numpy()].mean() for s in ["gpt", "claude"]})
            rows.append(row)
    table = pd.DataFrame(rows).round(3)
    table.to_csv(ROOT / "reports" / "essay_metrics.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
