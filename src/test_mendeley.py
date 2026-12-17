"""Test-only check of the live model (v2) on a 2025 dataset it never saw.

Dataset: "Human-Written, AI-Generated, and QuillBot-Paraphrased Academic Writing"
(DIU NLP & ML Research Lab, Mendeley Data j63md7vwm7 v2, CC BY 4.0).
Human abstracts (published before 2022), ChatGPT rewrites of them, and QuillBot paraphrases.
Download "Human vs AI vs Quilbot.xlsx" by hand (the site blocks scripts) into data/raw/mendeley_j63/.

No training, no tuning: this only measures v2 on new, newer-ChatGPT data.
Run: python -m src.test_mendeley   ->  reports/mendeley_test.csv
"""
import json
from pathlib import Path

import joblib
import pandas as pd

from src.get_data import tidy

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "mendeley_j63"


def main():
    xlsx = next(RAW.glob("*.xlsx"))
    raw = pd.read_excel(xlsx)
    raw.columns = [c.strip().lower() for c in raw.columns]
    print("file:", xlsx.name, "| rows:", len(raw), "| labels:", raw["label"].value_counts().to_dict())

    df = tidy(raw.rename(columns={"text": "text"})[["text", "label"]])
    df["source"] = df["label"].astype(str).str.strip().str.lower()
    print("after the same cleaning as our data:", df["source"].value_counts().to_dict())

    # Leakage check: are any of these texts already in our training/validation data?
    ours = set()
    for f in ["train", "val", "essays_train", "essays_val"]:
        ours |= set(pd.read_csv(ROOT / "data" / "processed" / f"{f}.csv")["text"])
    overlap = df["text"].isin(ours)
    print("texts already in our train/val data:", int(overlap.sum()))
    df = df[~overlap]

    config = json.loads((ROOT / "app" / "config.json").read_text())
    model = joblib.load(ROOT / "models" / f"{config['model']}.joblib")
    df["prob_ai"] = model.predict_proba(df["text"])[:, 1]

    rows = []
    for src, g in df.groupby("source"):
        rows.append({"source": src, "n": len(g),
                     "flagged_as_ai_%": round(100 * (g["prob_ai"] >= 0.5).mean(), 1),
                     "flagged_strict_%": round(100 * (g["prob_ai"] >= config["strict_threshold"]).mean(), 1),
                     "median_prob_ai": round(g["prob_ai"].median(), 3)})
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "reports" / "mendeley_test.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
