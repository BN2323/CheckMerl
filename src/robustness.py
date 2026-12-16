"""Robustness to "humanizer"-style attacks, using RAID's attacked texts.

RAID (Dugan et al., 2024) applies 11 attacks to the same kinds of texts: paraphrasing,
synonym swaps, misspellings, invisible characters and others. These are what humanizer tools
do, so they test how easily our detector is fooled. Texts are research abstracts (our domain),
from ChatGPT and GPT-4, plus human abstracts with the same attacks (to check false flags).

Measures the app model (app/config.json) at the default 0.5 and at the strict threshold.
Run: python -m src.robustness   ->  reports/robustness_attacks.csv
"""
import json
from pathlib import Path

import joblib
import pandas as pd

from src.get_data import fetch, tidy
import urllib.parse

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "raid_attacks.csv"
# "misspelling" is also in RAID but has no abstracts, so it is not tested here.
ATTACKS = ["none", "paraphrase", "synonym", "homoglyph", "whitespace",
           "upper_lower", "zero_width_space", "insert_paragraphs", "article_deletion",
           "alternative_spelling", "number"]
SOURCES = ["chatgpt", "gpt4", "human"]
PER_CELL = 100


def rows(model, attack, n):
    query = urllib.parse.urlencode({
        "dataset": "liamdugan/raid", "config": "raid", "split": "train",
        "where": f"\"domain\"='abstracts' AND \"attack\"='{attack}' AND \"model\"='{model}'",
        "offset": 0, "length": n})
    page = json.loads(fetch("https://datasets-server.huggingface.co/filter?" + query))
    return pd.DataFrame([r["row"] for r in page["rows"]])


def main():
    if not RAW.exists():
        parts = [rows(m, a, PER_CELL) for m in SOURCES for a in ATTACKS]
        pd.concat(parts).to_csv(RAW, index=False)
    raw = pd.read_csv(RAW)
    raw = raw[raw.attack.isin(ATTACKS)]
    raw_counts = raw.groupby(["model", "attack"]).size()

    # Same cleaning as every other test set (ASCII, whitespace, >=50 words, no LaTeX/links),
    # applied per (source, attack): duplicates are only removed inside one group, because some
    # attacked texts become identical to the original after cleaning (that is the point to measure).
    df = pd.DataFrame({"text": raw["generation"], "model": raw["model"], "attack": raw["attack"]})
    df = pd.concat([tidy(g) for _, g in df.groupby(["model", "attack"])])

    config = json.loads((ROOT / "app" / "config.json").read_text())
    model = joblib.load(ROOT / "models" / f"{config['model']}.joblib")
    df["p"] = model.predict_proba(df["text"])[:, 1]

    out = []
    for attack in ATTACKS:
        row = {"attack": attack}
        for src in SOURCES:
            part = df[(df.attack == attack) & (df.model == src)]
            key = "humans_flagged" if src == "human" else f"{src}_caught"
            row[f"{key}_%"] = round(100 * (part.p >= 0.5).mean(), 1)
            row[f"{key}_strict_%"] = round(100 * (part.p >= config["strict_threshold"]).mean(), 1)
            row[f"n_{src}"] = f"{len(part)}/{raw_counts.get((src, attack), 0)}"
        out.append(row)
    res = pd.DataFrame(out)
    res.to_csv(ROOT / "reports" / "robustness_attacks.csv", index=False)
    pd.set_option("display.width", 200)
    print(res[["attack", "chatgpt_caught_%", "gpt4_caught_%", "humans_flagged_%",
               "chatgpt_caught_strict_%", "n_chatgpt", "n_gpt4", "n_human"]].to_string(index=False))


if __name__ == "__main__":
    main()
