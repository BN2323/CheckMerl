"""Experiment 3 data: more AI models and humanizer-style attacks, from RAID abstracts.

    python -m src.get_raid_v3

Adds to training: ChatGPT, GPT-4, Llama-chat and Cohere-chat abstracts, each original +
paraphrased + synonym-swapped, and HUMAN abstracts with the same three versions (so that
"was paraphrased" cannot become a sign of AI).
Held out completely (test only): Mistral-chat, an AI model v3 never sees.

Leakage rules:
- Split by title: every version of one abstract (human, each model, each attack) goes to the
  same split, like the title split in src/get_data.py.
- Titles in our main val/test sets are forced into the v3 test split (there are none in practice).
- Mistral (held-out model) is kept only for TEST titles, so its topics are unseen too.
Decision (option B): the older RAID test sets (unseen, unseen2, robustness) share ~900 of the
1,766 RAID titles. Reserving them would halve the new training data, so for v3 they are retired
as test sets: v2 and v3 are instead compared on raid3_test, whose titles neither model trained on.
v2's earlier results on those sets stay valid as history.

Outputs data/processed/raid3_{train,val,test}.csv with text, label, title, model, attack.
"""
import json
import urllib.parse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.get_data import clean, fetch, tidy

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "raid_v3.csv"
OUT = ROOT / "data" / "processed"
TRAIN_MODELS = ["chatgpt", "gpt4", "llama-chat", "cohere-chat"]
HELD_OUT_MODEL = "mistral-chat"
ATTACKS = ["none", "paraphrase", "synonym"]
PER_AI_CELL = 450        # rows per (training model, attack)
PER_HELD_OUT_CELL = 300  # rows per (mistral, attack)
SEED = 42


def page(model, attack, offset, length=100):
    q = urllib.parse.urlencode({
        "dataset": "liamdugan/raid", "config": "raid", "split": "train",
        "where": f"\"domain\"='abstracts' AND \"attack\"='{attack}' AND \"model\"='{model}'",
        "offset": int(offset), "length": length})
    data = json.loads(fetch("https://datasets-server.huggingface.co/filter?" + q))
    return data["num_rows_total"], [r["row"] for r in data["rows"]]


def spread(model, attack, n):
    """n rows taken as pages spread evenly over all rows (rows are stored in a fixed order,
    so taking only the first n would cover few titles and one decoding setting)."""
    total, _ = page(model, attack, 0, 1)
    if n >= total:
        offsets = range(0, total, 100)
    else:
        offsets = np.linspace(0, total - 100, max(1, n // 100)).astype(int)
    rows = []
    for off in offsets:
        rows += page(model, attack, off)[1]
    print(f"  {model:13s} {attack:10s} {len(rows):5d} rows", flush=True)
    return rows


def download():
    rows = []
    for attack in ATTACKS:
        rows += spread("human", attack, 10_000)  # all human abstracts
        for m in TRAIN_MODELS:
            rows += spread(m, attack, PER_AI_CELL)
        rows += spread(HELD_OUT_MODEL, attack, PER_HELD_OUT_CELL)
    df = pd.DataFrame(rows)[["model", "attack", "title", "generation", "decoding", "repetition_penalty"]]
    df.to_csv(RAW, index=False)


def main():
    if not RAW.exists():
        download()
    raw = pd.read_csv(RAW)
    df = pd.DataFrame({"text": raw["generation"], "label": (raw["model"] != "human").astype(int),
                       "title": raw["title"].map(clean), "model": raw["model"], "attack": raw["attack"]})
    # Same cleaning as all other data, duplicates removed within each (model, attack) group.
    df = pd.concat([tidy(g) for _, g in df.groupby(["model", "attack"])], ignore_index=True)

    # Titles already used for evaluation must not be trained on.
    used = set()
    for f in ["val", "test"]:
        used |= set(pd.read_csv(OUT / f"{f}.csv")["title"].map(clean))

    titles = sorted(set(df["title"]) - used)
    train_t, rest = train_test_split(titles, test_size=0.30, random_state=SEED)
    val_t, test_t = train_test_split(rest, test_size=0.50, random_state=SEED)
    split = {t: "train" for t in train_t} | {t: "val" for t in val_t} | {t: "test" for t in test_t}
    df["split"] = df["title"].map(split).fillna("test")  # used titles -> test only
    # The held-out model is tested only on test titles; its other texts are dropped.
    df = df[(df["model"] != HELD_OUT_MODEL) | (df["split"] == "test")]

    for name in ["train", "val", "test"]:
        part = df[df.split == name].drop(columns="split")
        part.to_csv(OUT / f"raid3_{name}.csv", index=False)
        counts = part.groupby(["label", "attack"]).size().unstack(fill_value=0)
        print(f"\nraid3_{name}: {len(part)} texts, {part.title.nunique()} titles\n{counts}")
    assert not (set(df[df.split == "train"].title) & set(df[df.split != "train"].title))
    print("\nno title is in more than one split: OK")


if __name__ == "__main__":
    main()
