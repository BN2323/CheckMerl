"""Stages 1-2: download, clean and split the data.   Run: python src/get_data.py

Output (data/processed):
  train.csv / val.csv / test.csv  columns: text, label, title   (0 = human, 1 = AI)
  unseen.csv                      RAID abstracts from other AI models: text, label, title, model
Never train or tune on test.csv or unseen.csv.
"""
import json
import re
import time
import unicodedata
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
RAW, OUT = ROOT / "data" / "raw", ROOT / "data" / "processed"
SEED = 42
MIN_WORDS = 50
MAIN_URL = ("https://huggingface.co/datasets/NicolaiSivesind/ChatGPT-Research-Abstracts"
            "/resolve/main/research_abstracts-final.csv")
RAID_MODELS = ["chatgpt", "gpt4", "llama-chat", "mistral-chat", "cohere-chat"]


def fetch(url, tries=6):
    for i in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                return r.read()
        except Exception as e:
            if i == tries - 1:
                raise
            print(f"  retrying after: {e}")
            time.sleep(5 * (i + 1))


PUNCT = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
                       "\u2013": "-", "\u2014": "-", "\u2026": "..."})


def clean(text):
    """Remove file-format differences, keep writing style (case, punctuation).
    In the raw data only AI texts have non-ASCII characters and only RAID has
    hard line breaks, so leaving those in would let a model cheat."""
    text = unicodedata.normalize("NFKD", str(text).translate(PUNCT))
    text = text.encode("ascii", "ignore").decode()
    return re.sub(r"\s+", " ", text).strip()


def raid_rows(model, n):
    rows = []
    for offset in range(0, n, 100):
        query = urllib.parse.urlencode({
            "dataset": "liamdugan/raid", "config": "raid", "split": "train",
            "where": f"\"domain\"='abstracts' AND \"attack\"='none' AND \"model\"='{model}'",
            "offset": offset, "length": min(100, n - offset)})
        page = json.loads(fetch("https://datasets-server.huggingface.co/filter?" + query))
        rows += [r["row"] for r in page["rows"]]
    return pd.DataFrame(rows)


def tidy(df):
    df = df.dropna(subset=["text"]).copy()
    df["text"] = df["text"].map(clean)
    df = df[df["text"].str.split().str.len() >= MIN_WORDS]
    # LaTeX and links are mostly in human texts (43% vs 7% in the raw file): a giveaway.
    df = df[~df["text"].str.contains(r"[$\\]|https?:", regex=True)]
    return df.drop_duplicates("text")

def main():
    RAW.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)

    main_csv = RAW / "research_abstracts.csv"
    if not main_csv.exists():
        main_csv.write_bytes(fetch(MAIN_URL))
    raw = pd.read_csv(main_csv)
    df = tidy(pd.concat([
        pd.DataFrame({"text": raw["real_abstract"], "label": 0, "title": raw["title"]}),
        pd.DataFrame({"text": raw["generated_abstract"], "label": 1, "title": raw["title"]}),
    ]))
    df["title"] = df["title"].map(clean)
    # Keep only titles that still have exactly one human and one AI version.
    per_title = df.groupby("title")["label"]
    df = df[(per_title.transform("size") == 2) & (per_title.transform("nunique") == 2)]

    raid_csv = RAW / "raid_abstracts.csv"
    if not raid_csv.exists():
        parts = [raid_rows("human", 500)] + [raid_rows(m, 100) for m in RAID_MODELS]
        pd.concat(parts).to_csv(raid_csv, index=False)
    raid = pd.read_csv(raid_csv)
    unseen = tidy(pd.DataFrame({
        "text": raid["generation"], "label": (raid["model"] != "human").astype(int),
        "title": raid["title"].map(clean), "model": raid["model"]}))
    unseen = unseen[~unseen["title"].str.lower().isin(set(df["title"].str.lower()))]

    # Split by TITLE (70/15/15): each title has a human and an AI version, and
    # both must land in the same split or topic words leak into the test set.
    titles = sorted(df["title"].unique())
    train_t, rest = train_test_split(titles, test_size=0.30, random_state=SEED)
    val_t, test_t = train_test_split(rest, test_size=0.50, random_state=SEED)
    for name, keep in [("train", train_t), ("val", val_t), ("test", test_t)]:
        part = df[df["title"].isin(keep)].sample(frac=1, random_state=SEED)
        part.to_csv(OUT / f"{name}.csv", index=False)
        print(name, part["label"].value_counts().sort_index().to_dict())
    unseen.to_csv(OUT / "unseen.csv", index=False)
    print("unseen", unseen["model"].value_counts().to_dict())


if __name__ == "__main__":
    main()
