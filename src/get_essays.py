"""Experiment 2 data: student essays (Ghostbuster; proposal reference [2]).

    python -m src.get_essays

Human essay i and ChatGPT essay i answer the same prompt, so we split by essay_id
(70/15/15), the same idea as splitting abstracts by title. Claude essays are never used for
training; we keep those whose id is in the test split as an unseen-AI test.

Shortcuts removed (found by checking the raw files):
- Citations like "(Smith, 2020)": in 56.5% of human essays but 0.4% of ChatGPT essays.
- Section headers like "Introduction:": in 12.6% of ChatGPT essays, 0% of human essays.
We remove these from the text instead of dropping essays, which would lose most human data.
Output: data/processed/essays_{train,val,test}.csv, essays_claude_test.csv
"""
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.get_data import MIN_WORDS, SEED, clean, fetch

ROOT = Path(__file__).resolve().parents[1]
RAW, OUT = ROOT / "data" / "raw" / "ghostbuster_essays.csv", ROOT / "data" / "processed"
BASE = "https://raw.githubusercontent.com/vivek3141/ghostbuster-data/master/essay"
CITATION = re.compile(r"\s*\([^()]*\b(1[89]|20)\d\d[a-z]?\b[^()]*\)")
HEADER = re.compile(r"(?im)^\s*(introduction|conclusion|title|body|essay)\s*:\s*")


def remove_shortcuts(text):
    return CITATION.sub("", HEADER.sub("", str(text)))


def main():
    if not RAW.exists():
        jobs = [(s, i) for s in ["human", "gpt", "claude"] for i in range(1, 1001)]
        with ThreadPoolExecutor(24) as pool:
            texts = list(pool.map(lambda j: fetch(f"{BASE}/{j[0]}/{j[1]}.txt").decode("utf8", "ignore"), jobs))
        pd.DataFrame({"source": [s for s, _ in jobs], "essay_id": [i for _, i in jobs],
                      "text": texts}).to_csv(RAW, index=False)
    df = pd.read_csv(RAW)
    df["text"] = df["text"].map(remove_shortcuts).map(clean)
    df = df[df["text"].str.split().str.len() >= MIN_WORDS].drop_duplicates("text")
    df["label"] = (df["source"] != "human").astype(int)
    df["title"] = "essay_" + df["essay_id"].astype(str)  # group key, like a paper title

    ids = sorted(df["essay_id"].unique())
    train_i, rest = train_test_split(ids, test_size=0.30, random_state=SEED)
    val_i, test_i = train_test_split(rest, test_size=0.50, random_state=SEED)
    seen = df[df["source"] != "claude"]
    for name, keep in [("train", train_i), ("val", val_i), ("test", test_i)]:
        part = seen[seen["essay_id"].isin(keep)].sample(frac=1, random_state=SEED)
        part.to_csv(OUT / f"essays_{name}.csv", index=False)
        print(f"essays_{name}", part["source"].value_counts().to_dict())
    claude = df[(df["source"] == "claude") & df["essay_id"].isin(test_i)]
    claude.to_csv(OUT / "essays_claude_test.csv", index=False)
    print("essays_claude_test", len(claude))


if __name__ == "__main__":
    main()
