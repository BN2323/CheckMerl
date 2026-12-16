"""Experiment 4 data: text from 2025-26 AI models (coai) + a 2026 test set (VeriGuard).

    python -m src.get_coai_v4

coai/ai-text-detection-training (Hugging Face, no licence stated; cited, not redistributed):
arXiv abstracts (human) each followed by an AI REWRITE of it by Claude Haiku 4.5, Gemini 3 Flash,
GPT-5-nano or gpt-oss-120b. Rows strictly alternate human, AI, so row // 2 is a pair id; each
pair stays in one split (like the title split), because the two texts share their content.

Shortcuts found and removed before training (see REPORT_NOTES):
- U+2011/U+2010 hyphens: 24% of AI texts, 0% of human. Our ASCII cleaning would delete them and
  glue words ("fault-isolation" -> "faultisolation"): mapped to "-" first.
- Leaked prompt text at the start of some gpt-oss outputs ("hrase.This paper", ".This paper",
  "paraphrase...", "rewritten abstract") and markdown: whole pair dropped (human text too, to keep
  balance). Rule: AI text not starting with a capital letter, or with those words in its first 60
  characters, or with markdown.
- openai/gpt-oss-20b: 10 rows, all broken: dropped.
- Same tidy() as all other data (ASCII, >=50 words, no LaTeX/links).
- Pairs whose human text also appears in our main val/test abstracts are dropped (overlap check).

VeriGuard essays_2026 (CC-BY-SA-4.0): only its AI texts (2026 models) are used, as a test of
catch rate. Its human texts are a different genre (Victorian novels, biomedical methods), which
its authors warn makes detection look easier, so they are reported separately and not used to decide.

Outputs data/processed/coai4_{train,val,test}.csv, veriguard_test.csv
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd

from src.get_data import clean, tidy

ROOT = Path(__file__).resolve().parents[1]
RAW, OUT = ROOT / "data" / "raw", ROOT / "data" / "processed"
SEED = 42
TRAIN_PAIRS, VAL_PAIRS, TEST_PAIRS = 5000, 750, 1000
HYPHENS = str.maketrans({"‐": "-", "‑": "-", "‒": "-", "−": "-"})
LEAK = re.compile(r"paraphras|rewritten|^\s*(abstract|title)\s*:", re.I)  # case-insensitive words only
MARKDOWN = re.compile(r"(^|\s)#{1,3}\s|\*\*")


def leaked(text):
    t = str(text)
    starts_wrong = not t.lstrip()[:1].isupper()  # lowercase or "." start = leaked fragment ("hrase.This")
    return bool(starts_wrong or LEAK.search(t[:60]) or MARKDOWN.search(t))


def load_pairs(split):
    df = pd.read_parquet(RAW / f"coai_{split}.parquet").reset_index(drop=True)
    assert (df.label.values[0::2] == 0).all() and (df.label.values[1::2] == 1).all(), "pair order broken"
    df["pair"] = [f"coai_{split}_{i // 2}" for i in range(len(df))]
    ai = df[df.label == 1].set_index("pair")
    bad = set(ai[(ai.model == "openai/gpt-oss-20b") | ai.text.map(leaked)].index)
    print(f"coai {split}: {len(df) // 2} pairs, dropped {len(bad)} with leaked prompt/markdown/broken model")
    df = df[~df.pair.isin(bad)]
    out = pd.DataFrame({"text": df.text.map(lambda t: str(t).translate(HYPHENS)), "label": df.label,
                        "title": df.pair, "model": df.model})
    out = tidy(out)
    # keep only complete pairs after cleaning
    return out[out.groupby("title").label.transform("nunique") == 2]


def main():
    train_all, test_all = load_pairs("train"), load_pairs("test")

    # Drop pairs whose human abstract is also in our main val/test sets (same arXiv source).
    ours = pd.concat([pd.read_csv(OUT / f"{f}.csv") for f in ["val", "test"]]).text
    key = lambda s: s.map(lambda t: re.sub(r"\W+", "", clean(t).lower())[:120])
    seen = set(key(ours))
    for name, df in [("train", train_all), ("test", test_all)]:
        hit = set(df[(df.label == 0) & key(df.text).isin(seen)].title)
        print(f"overlap with our val/test abstracts ({name}): {len(hit)} pairs dropped")
        df.drop(df[df.title.isin(hit)].index, inplace=True)

    rng = np.random.default_rng(SEED)
    pairs = rng.permutation(sorted(train_all.title.unique()))
    train_p, val_p = set(pairs[:TRAIN_PAIRS]), set(pairs[TRAIN_PAIRS:TRAIN_PAIRS + VAL_PAIRS])
    test_p = set(rng.permutation(sorted(test_all.title.unique()))[:TEST_PAIRS])
    parts = {"train": train_all[train_all.title.isin(train_p)], "val": train_all[train_all.title.isin(val_p)],
             "test": test_all[test_all.title.isin(test_p)]}
    for name, df in parts.items():
        df.to_csv(OUT / f"coai4_{name}.csv", index=False)
        print(f"coai4_{name}: {len(df)} texts, {df.title.nunique()} pairs | AI by model: "
              f"{df[df.label == 1].model.value_counts().to_dict()}")
    assert not (set(parts["train"].title) & set(parts["val"].title))

    vg = pd.read_csv(RAW / "veriguard_essays_2026.csv")
    vg = pd.DataFrame({"text": vg.text, "label": vg.label, "title": "veriguard_" + vg.id.astype(str),
                       "model": np.where(vg.label == 1, vg.source, "human:" + vg.source)})
    vg = tidy(vg)
    vg.to_csv(OUT / "veriguard_test.csv", index=False)
    print(f"veriguard_test: {len(vg)} texts | {vg.model.value_counts().to_dict()}")


if __name__ == "__main__":
    main()
