"""Does the app's "share of AI text" estimate match reality?

    python -m src.eval_segments            # final check on TEST essays
    python -m src.eval_segments --tune     # choose chunk size on VALIDATION essays

Builds 200 mixed documents from TEST-split essays (human and ChatGPT paragraphs, never
used in training) with a known true share of AI words, runs the app's analyze() on each,
and compares the estimated share with the truth.
Output: reports/segment_eval.csv and a printed summary.
"""
import random
import re

import numpy as np
import pandas as pd

from backend import detector
from src.get_essays import RAW, remove_shortcuts

random.seed(42)


def paragraphs(text):
    return [p.strip() for p in re.split(r"\n+", remove_shortcuts(text)) if len(p.split()) >= 40]


def run(split, n_docs=200, verbose=True):
    random.seed(42)
    test_ids = set(pd.read_csv(detector.ROOT / "data" / "processed" / f"essays_{split}.csv")["essay_id"])
    raw = pd.read_csv(RAW)
    raw = raw[raw["essay_id"].isin(test_ids)]
    pools = {src: [p for t in raw[raw.source == src].text for p in paragraphs(t)] for src in ["human", "gpt"]}
    rows = []
    for i in range(n_docs):
        n = random.randint(4, 8)
        n_ai = random.randint(0, n)
        parts = [(p, 1) for p in random.sample(pools["gpt"], n_ai)] + \
                [(p, 0) for p in random.sample(pools["human"], n - n_ai)]
        random.shuffle(parts)
        words = [len(detector.clean(p).split()) for p, _ in parts]
        true_share = sum(w for w, (_, y) in zip(words, parts) if y) / sum(words)
        result = detector.analyze("\n\n".join(p for p, _ in parts))
        rows.append({"doc": i, "paragraphs": n, "true_share": true_share, "estimated_share": result["ai_share"],
                     "overall_prob": result["prob_ai"], "segments": len(result["segments"])})
    df = pd.DataFrame(rows)
    df["error"] = (df.estimated_share - df.true_share).abs()
    if not verbose:
        return df
    print({k: len(v) for k, v in pools.items()}, "paragraphs available")
    df.to_csv(detector.ROOT / "reports" / "segment_eval.csv", index=False)
    print(f"Mean absolute error of the AI share: {df.error.mean():.1%} (median {df.error.median():.1%})")
    print(f"Correlation estimated vs true: {np.corrcoef(df.true_share, df.estimated_share)[0, 1]:.3f}")
    print(f"Documents within 10 points: {(df.error <= .10).mean():.0%}; within 20 points: {(df.error <= .20).mean():.0%}")
    pure_h, pure_a = df[df.true_share == 0], df[df.true_share == 1]
    print(f"All-human documents: {len(pure_h)}, average estimated share {pure_h.estimated_share.mean():.1%}, "
          f"any text flagged in {(pure_h.estimated_share > 0).mean():.0%}")
    print(f"All-AI documents: {len(pure_a)}, average estimated share {pure_a.estimated_share.mean():.1%}")
    bins = pd.cut(df.true_share, [-.01, .2, .4, .6, .8, 1.0], labels=["0-20%", "20-40%", "40-60%", "60-80%", "80-100%"])
    print(df.groupby(bins, observed=True).agg(docs=("doc", "size"), true=("true_share", "mean"),
                                              estimated=("estimated_share", "mean"), error=("error", "mean")).round(3).to_string())


def tune():
    for size, cut in [(s, c) for s in [50, 80, 120] for c in [0.5, 0.7, 0.8]]:
        detector.CHUNK_MIN_WORDS, detector.SHARE_THRESHOLD = size, cut
        df = run("val", verbose=False)
        human = df[df.true_share == 0]
        print(f"chunk min {size:>3} words, AI if p>={cut}: mean error {df.error.mean():.3f}, within 20 points "
              f"{(df.error <= .2).mean():.0%}, all-human docs with text flagged {(human.estimated_share > 0).mean():.0%}")


if __name__ == "__main__":
    import sys
    tune() if "--tune" in sys.argv else run("test")
