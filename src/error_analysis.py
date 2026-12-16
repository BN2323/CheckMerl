"""Error analysis for the v1 app model (Version B, logreg_words_only; run before Experiment 2).

    python -m src.error_analysis

Looks at the texts the model gets wrong and why:
1. Cohere: does the "Abstract:" label matter? Are its texts different?
2. Accuracy by text length.
3. Examples of false positives (human flagged as AI) and false negatives (AI missed),
   with the words that pushed the decision.
Output: reports/errors_examples.csv and a printed summary.
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA, REPORTS = ROOT / "data" / "processed", ROOT / "reports"
NAME = "logreg_words_only"
model = joblib.load(ROOT / "models" / f"{NAME}.joblib")
vec, clf = model[0], model[-1]
words = vec.get_feature_names_out()


def reasons(text, k=5):
    impact = vec.transform([text]).toarray()[0] * clf.coef_[0]
    order = np.argsort(impact)
    return ([words[i] for i in order[::-1][:k] if impact[i] > 0],
            [words[i] for i in order[:k] if impact[i] < 0])


def main():
    unseen = pd.concat([pd.read_csv(DATA / "unseen.csv"), pd.read_csv(DATA / "unseen2.csv")], ignore_index=True)
    test = pd.read_csv(DATA / "test.csv").assign(model=lambda d: d.label.map({0: "human", 1: "chatgpt"}))
    for d in (unseen, test):
        d["prob_ai"] = model.predict_proba(d.text)[:, 1]
        d["pred"] = (d.prob_ai >= 0.5).astype(int)
        d["words"] = d.text.str.split().str.len()

    print(f"Model: {NAME}\n\n1. Cohere")
    c = unseen[unseen.model == "cohere-chat"].copy()
    c["has_label"] = c.text.str.match(r"(?i)\s*(title|abstract)\s*:")
    print(f"   Texts starting with 'Abstract:' or 'Title:': {c.has_label.mean():.0%} "
          f"(human texts: {unseen[unseen.model == 'human'].text.str.match(r'(?i)\s*(title|abstract)\s*:').mean():.0%})")
    print("   Caught, with label vs without:",
          c.groupby("has_label").pred.mean().round(3).to_dict())
    stripped = c.text.str.replace(r"(?i)^\s*(title|abstract)\s*:\s*", "", regex=True)
    print(f"   Caught after removing the label: {(model.predict_proba(stripped)[:, 1] >= .5).mean():.3f}")
    print("   Average words by source:", unseen.groupby("model").words.mean().round(0).to_dict())
    print("   Average P(AI) by source:", unseen.groupby("model").prob_ai.mean().round(2).to_dict())
    ai_markers = ["our", "this paper", "this study", "findings", "results", "implications", "provide"]
    rate = lambda s: {w: round(s.str.lower().str.contains(rf"\b{w}\b").mean(), 2) for w in ai_markers}
    print("   Share of texts using strong 'AI words':")
    for src in ["chatgpt", "cohere-chat", "human"]:
        print(f"     {src:12}", rate(unseen[unseen.model == src].text))

    print("\n2. Accuracy by length (all unseen texts)")
    bins = pd.cut(unseen.words, [0, 100, 150, 200, 300, 1000], labels=["<100", "100-150", "150-200", "200-300", "300+"])
    print(unseen.assign(ok=unseen.pred == unseen.label).groupby(bins, observed=True).agg(
        texts=("ok", "size"), accuracy=("ok", "mean")).round(3).to_string())

    print("\n3. Errors")
    rows = []
    for kind, d, mask in [("false positive (human flagged)", unseen, (unseen.label == 0) & (unseen.pred == 1)),
                          ("false positive (human flagged, test)", test, (test.label == 0) & (test.pred == 1)),
                          ("false negative (Cohere missed)", unseen, (unseen.model == "cohere-chat") & (unseen.pred == 0)),
                          ("false negative (ChatGPT missed, test)", test, (test.label == 1) & (test.pred == 0))]:
        errs = d[mask].sort_values("prob_ai", ascending=kind.startswith("false neg"))
        print(f"   {kind}: {len(errs)}")
        for _, r in errs.head(3).iterrows():
            ai, hu = reasons(r.text)
            rows.append({"kind": kind, "source": r.model, "prob_ai": round(r.prob_ai, 3), "words": r.words,
                         "pushed_ai": ", ".join(ai), "pushed_human": ", ".join(hu), "text": r.text})
            print(f"     P(AI)={r.prob_ai:.2f} | AI words: {', '.join(ai)} | human words: {', '.join(hu)}\n"
                  f"       \"{r.text[:230]}...\"")
    pd.DataFrame(rows).to_csv(REPORTS / "errors_examples.csv", index=False)


if __name__ == "__main__":
    main()
