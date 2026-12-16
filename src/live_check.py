"""Check the hosted API gives the same answers as the local model, and how fast it is.

Sends test-split texts (never used in training) to the live backend and to the local detector.
Run: python -m src.live_check [API_URL]   ->  reports/live_check.csv
"""
import json
import sys
import time
import urllib.request
from pathlib import Path

import pandas as pd

from backend import detector

ROOT = Path(__file__).resolve().parent.parent
API = (sys.argv[1] if len(sys.argv) > 1 else "https://checkmerl.onrender.com").rstrip("/")
N = 20  # per group: human/AI x abstracts/essays = 80 texts


def live(text):
    req = urllib.request.Request(f"{API}/api/analyze", data=json.dumps({"text": text}).encode(),
                                 headers={"Content-Type": "application/json"})
    start = time.perf_counter()
    with urllib.request.urlopen(req, timeout=120) as r:
        body = json.load(r)
    return body, time.perf_counter() - start


def main():
    texts = []
    for name, path in [("abstract", "test.csv"), ("essay", "essays_test.csv")]:
        d = pd.read_csv(ROOT / "data" / "processed" / path)
        for label in (0, 1):
            for t in d[d.label == label].text.head(N):
                texts.append((name, label, t))

    rows = []
    for kind, label, text in texts:
        remote, seconds = live(text)
        local = detector.analyze(text)
        rows.append({"kind": kind, "label": label, "words": local["words"],
                     "live_prob": remote["prob_ai"], "local_prob": local["prob_ai"],
                     "live_share": remote["ai_share"], "local_share": local["ai_share"],
                     "seconds": round(seconds, 3)})
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "reports" / "live_check.csv", index=False)

    diff = (df.live_prob - df.local_prob).abs().max()
    same_share = (df.live_share == df.local_share).mean()
    acc = ((df.live_prob >= 0.5) == (df.label == 1)).mean()
    print(f"texts sent: {len(df)}  |  max |live - local| P(AI): {diff:.6f}  |  same AI share: {same_share:.0%}")
    print(f"live accuracy on these texts: {acc:.1%}")
    print(f"response time: median {df.seconds.median():.2f}s, 90th pct {df.seconds.quantile(.9):.2f}s, "
          f"max {df.seconds.max():.2f}s (includes network time to {API})")


if __name__ == "__main__":
    main()
