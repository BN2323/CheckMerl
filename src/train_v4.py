"""Experiment 4: add text from 2025-26 AI models (coai) to training, compare with v2 and v3.

    python -m src.train_v4

Training data = v2's (abstracts + essays) + coai4_train (5,000 pairs: arXiv abstract + its rewrite
by Claude Haiku 4.5, Gemini 3 Flash, GPT-5-nano or gpt-oss-120b). See src/get_coai_v4.py.
Same models, grids and GroupKFold(5) by title/pair as v1-v3, so only the data changes.
Saves models/v4_<name>.joblib; earlier model files are never touched.

Decision rule (fixed BEFORE looking at results): v4 replaces v2 in the app only if, on
VALIDATION, it (1) has higher accuracy on the combined validation set, (2) does not flag more
humans, and (3) loses at most 0.5 points on the old abstracts and essays validation sets
(the combined set includes RAID texts v2 never saw, so (3) guards against a hidden regression).
Test sets are scored once, for the report.
Outputs reports/v4_results.csv, reports/v4_thresholds.json
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, GroupKFold

from src.train import candidates
from src.train_v2 import MAX_HUMAN_FLAG_RATE, NAMES, summary

ROOT = Path(__file__).resolve().parents[1]
DATA, MODELS, REPORTS = ROOT / "data" / "processed", ROOT / "models", ROOT / "reports"
read = lambda name: pd.read_csv(DATA / f"{name}.csv")


def main():
    new_train, new_val, new_test = read("coai4_train"), read("coai4_val"), read("coai4_test")
    raid_test, vg = read("raid3_test"), read("veriguard_test")
    cols = ["text", "label", "title"]
    train = pd.concat([read("train")[cols], read("essays_train")[cols], new_train[cols]], ignore_index=True)
    print(f"training texts: {len(train)} (v2 had {len(read('train')) + len(read('essays_train'))}); "
          f"AI share {train.label.mean():.1%}", flush=True)

    val = {"abstracts": read("val"), "essays": read("essays_val"), "coai": new_val}
    held = raid_test[raid_test.model == "mistral-chat"]
    seen = raid_test[raid_test.model != "mistral-chat"]
    tests = {
        "abstracts_test": read("test"), "essays_test": read("essays_test"),
        "essays_claude": read("essays_claude_test"),
        # unseen/unseen2 are not used: v3 trained on their titles (option B in get_raid_v3.py)
        # 2025-26 models (coai test file, never trained on), per model, and its human texts
        **{f"coai_{m.split('/')[-1]}": new_test[new_test.model == m] for m in sorted(new_test[new_test.label == 1].model.unique())},
        "coai_human": new_test[new_test.label == 0],
        # VeriGuard 2026 AI texts (catch rate); its human texts are another genre, reported apart
        "veriguard_ai_2026": vg[vg.label == 1], "veriguard_human_other_genre": vg[vg.label == 0],
        # RAID test titles (neither v2 nor v4 trained on RAID): attacks
        **{f"raid_{a}_ai_seen_models": seen[(seen.attack == a) & (seen.label == 1)] for a in ["none", "paraphrase", "synonym"]},
        **{f"raid_{a}_mistral_heldout": held[held.attack == a] for a in ["none", "paraphrase", "synonym"]},
        **{f"raid_{a}_human": seen[(seen.attack == a) & (seen.label == 0)] for a in ["none", "paraphrase", "synonym"]},
    }

    grids = candidates()
    params = {}
    for name in NAMES:
        pipe, grid = grids[name]
        search = GridSearchCV(pipe, grid or [{}], cv=GroupKFold(5), scoring="f1", n_jobs=1)
        search.fit(train["text"], train["label"], groups=train["title"])
        joblib.dump(search.best_estimator_, MODELS / f"v4_{name}.joblib", compress=3)
        params[name] = {k: str(v) for k, v in search.best_params_.items()}
        print(f"trained v4_{name} {params[name]} cv_f1={search.best_score_:.4f}", flush=True)

    rows, strict = [], {}
    both_val = pd.concat([v[["text", "label"]] for v in val.values()], ignore_index=True)
    for version in ["v2", "v3", "v4"]:
        for name in NAMES:
            model = joblib.load(MODELS / f"{version}_{name}.joblib")
            row = {"version": version, "model": name}
            stats, p = summary(model, both_val)
            row["val_accuracy"] = stats["accuracy"]
            row["val_humans_flagged"] = stats["humans_flagged"]
            for vname, vdf in val.items():
                row[f"val_{vname}_accuracy"] = summary(model, vdf)[0]["accuracy"]
            strict[f"{version}_{name}"] = float(np.quantile(p[both_val["label"] == 0], 1 - MAX_HUMAN_FLAG_RATE)) + 1e-9
            for tname, tdf in tests.items():
                if len(tdf):
                    for k, v in summary(model, tdf)[0].items():
                        row[f"{tname}_{k}"] = v
            rows.append(row)
            print(f"scored {version}_{name}", flush=True)

    table = pd.DataFrame(rows).round(4)
    table.to_csv(REPORTS / "v4_results.csv", index=False)
    (REPORTS / "v4_thresholds.json").write_text(json.dumps({"params": params, "strict": strict}, indent=2))

    # Decision on validation only (rule fixed in the docstring).
    v2 = table[(table.version == "v2") & (table.model == "logreg")].iloc[0]
    best = table[table.version == "v4"].sort_values("val_accuracy", ascending=False).iloc[0]
    no_regression = all(best[f"val_{d}_accuracy"] >= v2[f"val_{d}_accuracy"] - 0.005 for d in ["abstracts", "essays"])
    wins = (best.val_accuracy > v2.val_accuracy and best.val_humans_flagged <= v2.val_humans_flagged
            and no_regression)
    print(f"\nvalidation: v2_logreg {v2.val_accuracy:.4f} (humans flagged {v2.val_humans_flagged:.4f}) | "
          f"best v4 = v4_{best.model} {best.val_accuracy:.4f} (humans flagged {best.val_humans_flagged:.4f})")
    print("DECISION:", f"v4_{best.model} replaces v2_logreg" if wins else "keep v2_logreg")
    pd.set_option("display.width", 250)
    print(table.set_index(["version", "model"]).T.to_string())


if __name__ == "__main__":
    main()
