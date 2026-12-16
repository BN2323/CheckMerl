"""Detection logic used by the API: chunking, scoring and explanations.

The model is the one chosen in app/config.json (v2_logreg: abstracts + essays).
Text goes through the same clean() used in training, otherwise the model would
see differently formatted input than it learned from.
"""
import json
import re
import sys
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # the saved pipeline needs src.features to load
from src.get_data import clean, count_homoglyphs  # noqa: E402

CHUNK_MIN_WORDS = 120   # tuned on validation essays (src/eval_segments.py --tune): no all-human doc flagged
CHUNK_MAX_WORDS = 300
MIN_TOTAL_WORDS = 50
HOMOGLYPH_WARN = 5  # a few Greek letters can be maths; many look-alikes means a trick    # same minimum as the training data
MAX_CHARS = 60_000      # about 10,000 words
SHARE_THRESHOLD = 0.5   # a chunk counts towards the AI share at or above this probability
BANDS = [(0.7, "likely_ai"), (0.3, "uncertain"), (0.0, "likely_human")]

# Style features: (description when the value is high, when it is low), z-scored by the model.
STYLE_TEXT = {
    "n_words": ("long text", "short text"),
    "avg_word_len": ("long words", "short words"),
    "avg_sentence_len": ("long sentences", "short sentences"),
    "std_sentence_len": ("varied sentence lengths", "uniform sentence lengths"),
    "root_ttr": ("rich vocabulary", "repetitive vocabulary"),
    "stopword_ratio": ("many function words", "few function words"),
    "long_word_ratio": ("many long words", "few long words"),
    "digit_ratio": ("many numbers", "few numbers"),
    "upper_ratio": ("many capital letters", "few capital letters"),
    "comma_rate": ("many commas", "few commas"),
    "semicolon_rate": ("many semicolons", "few semicolons"),
    "colon_rate": ("many colons", "few colons"),
    "paren_rate": ("many parentheses", "few parentheses"),
    "dash_rate": ("many dashes", "few dashes"),
    "quote_rate": ("many quotation marks", "few quotation marks"),
}
SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


@lru_cache(maxsize=1)
def load():
    config = json.loads((ROOT / "app" / "config.json").read_text())
    model = joblib.load(ROOT / "models" / f"{config['model']}.joblib")
    features = model[:-1]
    names = [n.split("__", 1)[-1] for n in features.get_feature_names_out()]
    return config, model, features, np.array(names), model[-1].coef_[0]


def band(prob):
    return next(name for limit, name in BANDS if prob >= limit)


def word_count(text):
    return len(text.split())


def split_chunks(raw):
    """Paragraphs, merged until each has >= CHUNK_MIN_WORDS; very long ones split by sentence."""
    paragraphs = [clean(p) for p in re.split(r"\n+", raw)]
    pieces = []
    for p in filter(None, paragraphs):
        if word_count(p) <= CHUNK_MAX_WORDS:
            pieces.append(p)
            continue
        current = ""
        for sentence in SENTENCE_END.split(p):
            current = f"{current} {sentence}".strip()
            if word_count(current) >= CHUNK_MAX_WORDS * 2 // 3:
                pieces.append(current)
                current = ""
        if current:
            pieces.append(current)
    chunks = []
    for piece in pieces:
        if chunks and word_count(chunks[-1]) < CHUNK_MIN_WORDS:
            chunks[-1] = f"{chunks[-1]} {piece}"
        else:
            chunks.append(piece)
    if len(chunks) > 1 and word_count(chunks[-1]) < CHUNK_MIN_WORDS:
        last = chunks.pop()  # pop first, then merge into the new last chunk
        chunks[-1] = f"{chunks[-1]} {last}"
    return chunks


def explain(text, k=6):
    """Signals that pushed the decision: impact = feature value x learned weight."""
    _, _, features, names, coef = load()
    values = features.transform([text])
    values = values.toarray()[0] if hasattr(values, "toarray") else np.asarray(values)[0]
    impact = values * coef
    label = lambda i: (STYLE_TEXT[names[i]][0 if values[i] > 0 else 1]
                       if names[i] in STYLE_TEXT else f'"{names[i]}"')
    order = np.argsort(impact)
    return {"towards_ai": [label(i) for i in order[::-1][:k] if impact[i] > 0],
            "towards_human": [label(i) for i in order[:k] if impact[i] < 0]}


def analyze(raw):
    config, model, *_ = load()
    text = clean(raw)
    n_words = word_count(text)
    warnings = []
    if n_words < MIN_TOTAL_WORDS:
        warnings.append(f"Only {n_words} words. Results under {MIN_TOTAL_WORDS} words are unreliable.")
    elif n_words < 150:
        warnings.append("Short text: results are less reliable under 150 words.")
    lookalikes = count_homoglyphs(raw)
    if lookalikes >= HOMOGLYPH_WARN:
        warnings.append(f"Contains {lookalikes} letters from other alphabets that look like English letters, "
                        "a known trick to fool AI detectors. They were read as English letters.")

    chunks = split_chunks(raw) or [text]
    probs = model.predict_proba([text] + chunks)[:, 1]
    overall, chunk_probs = float(probs[0]), probs[1:]
    segments = [{"text": c, "words": word_count(c), "prob_ai": round(float(p), 4), "band": band(p),
                 "signals": explain(c, k=4)} for c, p in zip(chunks, chunk_probs)]
    ai_words = sum(s["words"] for s in segments if s["prob_ai"] >= SHARE_THRESHOLD)
    return {
        "model": config["model"],
        "words": n_words,
        "prob_ai": round(overall, 4),
        "band": band(overall),
        "above_strict_threshold": overall >= config["strict_threshold"],
        "ai_share": round(ai_words / max(sum(s["words"] for s in segments), 1), 4),
        "signals": explain(text),
        "segments": segments,
        "warnings": warnings,
    }
