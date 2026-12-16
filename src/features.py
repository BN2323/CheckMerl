"""Stage 4: hand-crafted style features (owner: Try Bunheng).

TF-IDF captures WHICH words a text uses. These features capture HOW it is
written: sentence rhythm, word length, vocabulary richness and punctuation.
"""
import re

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

WORD = re.compile(r"[A-Za-z']+")
SENTENCE_END = re.compile(r"(?<=[.!?])\s+")

FEATURE_NAMES = [
    "n_words", "avg_word_len", "avg_sentence_len", "std_sentence_len",
    "root_ttr", "stopword_ratio", "long_word_ratio", "digit_ratio",
    "upper_ratio", "comma_rate", "semicolon_rate", "colon_rate",
    "paren_rate", "dash_rate", "quote_rate",
]


def style_vector(text):
    words = WORD.findall(text)
    n = max(len(words), 1)
    lengths = [len(WORD.findall(s)) for s in SENTENCE_END.split(text) if s.strip()] or [0]
    chars = max(len(text), 1)
    lower = [w.lower() for w in words]
    per_word = lambda ch: text.count(ch) / n  # punctuation per word
    return [
        len(words),
        np.mean([len(w) for w in words]) if words else 0.0,
        np.mean(lengths),
        np.std(lengths),               # human writers vary sentence length more
        len(set(lower)) / np.sqrt(n),  # vocabulary richness, less length-biased than plain TTR
        sum(w in ENGLISH_STOP_WORDS for w in lower) / n,
        sum(len(w) >= 9 for w in words) / n,
        sum(c.isdigit() for c in text) / chars,
        sum(c.isupper() for c in text) / chars,
        per_word(","), per_word(";"), per_word(":"),
        per_word("("), per_word("-"), per_word('"'),
    ]


class StyleFeatures(BaseEstimator, TransformerMixin):
    """scikit-learn transformer: list of texts -> (n_texts, 15) array."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return np.array([style_vector(t) for t in X], dtype=float)

    def get_feature_names_out(self, input_features=None):
        return np.array(FEATURE_NAMES)
