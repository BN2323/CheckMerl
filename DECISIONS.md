# Decision log

Every important choice, why we made it, and what we rejected. Each member must be able to
explain all of these, not only their own. Use this for the report's method section and for Q&A.

## Data

**D1. Main dataset: ChatGPT-Research-Abstracts (10,000 arXiv titles, real abstract + ChatGPT abstract each).**
- Why: academic text, matching our problem; openly licensed; every title has one human and
  one AI version, so topic is held constant. The model must learn *writing style*, not subject.
- Rejected: collecting our own essays (no time to get enough labelled data); RAID as the main
  set (11.8 GB, mostly non-academic domains).
- Weakness to admit: only one AI model (ChatGPT) and only abstracts.

**D2. Unseen set: 844 abstracts from RAID, written by humans and five other AI models.**
- Why: the proposal promises a test on "an AI model or source not used during training".
  A detector that only recognises ChatGPT is much less useful.
- Note: a quick baseline scored this set once on Day 1. Nothing was tuned on it.

**D3. Removed texts containing LaTeX (`$`, `\`) or links, and converted text to plain ASCII.**
- Evidence (raw file, 10,000 pairs): LaTeX ($ or \) in 43.3% of human vs 7.0% of AI texts;
  non-ASCII characters (curly quotes, dashes) in 0.0% of human vs 6.4% of AI; links 1.1% vs 0%.
- Why: these are formatting artefacts of how the dataset was produced, not writing style.
  A model would learn "has a dollar sign = human", which fails on real student text.
- Cost: 10,000 to 5,469 titles, and math-heavy papers are under-represented. State this.

**D4. Kept case and punctuation; did not remove stop words or stem for style features.**
- Why: unlike topic classification, *how* someone writes is the signal. Stop-word use,
  punctuation and capitalisation are style. Removing them throws away evidence.

**D5. Removed texts under 50 words.**
- Why: very short texts carry too little evidence for a reliable decision. The app warns on
  short input for the same reason.

**D6. Split 70/15/15 by title, not by row.**
- Why: each title has a human and an AI abstract. With a random row split, the same topic
  appears in train and test, so the model can partly memorise topics and the test score is
  inflated. Grouping by title makes the test honest.
- Tested: on this data a random split scored the same (97.4% vs 97.7%) despite 81% topic
  overlap, because each topic appears with both labels. Title splitting is kept because it
  makes fairness provable, and the same grouping is needed for cross-validation (M2).

**D7. Three sets with separate jobs: train (fit and cross-validate), validation (compare and
pick the model, set thresholds), test and unseen (final scores, used once).**
- Why: if we look at test results and then change the model, the test score stops being an
  unbiased estimate. This is the most common mistake in student projects.

## Features

**F1. Word TF-IDF (unigrams and bigrams, sublinear tf, min_df=3).**
- Why: standard, strong text representation; bigrams capture phrases like "this paper".
  Sublinear tf stops one repeated word dominating. min_df removes typos and rare noise.

**F2. 15 hand-crafted style features** (sentence-length mean and variation, word length,
vocabulary richness, stop-word ratio, punctuation rates and more).
- Why: interpretable and independent of topic. Literature (Ghostbuster, M-DAIGT) shows
  stylistic statistics help detection.
- Early evidence (train set): human sentence-length std 8.7 vs AI 5.1; AI uses longer
  words (5.64 vs 5.29 characters). Humans write more unevenly ("burstiness").
- Vocabulary richness uses unique/sqrt(words), because plain type-token ratio falls as
  texts get longer, which would confuse length with style.

## Models and tuning

**M1. Models: Logistic Regression (baseline, from proposal), Multinomial Naive Bayes,
Random Forest (proposal), plus a dummy classifier, two ablations and a small neural network.**
- Dummy: proves the task is not trivial (it should score about 50%).
- Ablations (words only, style only): show how much each feature group contributes.
- Neural network (MLP): links to the course's ANN topic; tests whether a nonlinear model beats
  linear ones on this data.
- Naive Bayes uses TF-IDF only: it requires non-negative inputs, and scaled style features
  can be negative.
- Random Forest uses 5,000 TF-IDF terms, not 50,000: trees on very wide sparse data are slow
  and each split sees few useful features.

**M2. Hyperparameters chosen by 5-fold GroupKFold cross-validation on train, scored by F1.**
- Why grouped: same reason as D6, applied within training.
- Why F1: balances precision (not accusing humans) and recall (catching AI).

## Evaluation

**E1. Report accuracy, precision, recall, F1, ROC-AUC and Brier score.**
- Precision matters most ethically: a false positive is a falsely accused student.
- AUC measures ranking quality independent of the 0.5 threshold.
- Brier score measures whether probabilities are trustworthy, since the app shows one.

**E2. 95% bootstrap confidence intervals, resampling whole titles.**
- Why: 1,642 test texts give a sampling error of roughly +/-1%. A difference of 0.3% between
  two models is probably noise; the interval shows it.

**E3. McNemar's test between the chosen model and each other model.**
- Why: both models are tested on the same texts, so a paired test is correct. It asks: do
  they make significantly different errors?

**E4. Strict threshold: the lowest threshold that wrongly flags at most 1% of human
validation texts.**
- Why: in an academic-integrity setting, falsely accusing a student is worse than missing an
  AI text. We report how much recall this strict setting costs.

**E5. Chosen model = best proposal model by validation F1, never by test results.**
