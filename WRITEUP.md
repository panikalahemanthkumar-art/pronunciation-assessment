# Technical Write-up

The goal of this project was to build a pronunciation
prediction model that can identify uncertain predictions
and defer them for human review.

The CMU Pronouncing Dictionary was divided into 80% training,
10% validation, and 10% testing using a fixed random seed
of 42. Alternative pronunciations were grouped before
splitting to prevent data leakage. Stress digits were
removed to simplify pronunciation prediction.

The baseline uses spelling similarity to find the closest
training word. The main model uses dynamic programming for
grapheme-to-phoneme alignment and learns pronunciation
patterns from surrounding characters. Confidence is
calculated using the geometric mean of contextual mapping
scores. The main model trained in 14.53 seconds on a CPU.

At full test coverage, the main model achieved 42.11% word
accuracy and 14.38% phoneme error rate. At 50% coverage,
accuracy improved to 58.10%, while phoneme error rate
decreased to 8.16%.

I would recommend 50% coverage for a human-supervised pilot.
The validation-selected confidence threshold of 0.7502
produced 50.23% test coverage, 57.98% word accuracy, and
8.19% phoneme error rate. The trade-off is increased human
review, and the remaining errors prevent unattended
production use.

Compared with full coverage, the 50% operating point
defers 4,657 incorrect predictions but also sends 1,646
otherwise correct predictions for human review.

Error analysis showed that accuracy decreased with word
length: 51.86% for short words, 42.06% for medium words,
and 32.52% for long words. High-confidence errors included
ambiguous vowels and irregular pronunciation patterns in
words such as "ratings," "filings," and "contracting."

With another week, I would improve the alignment method,
explore sequence-level decoding, calibrate confidence
scores, and evaluate performance separately on unfamiliar
names and rare words.

Time spent: Approximately 3.5 hour

