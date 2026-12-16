# Pronunciation, and Knowing When Not to Guess

## Overview

This project predicts pronunciations for unseen words and
identifies uncertain predictions that should be sent for
human review using the CMU Pronouncing Dictionary.

## How to Run

Requires Python 3.12 and the dataset at `data/cmudict.dict`.

Run the following command from the project directory:

```bash
python -m pip install -r requirements.txt && python run.py
```

The project runs on a CPU without requiring a GPU.

Dataset: https://github.com/cmusphinx/cmudict

## Approach

The dataset contains 126,052 unique words, split into
80% training, 10% validation and 10% testing using seed 42.
Alternative pronunciations are grouped before splitting
to prevent data leakage. Stress digits are removed.

- Baseline: Nearest-neighbor spelling similarity.
- Main model: Statistical grapheme-to-phoneme alignment
  with learned character-context mappings.
- Confidence: Geometric mean of contextual mapping
  scores, with lower-confidence predictions deferred.

## Test Results

| Model | Coverage | Accuracy | PER |
|-------|----------|----------|-----|
| Baseline | 100% | 8.88% | 30.39% |
| Baseline | 75% | 11.41% | 25.74% |
| Baseline | 50% | 14.39% | 22.14% |
| Main | 100% | 42.11% | 14.38% |
| Main | 75% | 49.28% | 10.90% |
| Main | 50% | 58.10% | 8.16% |

## Recommended Operating Point

50% coverage offers better pronunciation accuracy
while deferring half of the predictions for human review.
The model is suitable for continued experimentation
rather than unattended production use.

## Results and Limitations

Evaluation results are saved in the `results/` directory.

The model struggles with irregular spellings and ambiguous
vowels. Future improvements include learned alignment,
better decoding and confidence calibration.

Additional details are available in `WRITEUP.md`.
