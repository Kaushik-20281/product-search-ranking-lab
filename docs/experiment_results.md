# Experiment notes

## Research question

Does a learned query-product relevance score improve the order of already-retrieved product candidates over a simple keyword baseline?

## Evaluation design

- Input data: 10,158 labeled rows in the source training file; 9,844 rows remain after dropping missing titles and exact duplicate query/title pairs.
- Groups: 261 distinct query strings after cleaning.
- Label counts after cleaning: grade 1 = 763, grade 2 = 1,446, grade 3 = 1,690, grade 4 = 5,945.
- Validation: five folds with `GroupKFold`, grouping by query. Each query's product candidates appear in exactly one validation fold.
- Training target: grades 3 and 4 are positive; grades 1 and 2 are negative.
- Graded ranking gain: `grade - 1` (0 through 3).
- Metrics: query-mean NDCG@10 and MRR@10 computed from all out-of-fold predictions.

## Models

### Keyword baseline

For each candidate, count the distinct query words that appear in its title, divided by the number of distinct query words. This is a deliberately simple reference system.

### Original logistic model

The first learned model used token-presence and overlap features. It scored below the baseline across both ranking metrics. Keeping that result matters: model complexity did not make it better.

### TF-IDF similarity model

The current candidate combines:

- word unigram and bigram TF-IDF similarity from query to title;
- word TF-IDF similarity from query to description;
- character n-gram similarity from query to title;
- title overlap, query coverage, title precision, Jaccard overlap, and exact phrase indicators.

A logistic classifier is trained to distinguish grades 3-4 from grades 1-2. Its output is used only to order candidates; it is not calibrated as a probability.

## Results

| Method | NDCG@10 mean (fold SD) | MRR@10 mean (fold SD) |
| --- | ---: | ---: |
| Keyword baseline | 0.9153 (0.0176) | 0.9086 (0.0202) |
| Original logistic model | 0.8749 (0.0228) | 0.8533 (0.0226) |
| TF-IDF similarity model | 0.9198 (0.0084) | 0.8983 (0.0243) |

## Interpretation

The TF-IDF model has a small NDCG@10 gain of about 0.0045, but MRR@10 is about 0.0103 lower than the keyword baseline. This suggests it slightly improves the graded ordering overall while sometimes taking longer to put a strongly relevant product first. The simple baseline is still preferable if the main goal is an early highly relevant result. The original learned model is not useful in its current form.

These results do not justify saying “machine learning is better” overall. They provide a concrete trade-off to investigate. The next useful research work is query-level error analysis, threshold and feature experiments on training folds, and an independent dataset or untouched external test set.

## Reproduce

After following the setup in the project README, run:

```powershell
python src/prepare_data.py
python src/train.py
```

This writes detailed metrics, fold-level results, and out-of-fold predictions to `artifacts/`, which are intentionally excluded from Git. Use the newly generated `artifacts/metrics.json` for current results.
