# Reproducibility check

- Result: **PASSED: both runs are identical**
- Model run: `72d067b78ad94d3096276f59f37e5e95` (v5_random_forest), loaded twice from `mlflow`
- Dataset: `v1`, sample of 50 rows from the held-out test part (seed 42)
- Decision threshold: 0.5

| Measure | Value |
| --- | --- |
| Rows predicted twice | 50 |
| Match rate (identical probability and decision) | 100.0% |
| Largest probability difference | 0 |
| Accuracy against the label on this sample | 78.0% |
| Accuracy of always predicting the majority class | 50.0% |
| Positive rate in the sample | 50.0% |

Fifty rows are too few for a reliable accuracy: it is only a sanity check that the served model is the one that was trained. Model quality is judged in the experiment report, on the full test part and with cross-validation.
