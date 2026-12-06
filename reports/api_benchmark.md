# API benchmark: single calls against one batch

- Target: `http://localhost:8000`
- 100 predictions each way; the batch is timed 5 times and the median is shown; single calls use one persistent connection, one after another

| Mode | Calls | Predictions | Total time (s) | Time per prediction (ms) |
| --- | --- | --- | --- | --- |
| 100 single calls | 100 | 100 | 1.567 | 15.67 |
| 1 batch call | 1 | 100 | 0.017 | 0.17 |

The batch call is **90.9 times faster** for the same predictions. Non-200 responses during the run: 0.
