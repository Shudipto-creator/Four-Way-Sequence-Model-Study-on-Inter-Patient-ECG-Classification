# Pre-registered hypotheses

Rule: commit this file BEFORE the first training run. Never edit a hypothesis after that.
Changes go in the "Amendments" section at the bottom, with a date and a reason.

Commit hash at registration: pending first implementation commit
Date and time at registration: 2026-12-15 (before any training run)

## H1: Context gain
Statement: For every model, macro F1 over N, S, V, F at the 3 s window is higher than at the 0.8 s window.
The patient-clustered 95 percent CI of the difference excludes 0.
The gain in S-class F1 is the largest among S, V, F.
Why I expect this: S beats are recognized mostly by early timing relative to neighbors, which a single beat cannot show.
Test: runs.csv, clustered bootstrap (stats.py), figure F7.
Confirmed if: both conditions above hold for all four models.
Partly confirmed if: holds for some models or only the first condition.
Rejected if: no model shows a gain with a CI excluding 0.

## H2: Crossover on the real task
Statement: The gap (Mamba minus Transformer) in macro F1 is non-decreasing from 0.8 s to 12 s.
Expectation: probably not significant, since 12 s is only 540 tokens.
Test: T6, figure F6.
Confirmed if: gap is non-decreasing and the CI at 12 s excludes 0.
Partly confirmed if: non-decreasing trend but CI includes 0.
Rejected if: gap decreases or reverses.

## H3: Scaling
Statement: Over the largest three non-OOM lengths in the synthetic sweep:
- latency slope (log-log) of Transformer-naive is in [1.6, 2.2]
- latency slope of Mamba and Hybrid is in [0.8, 1.2]
- peak memory slope of Transformer-naive is in [1.6, 2.2]
- peak memory slope of Mamba, Hybrid, LSTM, Transformer-fused is in [0.8, 1.2]
Test: efficiency.csv, figure F10, table T7.
Confirmed if: all four bullets hold. Partly if some hold. Rejected if none.

## H4: Exact recall
Statement: At d >= 128 beats, Transformer probe accuracy is higher than Mamba probe accuracy (CI of the difference excludes 0).
At d <= 8 beats, the two are within 5 accuracy points.
Test: probe.csv, figure F11, table T9.

## H5: Hybrid
(a) Hybrid with summary tokens is not significantly worse than the Transformer on the probe at any d (CI of the difference includes 0).
(b) Hybrid with local window only does NOT beat Mamba on the probe at d >= 128.
(c) On MIT-BIH at 12 s, Hybrid macro F1 is not worse than Mamba by more than 0.01.
(d) Hybrid latency and memory slopes are within 0.25 of Mamba's slopes.
Test: T6, T9, T10, F10, F11, F16.
Report each of (a) to (d) separately as confirmed, partly, or rejected.

## Amendments
(date, what changed, why)


- **A14, 25 December 2026:** H5(a) replaces the confidence-interval-contains-zero rule with one-sided non-inferiority of full Hybrid against full Transformer at every registered probe distance. The 0.05 accuracy-loss margin reuses the five percentage point tolerance registered in H4 for the same synthetic probe accuracy endpoint. This extends H4's near-distance scope to all registered distances and is explicitly recorded in docs/protocol_amendments.md. The decision uses crossed dyadic-patient and training-seed intervals, all six configured distances, all five registered seeds, 95 percent confidence, and at least 2,000 resamples. Confirmation requires every lower bound to exceed negative 0.05. A confidence interval containing zero is not sufficient by itself. This is a synthetic benchmark tolerance, not clinical equivalence.
