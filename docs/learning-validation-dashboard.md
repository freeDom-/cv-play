# Independent learning validation dashboard

Select one or two of the registered offline games (Stages, Gates, Platformer,
Workshop), 8–48 training episodes per arm, 4–64 steps per episode,
1–4 optimizer updates per episode and 2–3 independent repetitions.
Admission caps the aggregate action budget at 48,000 including original and
reconstructed training and development and all frozen holdouts.

The protocol independently tests the three longer-budget online exploration
arms from #127 on fresh model seeds and environment seed bands, separate
from the standalone smoke experiment. The #125 success-aware replay and
#126 causal-context experiments remain separate comparisons; their
individual measured outcomes do not establish multi-seed superiority.
Different games' rewards are not pooled. Every child experiment must
reconstruct before the first holdout. Per-stage summaries, seed-level
native returns/terminals/actions, paired reward differences, descriptive
repetition ranges, epsilon histories, and actual collection/evaluation/
optimizer costs (including reconstruction) are exported. No automatic
candidate selection, qualification, or promotion.

The Training dashboard uses the existing local authorization, managed UUID
paths, bounded checksummed SQLite phase records, and single job queue. The
whole training or holdout phase is noncancellable; interrupted claims do
not automatically retry. These limits are admission estimates and logical
replay bounds, not hard OS quotas.

```python
from cvplay.learning_validation import train,evaluate,summary
run=train("learning",games=["platformer","workshop"],episodes=16,
          steps=24,updates=2,repetitions=2)
report=evaluate("learning",run["artifact"],authorize=True)
print(summary(report))
```
