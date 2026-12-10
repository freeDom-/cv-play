# Transfer validation dashboard

The existing local Training dashboard includes managed transfer experiments
with source games Stages and Gates and reserved target adapters Platformer
and Workshop. Select one or both targets, 2–8 episodes, 4–32 actions,
1–16 optimizer updates and 2–3 repetitions. Admission caps total actions
(including reconstruction and all evaluation variants) at 48,000.

Each repetition has disjoint source and target seed bands within a game.
Source data and seed bands may be shared across different target comparisons;
target outcomes are reported separately, never pooled across unlike rewards.
Every source and target artifact is reconstructed before any holdout begins.
Frozen policies are evaluated on identity, palette-cycle and inset renderers
with matched native random traces and separate per-seed results, reward
differences versus scratch, terminal counts, and optimizer/experience costs.
The reserved targets are known registered adapters and receive few-shot
target training. This is not zero-shot or unseen commercial-game mastery.

The dashboard uses the existing local authorization and single job queue,
managed UUID paths, checksummed SQLite phase records, explicit holdout
authorization, and JSON export. Whole-phase jobs are deliberately
noncancellable; interrupted claims cannot be retried. No arbitrary paths,
automatic selection, new input privileges or promotion.

Python API:
```python
from cvplay.transfer_validation import train,evaluate,summary
run=train("transfer",games=["platformer","workshop"],episodes=4,
          steps=8,updates=4,repetitions=2)
report=evaluate("transfer",run["artifact"],authorize=True)
print(summary(report))
```
