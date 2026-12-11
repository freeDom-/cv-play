# Independent success conversion dashboard

The existing local Training dashboard includes an independent success
conversion experiment. Select one or two of the registered offline games
(Stages, Gates, Platformer, Workshop), 2–16 shared collection episodes,
1–64 actions per episode, 1–64 optimizer updates and 2–3 repetitions.
Admission caps aggregate native actions at 48,000 including collection,
reconstruction, development and every frozen holdout.

The four learners and two frozen controls are the fixed hybrid protocol
from #133. Model seeds 41–43 and environment bands 1–3 are distinct
from the standalone study. Every game/repetition must reconstruct before
any holdout access. No candidate is selected by holdout performance.
Native per-seed reward/terminal outcomes, paired reward and success
differences, initial-frame overlap, distinct successful evidence,
actual primary and auxiliary samples, optimizer steps and game-local
descriptive ranges are exported. No reward pooling across games.
An unavailable success-only learner remains untrained; the report
counts trained repetitions separately.

Managed run identifiers, explicit holdout authorization, checksummed
bounded reports and the existing job queue are reused. Whole-phase jobs
cannot be cancelled or retried; interrupted claims do not auto-retry.
No native input privileges, qualification or promotion are added.

```python
from cvplay.conversion_validation import train,evaluate,summary
run=train("conversion",games=["stages","platformer"],episodes=8,
          steps=16,updates=8,repetitions=2)
report=evaluate("conversion",run["artifact"],authorize=True)
print(summary(report))
```
