# Advanced DQN ablations

The offline CPU experiment compares seven predeclared arms on the same
verified native random experience: existing plain DQN, Double DQN,
dueling Double DQN, categorical dueling Double DQN, three-step returns,
reward-prioritized replay, and a noisy-head variant of the final arm.
Categorical targets use 101 atoms on [-32,32], preserve probability mass
and report clipped mass. Terminal windows suppress bootstrap; truncated
windows bootstrap. Replay priority is native absolute discounted reward,
not a TD-error implementation. Noise is seeded during updates and
disabled in frozen evaluation; the fixed shared collection does not
test noisy exploration.

Each arm receives the same optimizer/sample counts, not equal parameter
counts or wall-clock compute. Native window steps are reported separately
from sampled windows, because multi-step targets consume longer sequences. The comparisons are incremental, not a
factorial ablation or a full Rainbow implementation. Native replay is
shared; prioritized arms have different sample distributions. No model
state or rewards are inferred. Development and holdout use fresh public
seeds; all training and development must reconstruct before holdout.
No promotion or universal-game claim.

```python
from cvplay.advanced_dqn import train, evaluate
trained = train("new-advanced-profile")
report = evaluate("new-advanced-profile", trained["artifact"], authorize=True)
print(report["holdout"]["summary"])
```
