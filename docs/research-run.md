# Extended research experiments

Opt-in serial CPU runs compare one advanced DQN variant with the original
DQN, untrained and random controls, on shared random native experience.
Choose up to 1024 episodes per repetition, up to 512 actions per episode,
1–10 distinct training seeds, 4–50 evaluation seeds, and up to four
predeclared episode checkpoints. Fixed-size replay evicts whole episodes
at the existing transition/byte bounds. Each recorded episode is verified
before its scratch profile is deleted. This is shared-replay learning,
not active policy collection. No automatic promotion.

```python
from cvplay.research_run import ResearchRun
run = ResearchRun.create("new-research", game="stages", algorithm="double",
                         checkpoints=[16,64,256], steps=64, updates=4,
                         repetitions=5, evaluation_episodes=20, seed=7)
while run.overview()["state"] == "created":
    run.advance()
report = run.advance(holdout=True)
print(report["aggregate"])
```

Atomic SQLite commits preserve completed repetitions, numeric frozen
weights and training/development reports. Interrupted training can be
explicitly recovered at a repetition boundary. No partial-repetition
optimizer recovery. Holdout reconstructs all training and development
and checks every numeric checkpoint before accessing any holdout seed;
this can be expensive. A failed/interrupted holdout is not retried.
Durable timing is measured separately from deterministic evidence.
Resource estimates are not hard quotas. Scope reports separate training,
development/holdout and reconstruction action bounds plus a conservative
persisted-payload estimate; workspace admission includes a disk reserve. This path is CPU-only; CUDA
acceleration and noisy-policy collection remain separate tasks. Descriptive
normal-approximation intervals summarize paired seed-level differences,
not independent individual episodes; small repetitions are not conclusive.
