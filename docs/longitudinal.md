# Progressive curricula and longitudinal learning curves

The automated CPU curriculum uses a predeclared increasing action horizon
and fresh public training seed ranges. A single shared seeded-random
collection is recorded with verified native rewards; both learning arms
consume exactly the same new trajectories per stage. Continual DQN
preserves the optimizer, target, sampling RNG and all admitted prior
experience. The fresh control reinitializes the same network and optimizer
at each stage and trains only on the current stage. Both receive equal
new optimizer-update budgets per stage; continual has more cumulative
updates at later checkpoints. This compares the combined persistence and
replay mechanism, not a pure replay-retention ablation.

```sh
cv-play --profile NEW_CURVE longitudinal-train --games stages gates platformer workshop --horizons 8 16 32 --episodes 8 --updates 16
cv-play --profile NEW_CURVE longitudinal-evaluate ARTIFACT_ID
```

Choose 2–4 strictly increasing horizons (1–64 actions), 2–8 new episodes
and 1–32 updates per stage. The first stage must yield identical optimizer
and policy digests in both learned arms. At every checkpoint, compare
continual, fresh, the same untrained initial network and seeded random
play using the final horizon as a fixed evaluation budget. Log actual
native returns, positive terminals, action counts, replay size and
cumulative optimizer steps. Stage schedules are fixed, not selected from
development or holdout. There is no adaptive action collection here:
the shared random data isolates the training persistence comparison.

Training persists a content-addressed report, not the temporary optimizer
databases. Evaluation reconstructs every game, stage and development
trajectory before touching any holdout seed. It then evaluates all frozen
checkpoints and reports initial-frame overlaps, including the fixed
start layouts of simple games. Public seed separation is not proof of
unseen-game generalization. Actual native reward may be negative;
retain negative curves. No policy is promoted or exported by this
benchmark. For durable user training and numeric export, use
[continual DQN](continual-dqn.md).
