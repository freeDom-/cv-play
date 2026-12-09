# Compute-matched active learning curves

Run a predeclared CPU experiment on registered key-only offline games.
Both guided and uniform DQN preserve replay, network, target and optimizer
state across stages. Their only intended algorithm difference is the
exploratory action distribution. They receive the same environment seeds,
maximum collection horizons and epsilon schedule. Uniform replay draws
with replacement give exactly 16 samples per update in both arms, even
when early terminal timing changes replay lengths. Optimizer steps and
sample counts match; wall time and actual environment actions may differ.

```sh
cv-play --profile NEW_CURVE active-learning-train --games stages platformer --horizons 16 32 64 --episodes 8 --updates 8
cv-play --profile NEW_CURVE active-learning-evaluate ARTIFACT_ID
```

Two to four nondecreasing horizons (1–64), 2–16 episodes and 1–16
updates per episode. Replay is bounded at 4096 transitions/64 MiB,
with no silent eviction. Four public development and holdout seeds
per arm, fixed final-horizon evaluation at every stage. Both learned
arms are compared against the same untrained network and seeded random
control. Record native outcomes, optimizer steps, sampled transitions,
coverage/alias diagnostics, replay bytes and initial-frame overlap.
All source and development evidence must reconstruct before any holdout.
Every frozen stage is evaluated, not a winner selected from holdout.
No qualification, live input or policy promotion claim.

Review: pin replay runtime (Python/platform/Pillow) as well as the numeric
optimizer runtime. Validate the numeric optimizer roundtrip at each frozen
stage, compare both independent action RNG digests and check the exact
expected cumulative optimizer/sample counts, not merely equality between
arms. Reject malformed or changed scopes before reconstruction. The report
is bounded by the existing 2 MiB artifact limit; unusually large grids may
fail closed. The experiment is temporary, not a durable resumable job.
