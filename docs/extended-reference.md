# Extended public reference evaluation

This opt-in CPU experiment reuses the established native comparison,
development-only selection, all-game reconstruction and qualification
procedure. Five predeclared candidates (credit, TD, active DQN, n-step DQN,
PPO) receive 8–32 distinct training seeds per repetition, 12–40 action
budgets, 2–3 repetitions and 4–8 development and holdout seeds per
repetition. Unsupported action scopes are recorded, not silently substituted.

```sh
cv-play --profile NEW_PROFILE extended-reference-train --episodes 8 --steps 16 --repetitions 2 --evaluation-episodes 4
cv-play --profile NEW_PROFILE extended-reference-evaluate ARTIFACT_ID --authorize
```

All configurations are fixed in advance. No tuning on holdout. The report
separates native outcomes by game, and includes actual collection and
optimizer costs, initial-frame overlap and qualification failures.
The aggregate action bound includes reconstruction, and budget admission
uses the existing resource estimator. A maximum of 3000 training/development
rows and 120000 estimated total actions are allowed across all games.
The existing 2 MiB artifact limit still applies, so use fewer games if needed.
No automatic promotion, arbitrary-game or GPU claim. Public seeds are not
secret benchmarks. Earlier learning-search artifacts remain valid.

Review: separate per-split width is authoritative; no legacy width is stored
in the new protocol. Check actual recorded action costs against the declared
bound before reconstruction, and actual holdout actions afterward. Scratch
space admission requires at least 512 MiB free, not a hard quota.
