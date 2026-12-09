# Durable active training runs

The active-learning experiment can run in explicit per-game units.
Completed game reports and their checksums commit with the phase state
in a local SQLite database. The existing OS-backed cooperative workspace
lease excludes other cooperating writers. The scratch game is discarded
on cancellation or failure; reopening never silently resumes an incomplete
optimizer update or repeats an interrupted holdout.

```sh
cv-play --profile NEW_RUN active-run-create --games stages platformer --horizons 16 32 --episodes 8 --updates 8
cv-play --profile NEW_RUN active-run-advance
cv-play --profile NEW_RUN active-run-status
cv-play --profile NEW_RUN active-run-advance
cv-play --profile NEW_RUN active-run-advance --holdout
```

One advance trains one complete game, checking cancellation between episodes,
optimizer updates and evaluation arms. Dashboard cancellation is cooperative at those boundaries. A CLI interruption or process crash may leave an explicit failed/running training claim; recover it before continuing. For an interrupted/failed training claim, explicitly run
active-run-recover after the former worker is gone; the lease must be
available. Previously completed reports survive, and the next game starts
again from its original seed. Recovery is not allowed for holdout.
The completed artifact is compatible with active-learning-evaluate and
active-transfer-evaluate, but the orchestration itself never repeats a
holdout automatically. Separate authorization is required to evaluate.

Admission uses the existing CPU resource estimator (one 512 MiB estimated
worker and optional memory estimate) and checks 512 MiB scratch free space.
These are estimates, not hard process quotas or a time guarantee. No
GPU admission, native gameplay or automatic promotion. The run is a
durable report orchestrator, not exact mid-game optimizer recovery.

Review: distinguish explicit cooperative cancellation from arbitrary I/O
interruptions, allow pre-claim cancellation without changing durable
state, bound phase metadata reads and reject incomplete holdout summaries.
Verify the frozen artifact against the committed game reports before
any evaluation. An interrupted or failed holdout remains closed to
orchestrated retry. Tests cover pre-claim cancellation and corrupted
artifact rejection before holdout.

## Training dashboard

The existing local Training page lists managed active runs and lets the
operator create bounded CPU experiments, advance one game, request a
cooperative stop, explicitly recover an interrupted training claim and
authorize frozen holdout. Completed stages show per-arm native returns,
positive terminals, collection actions and optimizer counts, with detailed
JSON evidence. The UI distinguishes development from holdout. It uses the
existing single-worker local job queue, token/Host/Origin checks and
responsive UI classes. No browser path selection, GPU or native input.

The base installation remains usable without the neural extra; the
active form is disabled when the optional dependency is absent.
The dashboard caps runs at eight, games and stages at three each,
episodes per stage and updates per episode at eight. Larger bounded
experiments use the CLI. Holdout is non-cancellable; training stop is
cooperative, and a partial game is discarded.
