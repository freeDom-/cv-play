# Recoverable continual CPU DQN

Use completed native training recordings from a single registered key-only
neural environment. Keep the original source profile, recording PNGs and
training evidence database: the persistent replay manifest pins session
identities, transition checksums and bytes, and source data is revalidated
before each advance or append. It is not a self-contained replay archive.

```sh
cv-play --profile NEW_RUN continual-dqn-create --source GAME_PROFILE --sessions SESSION_ID --updates 8 --seed 7
cv-play --profile NEW_RUN continual-dqn-advance --source GAME_PROFILE --updates 4
cv-play --profile NEW_RUN continual-dqn-status
# Finish the current stage before admitting additional native sessions.
cv-play --profile NEW_RUN continual-dqn-append --source GAME_PROFILE --sessions NEXT_SESSION_ID --updates 8
cv-play --profile NEW_RUN continual-dqn-advance --source GAME_PROFILE --updates 8
cv-play --profile NEW_RUN continual-dqn-export --source GAME_PROFILE --destination NEW_CHECKPOINT_PROFILE
```

The existing numeric CPU optimizer format retains model and target weights,
Adam moments, step counter and sampling RNG. A single SQLite transaction
commits optimizer, replay stage metadata and cursor after each complete
update. A compare-and-swap prevents a concurrent stale writer from
overwriting a newer boundary. Restart reopens the most recent committed
boundary; a partial update is discarded, not resumed midway. Appending
requires a completed stage; every previous session remains available to
sample, with no silent eviction. Duplicate session IDs are rejected.
Budgets: 16 stages, up to 8 new sessions and 64 updates per stage, at most
128 sessions, 4096 transitions and 64 MiB verified replay bytes. One
advance performs up to 16 updates. Exact CPU continuation is limited to
the pinned runtime and matching source data, not different devices.

Export after a completed stage yields a separate existing numeric neural
checkpoint. Source seeds are not guaranteed disjoint from public evaluation
seeds; the command does not claim independent holdout qualification.
No live game actions, automatic promotion, AMP continuation or cross-game
replay. Actual learning improvement requires separate controlled evaluation.

Review: validate persisted environment/encoder/action scope against the actual
registered neural registry; verify a candidate numeric checkpoint roundtrips
before committing each updated boundary. A fault-injection regression raises
after the second optimizer step and confirms that reopening resumes from the
first committed step and reproduces uninterrupted training. Source revalidation
is reported for explicit successful append/advance operations, not status-only
reads. Checkpoint writes and source verification have overhead; this is a
correctness-focused CPU path, not a throughput optimization.
