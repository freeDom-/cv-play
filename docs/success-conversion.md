# Native success conversion

A fixed shared random collection corpus is content-deduplicated before
learning. Every policy uses the same causal action-history architecture
and initialization. The DQN and all-experience cloning controls consume
identical sampled transition indices; success-only cloning maps the same
random draws to the distinct positive-terminal subset. It receives no
failed or truncated trajectory labels. If that subset is empty, the
candidate remains identical to its initial weights and reports zero
actual updates, not a fabricated demonstration. Otherwise every learner
uses the same optimizer-step and sampled-example counts. These are not
identical FLOP budgets: DQN also computes next-state target values.

DQN uses native one-step targets. Cloning uses cross entropy on actually
recorded actions, which need not be optimal even in successful episodes.
Training label accuracy is descriptive and is not playing strength.
Frozen initial and random controls, native development/holdout rewards,
terminal counts, paired deltas, initial-frame overlap and replay costs
are reported at each checkpoint. The holdout requires explicit
authorization and exact reconstruction of training and development.
No selection or automatic promotion.
