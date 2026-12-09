# Active native experience collection

The opt-in qualification v2 candidates dqn-active-v1 and
dqn-epsilon-control-v1 use the same neural architecture, initial weights,
epsilon schedule, per-episode action RNG stream, uniform replay and
optimizer update budget. Both maintain the same diagnostic visit ledger.
Only exploratory action choice differs: guided exploration ranks actions
by observed coarse visual state/action visits, then global action visits;
the control samples uniformly. Exploitation is the same greedy DQN policy.

Visits within an episode affect exploration but are committed across
episodes only after all recorded native transitions match the decisions,
action scope, chronology and explicit budget. No intrinsic reward is added,
no replay reward is modified, and approximate state identity is not
semantic equivalence. Terminal and action-budget-truncated episodes are
supported. Frozen evaluation uses the ordinary DQN policy, not the
collection ledger. Existing default qualification algorithms are unchanged.

Diagnostics report exact and coarse coverage, action counts, repeated
visits, exploratory actions, native positive steps and positive terminal
episodes. Different terminal timing means actual collection actions and
replay batch sizes can differ; matched budgets are not matched FLOPs.
Qualification v2 selects on development only and reconstructs training
before holdout. This is a research comparison, not a learning guarantee.

Review: reject duplicate native recording session IDs and stale parallel
collection contexts, require exact key-action output on greedy decisions,
and expose how many coarse state/action pairs collapse multiple exact
inputs. The ledger is in-memory across episodes of a comparison; it is
not a durable cross-process store. Separate per-episode action RNGs avoid
coupling exploration draws to replay sampling. Actual replay draw counts
may differ with the number of observed transitions.
