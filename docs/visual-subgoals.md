# Guarded visual subgoal candidates

Mine two-to-four-action sequences ending in an observed positive native
reward without preceding negative rewards. Each step retains both coarse
spatial and relative-region identity, exact key, observed next identities,
reward and terminal status. The starting and ending abstractions must differ unless the last action has a positive native terminal reward. Returning to a visually aliased starting state at a native terminal is not a nonterminal loop.
Only registered key-only offline games are supported.

Use two separate [visual memory](visual-memory.md) stores with matching
environment/capabilities and disjoint session IDs and complete trajectories.
These contain training recordings, not a guaranteed seed-disjoint dataset.
Candidate enumeration uses the training store only. Acceptance requires
success in at least two contributing episodes per store, without observed
contradiction or unknown continuation of a started attempt. Repeating an
identical start screenshot in one episode cannot inflate support. This
conservative heuristic may reject all candidates.

```sh
cv-play --profile NEW_ARTIFACT visual-subgoal-fit --training TRAIN_MEMORY --development DEV_MEMORY
cv-play --profile NEW_ARTIFACT visual-subgoal-evaluate ARTIFACT_ID --training TRAIN_MEMORY --development DEV_MEMORY --authorize
```

Reconstruct both frozen snapshots and candidate catalog before evaluation.
A guarded policy executes only through the existing offline episode engine.
It stops on ambiguous applicability, changed visual identity, mismatched
native reward, or a bounded action limit. No blind continuation, restart,
inferred native reward or live input authority. Compare four fixed public
offline seeds with a seeded random control and audit every actual outcome.
Source memory does not record seeds, so this is not a provably independent
holdout, and abstention is not success. No policy is promoted. The source
and artifact remain unchanged during evaluation.

Review: nested exact-prefix candidates can execute the longest consistently
validated sequence; conflicting alternatives still abstain. Never start a
sequence that exceeds the remaining action budget. Audit verifies no input
continued after a contradictory native outcome, including terminal cases,
and reports actual candidate/control native returns, positive terminals,
abstentions and actions. Integration test uses real scripted fixture
recordings through persistent memory, fitting and paired offline execution;
this validates the pipeline rather than autonomous discovery strength.
