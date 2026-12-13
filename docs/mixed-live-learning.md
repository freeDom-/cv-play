# Mixed-action offline learning research

Phase 7 adds a separate versioned candidate contract. The first increment is
candidate enumeration only: no new scheduler, ledger, or desktop authorization.
It preserves the legacy relative click/drag candidate pool and adds scoped
single-key taps and holds on the existing generic discovery duration grid.
A screen without a uniquely resolved pointer anchor can still offer keyboard
hypotheses; it never creates guessed pointer coordinates. All actions pass the
existing capability broker. Unsupported chord, move and scroll families remain
excluded. Candidate availability is not native evidence or proof of game rules.

Future increments add causal context, explicit separate evidence scope, and
fresh-seed frozen validation. The v0.21.0 learner remains unchanged.

## Explicit persisted mixed variant

```bash
cv-play --profile data/markers-mixed learn-live-offline --game markers --variant mixed-v2 --authorize --authorize-learning --seconds 60 --episodes 6 --max-actions 96
cv-play --profile data/markers-mixed evaluate-live-offline --game markers --variant mixed-v2 --authorize --episodes 8 --steps 24
```
The mixed variant has a distinct version-2 ledger scope, policy label and seed bands (320000000 training start; 720000000–720000007 default holdout). The legacy relative-v1 remains the default; the dashboard still selects v1. The existing offline-only broker admits the same trusted registered pointer fixtures, with scoped keyboard candidates and causal context. Commit verification rebuilds the context from each recorded observation and prior verified numeric outcome before inserting evidence. Frozen execution requires nonconflicting positive evidence from two distinct training seeds. Unknown rewards and cancellation remain nonqualifying; no automatic promotion. Do not select or tune using the default holdout. Performance is not established by this implementation.
