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
The mixed variant has a distinct version-2 ledger scope, policy label and seed bands (320000000 training start; 720000000–720000007 default holdout). The legacy relative-v1 remains the default; the dashboard initially defaults to v1. The existing offline-only broker admits the same trusted registered pointer fixtures, with scoped keyboard candidates and causal context. Commit verification rebuilds the context from each recorded observation and prior verified numeric outcome before inserting evidence. Frozen execution requires nonconflicting positive evidence from two distinct training seeds. Unknown rewards and cancellation remain nonqualifying; no automatic promotion. Do not select or tune using the default holdout. Performance is not established by this implementation.

## Fresh matched variant replication

```bash
python -m cvplay.mixed_live_replication --workspace NEW_DIRECTORY --authorize-learning --authorize-evaluation
```
The fixed comparison trains both relative-v1 and mixed-v2 in separate fresh profiles on identical per-game/repetition seed sets in the 330M band, with paired holdout seeds in the 730M band. All 12 training ledgers are frozen and checked before any held-out adapter is opened. Both variants use the same ceilings, not necessarily the same actual action or time cost. Reports include actual training actions and evidence, per-kind outcomes, terminal counts, abstentions, exact frame overlap and unavailable evaluations. A zero-action return or absent evidence is not success. No selection using holdout, cross-game reward aggregation, promotion or native desktop qualification. These are new public seed bands, not secret benchmarks. Keep them out of future development tuning.

## Dashboard and supervised native retest

Live gameplay exposes the learner selector only for offline Learn and Evaluate modes; switching the variant invalidates session and learning/evaluation authorization. The selected variant is frozen in the job. Knowledge & replay displays the two separate ledger summaries and hypotheses without converting either to a playable catalog. Native Windows profiles cannot use either learner. The existing native capture-only, reviewed-catalog and separately authorized model modes remain unchanged; use the [interactive qualification matrix](native-windows-qualification.md) and [synthetic endpoint probe](reasoning-gateway.md) before reporting actual desktop success. No native operator run is claimed by this change.
