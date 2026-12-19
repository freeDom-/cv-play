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

Live gameplay exposes the learner selector only for offline Learn and Evaluate modes. The selected variant is frozen in the job and applies to the next session. Knowledge & replay displays the two separate ledger summaries and hypotheses without converting either to a playable catalog. Native Windows profiles cannot use either learner. The existing native capture-only, reviewed-catalog and separately authorized model modes remain unchanged; use the [interactive qualification matrix](native-windows-qualification.md) and [synthetic endpoint probe](reasoning-gateway.md) before reporting actual desktop success. No native operator run is claimed by this change.

## Relocated menu and modal qualification

This repo-owned offline game tests mixed keyboard and mouse decisions in one
route. Clicking a menu widget opens a modal, Escape returns to a byte-identical
menu, and Enter then enters the game. A final click on a relocated target
produces a separate, visible goal screen. The learner sees observations,
authorized action candidates, and the simulator's numeric outcomes. It does
not receive the fixture's state, seed, widget geometry, or goal color.

Run each line as a separate process against the same new, disposable profile:

```bash
cv-play --profile data/relocated-menu-qualification learn-live-offline --game relocated-mixed-menu --variant mixed-v2 --authorize --authorize-learning --seconds 10 --episodes 2 --max-actions 32
cv-play --profile data/relocated-menu-qualification learn-live-offline --game relocated-mixed-menu --variant mixed-v2 --authorize --authorize-learning --seconds 10 --episodes 4 --max-actions 32
cv-play --profile data/relocated-menu-qualification evaluate-live-offline --game relocated-mixed-menu --variant mixed-v2 --authorize --episodes 4 --steps 16
```

The measured run committed 29 trials across training seeds 320000000–320000005
before evaluating seeds 720000000–720000003. Frozen replay reached the visible
goal in all four cases, in 16 actions total. The paired nonlearning
`VisualExplorer` reached none of the goals in 32 actions. A separate paired
control using the same learner with empty evidence, allowing feedback within
each episode but no persistence, reached all four goals in 36 actions. The
test verifies goal screenshots, the logged action sequence, zero model
requests, and unchanged frozen evidence. A separate unknown-palette start
abstains before input.

No held-out start PNG matches training. Four of the 16 action-before PNGs
match training because the modal's rendering is deliberately shared. This
tests relocation and short action context in a familiar synthetic game, not
new visual vocabularies or unfamiliar games. The fixture is restricted to the
explicit mixed-v2 offline CLI; it is not a dashboard game, a reviewed Play
catalog, or a native input qualification. No evidence is promoted.

## Pinned frozen Play pilot: the owned MovingPuzzle simulator

Train the ordinary offline fixture with `learn-live-offline --game moving
--variant mixed-v2` first. Once its ledger has qualified evidence, use a
separate export and Play invocation:

```bash
cv-play --profile data/moving-mixed freeze-moving-offline --output moving-snapshot.json
cv-play play-moving-frozen-offline --snapshot moving-snapshot.json --expected-sha256 REVIEWED_SHA256 --seed 720000000 --authorize
```

Save the reported SHA-256 separately and provide the pin you intend to run.
Export does not approve or promote anything. Use a trusted local profile
after closing all other cv-play processes that use it; do not export while
another writer can access it. This pilot accepts a quiescent standard UTF-8
ledger without SQLite WAL, SHM, or journal sidecars and does not create them.
File metadata checks help detect changes but are not a concurrent snapshot.
Export validates bounded committed rows, not their physical provenance or the
original screenshots. Choose a new output name on a local filesystem that
supports hard links: export publishes the complete snapshot without replacing
an existing name and does not print a pin on failure.

Play validates the pinned file, exact game, visual/context encoder, capture
size, and allowed inputs before constructing the simulator. It does not open a
profile, load a model, or use a network endpoint. It abstains on an unqualified
context and refuses a file with multiple qualified actions for one context.
The run uses disposable recording files and does not update training evidence.
The bounded action context still uses numeric outcomes from the trusted game
simulator. This is click+drag playback on one repo-owned fixture, including
relocated layouts, not keyboard/modal qualification, screenshot-only native
Play, a reviewed catalog, or a new dashboard mode.


### Explicit named-appearance extension

The owned MovingPuzzle can also be trained in the separate
`moving-appearance-v1` domain. The only selectable appearances are the original
`stock` and the lighter `sand`. They use the same seeded layouts, goal, reward,
and click/drag mechanics. No default, legacy ledger, or old snapshot is
reclassified. This selector is only supported by the explicit offline
MovingPuzzle Train/Freeze/Play commands, not native or dashboard Play.

Run each step separately in a new disposable profile and retain each reported
pin separately. For example, first train and freeze the incumbent:

```bash
cv-play --profile data/moving-appearance learn-live-offline --game moving --variant mixed-v2 --moving-domain moving-appearance-v1 --moving-appearance stock --authorize --authorize-learning --seconds 12 --episodes 6 --max-actions 64
cv-play --profile data/moving-appearance freeze-moving-offline --moving-domain moving-appearance-v1 --output moving-incumbent.json
```

The sample run qualifies stock. An attempt to use the incumbent pin on sand
refuses the selected appearance before the simulator starts; this is coverage
admission, not proof this policy recognizes arbitrary unknown pixels. To add
sand without replacing the incumbent:

```bash
cv-play --profile data/moving-appearance learn-live-offline --game moving --variant mixed-v2 --moving-domain moving-appearance-v1 --moving-appearance sand --authorize --authorize-learning --seconds 12 --episodes 6 --max-actions 64
cv-play --profile data/moving-appearance freeze-moving-offline --moving-domain moving-appearance-v1 --output moving-candidate.json
cv-play play-moving-frozen-offline --moving-domain moving-appearance-v1 --moving-appearance sand --snapshot moving-candidate.json --expected-sha256 CANDIDATE_SHA256 --seed 731240110 --authorize
```

Test both appearances with the separately trusted candidate pin. To roll back,
supply the incumbent file and its original pin with fresh `--authorize`; there
is no active snapshot, automatic promotion, or fallback. With scoped snapshots
use Play seeds outside the reserved training band [320000000, 340000000).
Both layouts remain pixel-driven: the existing learner does not receive
coordinates or renderer metadata, and still abstains if the actual context
has no qualified rule.

Each batch reserves separate seed tickets before recording. Commit consumes
the exact case, batch, ordinal, and seed in the same transaction as the
episode; recorded RGB frame identity and the actual visual context must match
the selected fixed appearance. Canceled/unused tickets are not reused. The
scoped ledger admits at most 1,024 retained tickets and 256 committed trials
within its snapshot byte budget. Refusals for seed exhaustion, ticket capacity,
or an already-full committed-trial count occur before reservation and do not
advance the cursor. A failure detected after reservation, including one where
new evidence would exceed a row or byte limit, can leave an unused ticket and
a raw diagnostic recording, but does not commit that episode or its trials.
Scoped snapshots use a different canonical schema with committed episode
provenance. Coverage is recomputed from nonconflicting positive
evidence from distinct seeds for both phases, not from a flag or an asserted
label. It is not a guarantee of success. Keep the existing quiescent/local
export rule. Trust the profile source independently; neither export nor the
file digest establishes provenance of arbitrary external records.

The public CLI tests compare both pins on disjoint held-out layout seeds,
check each independently visible terminal image, and replay the old pin.
This test measures retention when adding one known renderer appearance, not
training efficiency, generic theme transfer, or real-game/native readiness.
