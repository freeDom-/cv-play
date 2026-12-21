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


### Frozen Play CPU latency benchmark

Use the unscoped stock snapshot trained by the following fixed recipe on a new,
disposable profile:

```bash
cv-play --profile data/moving-latency learn-live-offline --game moving --variant mixed-v2 --authorize --authorize-learning --seconds 10 --episodes 2 --max-actions 48
cv-play --profile data/moving-latency learn-live-offline --game moving --variant mixed-v2 --authorize --authorize-learning --seconds 10 --episodes 4 --max-actions 64
cv-play --profile data/moving-latency freeze-moving-offline --output moving-latency.json
python -m cvplay.frozen_moving_benchmark --snapshot moving-latency.json --expected-sha256 PIN_FROM_FREEZE --authorize
```

The optional benchmark runs stock frozen Play with the same scheduler, candidate
selection and exact pre-dispatch revalidation as the ordinary command. Each
round repeats four fixed layouts in rotated order, with no samples discarded
for warm-up. It uses a fresh simulator, policy and disposable recording on
every run, not a new process or a verified cold filesystem cache. It reports
per-run outcomes based on trusted simulator terminal/reward signals, action
counts and model/HTTP request counts, and pools host monotonic wall-time
samples by stage.
Missing stages (for example after abstention) report zero samples and null
percentiles, not a time of zero. Percentiles use nearest rank. Runtime metadata
uses Python's platform ID and pointer width. Machine architecture is null
where the OS has no `uname` (including Windows); no hostname is queried.

- `local_decision` is the frozen policy's actual proposal call (screen
  feature extraction and scoped candidate selection). It excludes capture,
  fresh-frame revalidation, dispatch, and recording I/O.
- `capture`, `recapture` and `post_capture` are separate calls to the
  simulator's renderer/PNG observation adapter. `dispatch` measures only the
  simulator step, not keyboard/mouse or OS input latency.
- `completed_tick` covers the start of an action-bearing scheduler iteration
  through its recorded outcome and visual-effect processing. This includes
  capture, decision, exact revalidation, dispatch and temporary recording
  overhead, but excludes inter-tick waits. `full_play_call` also includes
  waits, snapshot reload and verification, simulator setup, trace and cleanup;
  it excludes interpreter startup, training and export. Timing overhead
  was not subtracted. Stage percentiles are not additive.

On one Linux x86-64 cloud worker with an AMD EPYC 9V74, Python 3.12.16 and Pillow 12.3.0,
the snapshot pin was
`b7553ff00f668f90041db1e763cb0cea0df7c52b6fcfe3aba536bacb4a8ffca0`.
All 32 runs ended positively in two actions (eight repeats of four layouts);
there were no stale skips, model requests or HTTP requests.

| Host timing | Samples | p50 (ms) | p95 (ms) |
| --- | ---: | ---: | ---: |
| Initial observation call per tick | 64 | 1.840 | 3.976 |
| Frozen local decision | 64 | 10.300 | 15.829 |
| Fresh recapture | 64 | 1.670 | 3.398 |
| Simulator dispatch | 64 | 0.027 | 0.111 |
| Post-action observation | 64 | 1.645 | 3.501 |
| Completed tick | 64 | 17.338 | 27.511 |
| Full Play call | 32 | 56.542 | 69.699 |

These measurements use a small offline simulator and repeated layouts.
They are not a CI speed gate or evidence of native capture, input delivery,
hard real-time pacing, or new-game generalization. The benchmark includes
ordinary abstentions; a playback error exits nonzero rather than publishing
a partial aggregate. It does not change or promote the snapshot.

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

### Compare two explicitly pinned scoped snapshots

After freezing both artifacts, compare their observed behavior without a
training profile or an active selected snapshot. Supply both pins separately
from the chosen files. Both must be distinct schema-v2 scoped artifacts:

```bash
cv-play compare-moving-frozen-offline --moving-domain moving-appearance-v1 \
  --incumbent moving-incumbent.json --incumbent-sha256 INCUMBENT_SHA256 \
  --challenger moving-candidate.json --challenger-sha256 CANDIDATE_SHA256 \
  --authorize
```

The command fully reads and verifies both artifacts before constructing any
simulator. It deliberately refuses legacy snapshots. It runs each covered
arm on four fixed public seeds (731240200–731240203) for each of `stock` and
`sand`. Arms use the ordinary owned frozen Play scheduler with separate
simulators and recordings, alternating order, and the same ten-second,
16-action, 1,000 ms observation-age limits. Two recorded starts on the same
seed and appearance must match before the command reports a paired result.
An uncovered arm is not run and has no start verification. Seeds are
outside the scoped training reservation; the snapshots do not establish
whether the evaluation PNG contents were seen in training.

Coverage is the validated artifact claim, not a goal. A goal requires a
verified trajectory, a positive terminal simulator outcome, and the blank
appearance-colored goal frame. An abstention is a reported policy stop, not
a budget failure; a budget limit, unverified terminal, or unverifiable
trajectory is incomplete. The report separates new and lost coverage,
observed goals on new coverage, gains on shared coverage, and regressions
where an incumbent reached a matched goal but the covered challenger
abstained. Unknown or invalid artifacts never count as uncovered. An
incomplete comparison is not evidence that a challenger is safe to select.

For explicit rollback, keep both artifacts and pass the old path and pin to
ordinary `play-moving-frozen-offline` again. There is no stored selection to
change. In the owned stock→stock+sand example above, all four stock starts
retained their goals and all four sand starts were reached only by the newly
covered artifact. Reversing the pins reported lost sand coverage, not a
same-coverage regression; explicitly replaying the old stock pin reproduced
the old trajectory. No profile, registry, artifact, or learning data is
changed; temporary recordings are not retained. The comparison never runs a
model, sends network requests, approves a strategy, or qualifies a native
game or an unseen appearance.
