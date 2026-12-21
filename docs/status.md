# Development status

Latest published release: [v0.26.0](https://github.com/freeDom-/cv-play/releases/tag/v0.26.0)
([release notes](releases/v0.26.0.md)). The [visual agent roadmap](visual-agent-roadmap.md)
is the active workstream. Its v0.27–v0.30 targets are not published releases.

## Visual agent acceptance

These are merged development capabilities through [#279](https://github.com/freeDom-/cv-play/pull/279),
not a release checklist marked complete. Reviewed feature tests, integrated
main tests, release checks, and publication are separate from game acceptance.

| Roadmap target | Merged capabilities and evidence | Still open |
| --- | --- | --- |
| v0.27: persistent discovery | [Native Explore/Learn import and indexed lookup](discovery-evidence.md), [paired retest pack](discovery-paired-retest.md), and [#273](https://github.com/freeDom-/cv-play/pull/273) [Explore export comparison](native-explore-retest-summary.md) for before/after count consistency. | Actual #183 and #184 evidence below. Native Windows/X11 fixtures show only their tested targets, scopes and safety behavior. |
| v0.28: mechanics and reusable skills | [#278](https://github.com/freeDom-/cv-play/pull/278) [offline operator labels](discovery-mechanics.md#attach-an-operators-visible-objective-label) bind to exact indexed Explore/Learn observations. [#275](https://github.com/freeDom-/cv-play/pull/275) [frozen route sets](discovery-route-set.md) suggest one exact next step and abstain on conflict. [Owned offline MovingPuzzle Play](mixed-live-learning.md#pinned-frozen-play-pilot-the-owned-movingpuzzle-simulator) runs without a model from a pinned snapshot. | A label is a human judgment, not verified reward or delivery. Neither labels nor route proposals authorize Play. Broader learned skill integration and independent end-to-end comparisons remain open. |
| v0.29: ordered frames and reactive play | [#276](https://github.com/freeDom-/cv-play/pull/276) [ordered clip comparison](discovery-clip.md#measure-what-the-ordered-frames-add-over-the-final-screenshot) narrowed three still-image matches to one with the full sequence in a constructed fixture. [#274](https://github.com/freeDom-/cv-play/pull/274) [MovingPuzzle latency](mixed-live-learning.md#frozen-play-cpu-latency-benchmark) measured 15.829 ms p95 decision time excluding capture and dispatch. [#277](https://github.com/freeDom-/cv-play/pull/277) [clock-driven hurdles](reactive-gameplay.md#paired-clock-driven-hurdle-holdout): hand-authored visible cues reached 6/6 goals versus 2/6 for the fixed-key control. The two simulator studies made zero model or HTTP calls. | These are indexed fixtures or owned simulators, not native-game timing, action-aligned capture, raw-video ingest, learned reactive control or a completed cross-genre evaluation. |
| v0.30: continual improvement and rollback | [#270](https://github.com/freeDom-/cv-play/pull/270) and [#279](https://github.com/freeDom-/cv-play/pull/279) [pinned MovingPuzzle snapshot comparison](mixed-live-learning.md#compare-two-explicitly-pinned-scoped-snapshots) retained 4/4 stock goals and reached 4/4 newly covered sand goals in the owned simulator. Explicitly choosing the older file and pin reproduced its trajectory. | This is limited to the tested appearance scope. It establishes neither an active strategy registry nor automatic promotion, general transfer, or reliable upgrades across actual game sessions. |

### P0: run the operator retests

Use the [native retest protocol](native-stabilization-retest.md): note the
exact tested build and use the reviewed checkout for an unreleased feature.
Run the disposable adapter fixture and start with capture-only preview of the
intended window. Follow the production
authorization, freshness, focus and stop checks before sending any input.

1. **[Marble Age #183](https://github.com/freeDom-/cv-play/issues/183)**:
   In the ordinary dashboard, retest a reversible local menu route with the
   left-click-only profile, the separately authorized local model/screenshot
   request, and exact revalidation first. Do not use a test-only veto.
   Observe arrival and return, not just HTTP success or OS click admission;
   also check that stopping during a pending request produces no late input.
   [#272](https://github.com/freeDom-/cv-play/pull/272) reached the board with
   a test-only guard and advanced three confirmed turns across separate runs;
   it did not qualify ordinary navigation or sustained play.
2. **[Roguelike #184](https://github.com/freeDom-/cv-play/issues/184)**:
   Keep the same original game, keyboard-only profile and capture crop.
   Complete an opted-in Explore run, restart the dashboard process, then
   reauthorize and complete another opted-in run. Verify actual movement,
   matching prior evidence and eligible hints separately. Complete a
   nonempty opt-out run and use a later opted-in reading to check that it
   added nothing. Repeat with an opted-in interruption after at least one
   reported action, then collect a follow-up reading. Keep the
   [summary downloads](native-explore-retest-summary.md) in order; they
   cannot prove the restart, scope equality, unchanged per-key contents, or
   delivery. [Objective labels](discovery-mechanics.md#attach-an-operators-visible-objective-label)
   are optional for complete indexed Explore/Learn recordings, not for Model
   Play or sanitized downloads.
3. **[Windows paired-probe draft #243](https://github.com/freeDom-/cv-play/pull/243)**:
   Separately qualify the [draft branch's disposable Windows fixture](https://github.com/freeDom-/cv-play/blob/9533727c939bfdac369417c8dd5f1e56038e0ac5/docs/windows-worker-paired-probe.md#interactive-windows-qualification-fixture).
   Check exactly one fresh authorized tap and the fixture-side down/up and
   terminal pair record; no authorization must refuse. For the lost-target
   check, close the original fixture during countdown and keep its original
   HWND, never substituting another valid window. A generic adapter fixture
   pass does not qualify this timing probe, and neither fixture qualifies a game.

Keep raw recordings and screenshots private. Report missing evidence as
unmeasured, not passed or failed. Wayland consent, desktop pixels and input
remain separate qualification work.

## Historical development notes

Baseline: PR #5 merged into `main` at `89811a0bd9dfc8ead1ae91147ab68f685be11782`; its reviewed PR CI passed. The merged push CI was in progress at the initial check. The checked-out tree matched the merged tree; baseline local regression suite: 91 passed, three Docker tests skipped (no local daemon).

## Milestones

- M1 and M2 merged: persistent visual learning, controlled experiments, two reference environments, declarative champion evaluation, recording and trial recovery.
- M3 in progress: staged generated Python, immutable tool registry, explicit fixture approval, local Docker isolation, bounded repair with separate holdout validation, workflow audit and paired reference benchmarks (PR #3–4 merged). PR #5 extends the action contract and the model-driven Windows path; this increment connects generated tools to that contract.
- M4–M6 planned: automated learning management, practical gameplay/UI and advanced learning.

## This increment — universal actions, first stage

- Opt-in action contract v2: timed holds, two/three-key nonmodifier chords, normalized pointer move/click/scroll/drag; per-session allowlists, bounded duration and scroll amount, strict validation. Legacy keyboard decisions remain accepted. No persistent input-down state or blind sequences.
- Broker checks advertised environment capabilities and observation freshness, including capture geometry. Model receives capability limits; key-only Python tools, declarative skills and controlled reference experiments retain their existing contract and approvals.
- Windows adapter: bounded holds, reverse-order key release, interruption-aware waits, optional DPI-aware client-area capture and hit-tested pointer positions; release mouse button on interruption. Explicit mouse button allowlist. No guarantee against global OS input races, overlay capture, application crashes or abrupt process termination.
- Evidence and session logs retain legacy key labels for taps and canonical extended-action labels, structured proposals and geometry for new actions. Extended evidence is not promoted as a key-only skill.
- Local regression suite: 85 passed, three real Docker tests skipped without a daemon. The new action tests cover validation, broker integration, legacy compatibility, interrupted chords and drags, pointer geometry and authorization using mocked Windows calls. Interactive Windows behavior and real LLM endpoints remain unverified.

## Remaining priorities

1. Finish M3: interactive Windows validation, action sequences with explicit re-observation/cancellation, controller support, extended declarative skills, stronger isolation and external cleanup. Composable tools and benchmark-gated promotion remain open.
2. M4: model-driven experiments, automatic reward discovery and validation, curricula, durable resumable training jobs, rollback and global artifact quotas.
3. M5: endpoint capability negotiation, UI, hierarchical planning and independent real-game benchmarks.
4. M6: validated simulation, RL, imitation/self-play, transfer learning, reactive inference and isolated workers.

All three fixtures are small and deterministic. Different image hashes or seeds do not demonstrate statistically independent game behavior. The application remains an experimental CLI, not a universal game-playing system.

## PR #5 review fixes

- Original PR #5 CI passed all five jobs, including Docker integration. The review adds six regression tests: 91 passed locally, three Docker tests skipped without a daemon.
- Pin the authorized window's process/thread identity, enforce owner-thread observation, action and close, and fail if thread DPI restoration fails. These checks reduce window-handle reuse and concurrent lease-release risks, not all OS-level races.
- Preflight every chord key and sampled drag target before injecting input; recheck pointer position and target during button-down waits. Attempt all key releases even if one raises and latch stop on release errors.
- Reject impossible hold/chord capability declarations, include result geometry in logs, and check observation age immediately before dispatch for every action source. Windows capture timestamps now begin before the capture operation.
- Existing tool approvals and profile formats are unchanged. Actual Windows input and real LLM integration still require interactive validation; updated CI must be checked separately.

## PR #6 — capability-scoped Python tools

- Separate `screenshot-action-v2` contract and runner policy, with immutable source identities and existing key-v1 approvals preserved. Exact authorized keys/action kinds/buttons are pinned to validation and approval; changed scopes or generations fail closed.
- Stage or generate v2 code, independently validate structured action fixtures, explicitly approve, inspect, invoke and benchmark through the CLI. The broker still validates proposals, freshness, geometry, scope and approval before execution. No new native input privileges are granted to Python.
- Third synthetic fixture `TargetPuzzle` requires click, hold and drag. Mocked runtime playback scored 3/3 with zero model calls; paired benchmark reached terminal on all four reserved seeds with score 3 versus empty baseline 0. A repository-owned fixed test source also passed the runner protocol test. No automatic promotion.
- Local regression suite: 99 passed, four real Docker tests skipped without a daemon. The new Docker integration case exercises actual action-v2 fixture validation and playback in CI. Real model generation, native Windows input/tool execution and independent real-game generalization remain unverified.
- Next: action-v2 refinement and declarative skills, tool composition, benchmark-gated promotion, durable training jobs and model-driven experiment scheduling. Maintain the existing isolation boundary and verify real container execution before merging.

## PR #6 review fixes

- Original PR #6 CI passed all five jobs, including the dedicated real Docker integration job. After review: 103 local tests passed, four Docker tests skipped without a daemon. Updated CI remains to be verified.
- Require representative fixture coverage for every enabled extended action kind and every authorized click/drag button pair before starting validation. Previously approved action-v2 tools lacking this coverage require revalidation; sufficiently covered action-v2 approvals and current key-v1 approvals are retained. Historical source and reports are preserved.
- Enforce the approved capability scope in both paired benchmark arms and check approval after the final capability read before dispatch. Four new regression tests cover these changes. Scope coverage is not exhaustive and real model/native Windows testing remain outstanding.

## PR #8 — action-v2 refinement

Baseline: PR #6 merged into `main` at `8bf3b9de7762c34d6810e6210f354683a0dc8e35`; reviewed PR CI passed. The merged tree was verified locally, with 103 tests passed and four Docker tests skipped. Merged push CI was not yet reported at the initial check.

- Extend the shared bounded refinement loop to action-v2 with an immutable contract and exact capability scope. Both development and holdout fixtures must independently cover the scope and have disjoint decoded frames. Development feedback only; final holdout failure stops the run, and existing approvals cannot be invalidated by refinement.
- Reuse the same audit, repair limits, repeated-source detection and fail-closed execution behavior for both contracts. Action-v2 repair requests include structured action examples and the scope; replacements remain unapproved until explicit independent validation and approval. No schema or runtime policy changes.
- `tool-refine --capabilities scope.json` selects the extended-action runtime; existing key-v1 commands remain compatible.
- Local regression suite: 112 passed, five Docker tests skipped without a daemon. The new end-to-end mocked-runtime regression repairs a candidate, validates it, explicitly approves it and benchmarks 3/3 objectives across all reserved seeds. A new real Docker test begins with a syntax error and exercises refinement and playback; updated CI must verify it. Actual LLM and native Windows behavior remain unverified. Synthetic fixture variants do not establish unseen-game generalization.
- Next: extended declarative skills, tool composition, benchmark-gated promotion and persistent training jobs. Interactive Windows testing and stronger isolation remain priorities before enabling live Python tools.

## PR #8 review and integration

PR #7 was merged into main at `d0769c42d24927ab0237cf475eebd5fc50d0041e` and the main push CI passed. PR #8's original five CI jobs passed (including real Docker refinement), and its original source reproduced 112 passed / 5 skipped locally. PR #8 is reconciled with merged main, retaining the profile model configuration, bounded HTTP retries/deadlines, per-request accounting, composite key skills, persistent seed reservations, paired initial-frame checks, and champion rollback. Both tool contracts retain immutable source, exact scope where applicable, development/holdout separation and explicit approval. The merged refinement loop audits physical HTTP attempts for either contract, including failures; max-repairs continues to bound logical repair calls. The CLI test uses the new configuration path and covers explicit and saved model settings. Additional regression cases cover HTTP retries, failed repairs and configured benchmark seeds. The combined source requires a fresh CI run; direct Git access and local Docker were unavailable for combined local verification. No runtime policy or approval migration is introduced by this integration.


## Extended declarative action skills — next milestone after PR #8

Baseline: PR #8 merged into main at `a2ec2a0abb28ce9d36902a6631543f77fcfacc78`. Its final CI and merged push CI passed, including all five real Docker integration cases. The preceding combined regular suite had 133 passing tests.

- Add v3 declarative skills (one bounded extended action and 1–16 conjunctive pixel predicates), preserving both legacy key schemas and existing Python tool contracts/approvals. No database migration. Older versions cannot interpret v3 skills; back up profiles before downgrade.
- Model decisions can propose a matching extended skill; the episode engine stores evidence only for matching predicates/actions, filters skills by authorized capabilities, arbitrates distinct full actions and uses the same freshness and dispatch guards. Existing native-evidence qualification, paired benchmark gates, immutable champion versions and rollback are reused.
- Enable TargetPuzzle training, champion playback and resettable one-action experiments. The offline policy samples finite generic actions, without access to the hidden control mapping. It does not learn continuous coordinates or generalize to arbitrary games.
- New regression coverage checks schema validation, evidence provenance, conflicts, capability restrictions, persistence, offline learning and CLI/experiment integration. Combined CI must verify the new branch; no local Docker or interactive Windows validation is available.
- Next: bounded composition of validated tools and skills, benchmark-gated Python champion selection, persistent training jobs and autonomous experiment scheduling. Real endpoint testing, real-game benchmarks, stronger isolation and Windows validation remain open.


## Adaptive visual action discovery — after PR #9

Baseline: PR #9 merged at `3b01bbe2254010c4792d3bc2e5b2f50e9cb90f79`; merged push CI passed. The review restored structured actions in persisted history and filtered experiment proposals to the authorized scope.

- Add a bounded adaptive offline policy using thumbnail color regions, progressively finer spatial samples and intermediate hold/drag durations; interleave action families, remember direct native outcomes and stop when state/trial budgets are exhausted. No game-specific mapping, runtime approval changes or external calls.
- Add an independent MarkerPuzzle fixture and expose it in train/play/experiment and approved reference tool workflows. Keep existing defaults intact; `--explorer` allows comparative finite/adaptive runs on fresh profiles. Reuse the native evidence gate and immutable champion playback.
- Regression tests specify identical finite/adaptive training settings, frozen replay, proposal authorization, state/trial bounds, native reward provenance and CLI scope/profile isolation. New CI must verify these assertions; local checkout and Docker are unavailable in this environment.
- Remaining: independent held-out mechanics, moving targets and relative skills, durable training/search jobs, model-driven experiments, tool composition and benchmark-gated Python champion selection. Real endpoint and supervised Windows execution remain unverified.


### PR #10 review

- Original PR CI passed all five jobs: 155 regular tests passed, five Docker cases skipped in the regular test job; the separate real Docker job passed all five cases.
- Balance drag enumeration across paths, durations and buttons; alternate visual and fallback paths. Include detected region positions/colors in trial signatures, cache the last screenshot signature, and decline new fixed-probe skill proposals when observed layouts alias all probes. This does not add relative-coordinate skills or retroactively invalidate persisted skills.
- Three regression tests cover early drag diversity, equal-probe layouts with different target positions/colors, and exhaustion of all 256 trial proposals. Updated CI must verify the combined source. Local Git checkout remains unavailable (DNS), and native Windows/real endpoint integration remains unverified.


### PR #10 second review

- The first review CI reported 157 passing tests, one failure (early drag path diversity), and five skips; the real Docker job passed. Remaining platform jobs were cancelled after the failure.
- Preserve the original early-diversity assertion. Give up to three distinct paths a baseline trial before diagonal parameter enumeration; retain the bounded interleaving and exclude duplicate baseline trials. Use supported Pillow pixel access instead of deprecated `getdata()`.
- Add twelve parameterized schedule cases covering empty and small path/button sets, full Cartesian coverage and uniqueness. An isolated local check of the scheduling functions passed 18 combinations, including larger path sets; the reproduced early interleaving yielded nine drag proposals spanning three paths, three durations and three buttons. Full repository tests and native/real endpoint verification remain unavailable locally; updated CI is required.


## Relative visual skills — after PR #10

Baseline: PR #10 merged at `04c1c89a581d3f6437e36b354830aeb54f0c7d46`; reviewed CI passed 170 regular tests and all five Docker cases. Add bounded v4 click/drag anchors, shared locator, resolved-action arbitration and evidence qualification, plus a seeded anchor fixture and an opt-in relative explorer. Tests cover schema, ambiguous/missing anchors, scope, persistence, CLI experiments and frozen replay on unseen positions. No database or sandbox migration. New CI must verify the combined source; real endpoint and native Windows behavior remain unverified.

Review: preserve mixed skill ordering during matching and compaction; confirm a thumbnail representative still has the expected quantized color at the original sampled pixel, and count unresolvable matching regions as ambiguity rather than silently ignoring them. Add regression tests. Reviewed CI required before merge.

## Dynamic visual reference — after PR #11

Baseline: PR #11 merged at `1d9bde3`, reviewed CI 184 regular tests and all five Docker cases passed. Add a seeded multi-stage reference with distractors and relocation after attempts; extend the relative explorer with bounded native-outcome memory keyed by a heuristic color multiset. The frozen benchmark tests unseen layouts and two objectives with no model calls. Context aliases remain possible; this does not establish semantic recognition, continuous tracking or real-game generalization. New CI required.

Review: reuse the already-detected regions for relative signature computation, enforce the absolute-state action budget before further proposals, and cover proxy outcomes plus narrowed capability scopes. No changes to the execution broker or promotion gate.

## Persistent exploration — after PR #12

Baseline PR #12 merged at `ffece10`, reviewed CI 187 regular tests and all five Docker cases passed. Add opt-in persistent adaptive/relative trial memory with exact scope isolation, strict bounded JSON reconstruction and atomic evidence+trial writes. No pickle or executable state, no automatic live use; full episode/job recovery remains next. New CI required.

Review: bind a successfully restored explorer to its selected environment, reject a different profile or capability scope before observation, bound stored row sizes before decoding, and verify that a failed memory write rolls back its evidence transaction. Add three regression cases.

## Durable training jobs — after PR #13

Baseline PR #13 merged at `1d1ba14`, reviewed CI 194 regular tests and all five Docker cases passed. Add synchronous offline training jobs with pinned config, exclusive claims, persistent iteration checkpoints, pause/cancel and explicit recovery. Committed outcomes survive restart; an interrupted iteration retries with fresh seeds and retains prior evidence/promotion. This is iteration-level recovery, not exact mid-episode resume or parallel workers. New CI required.

Review: prevent a queued-to-paused race from implicitly resuming a job between CLI iterations, bound the raw goal string and verify checkpoint continuity. Add two regression cases. Iteration checkpointing is deliberately separate from already committed evidence and champion records; explicit recovery is required after a crashed worker.

## Automated hypothesis lifecycle — after PR #14

Baseline PR #14 merged at `0cef42f`, reviewed CI 200 regular tests and all five Docker cases passed. Add autonomous scheduling and lifecycle classification for recorded model/offline visual hypotheses, bounded trial execution and deduplication, including unverified and contradicted proposals. Tests remain resettable one-action trials and never promote a champion. New CI required.

Review: skip already-scheduled hypothesis IDs before consuming a discovery limit, make repeated scans return only new IDs, bound status listings and test successive one-item discovery batches. Only the latest 100 distinct evidence proposals are scanned per invocation; hypothesis results remain separate from promotion.

## Independent turn-based game — after PR #15

Baseline PR #15 merged at `2b03a29`, reviewed CI 204 regular tests and all five Docker cases passed. Add TicTacToe as an independent visual board-game adapter with seeded opponents, native legal/illegal outcomes and terminal win/loss/draw. Integrate with generic training, durable jobs, experiments and reference tool workflows. Rules stay inside the adapter. Strategic learning and credit assignment remain open; the fixture validates the environment contract, not universal mastery. New CI required.

Review: align cell mapping with screenshot pixel coordinates, reject clicks on rendered grid lines without an opponent move, centralize CLI game choices and derive extended-action availability from factory capabilities. Clarify that default evaluation seeds are not exhaustive for randomized games. Added grid-line regression.

## Composable declarative plans — after PR #16

Baseline PR #16 merged at `ea65b69`, reviewed CI 210 regular tests and all five Docker cases passed. Add bounded ordered plans with v1–v4 skills, whole-plan scope validation, fresh observations per step, native reward/visual postconditions, fail-closed execution and paired frozen reference benchmarking. No learning or promotion from plans, no live CLI activation. New CI required.

Review: require a pending step with matching observation geometry/hash and exact executed action before advancing; reject duplicate JSON fields in plan files and alternate paired benchmark arm order with explicit version/scope/seed reporting. Added cursor and parser regression tests.

## Benchmark-gated policy selection — after PR #17

Baseline PR #17 merged at `e4926e2`, reviewed CI 217 regular tests and all five Docker cases passed. Add immutable selected-policy versions and audit runs spanning frozen skills, plans and already-approved tool snapshots. Evaluate on paired native-reward seeds, preserve incumbent on ties, require terminal completion and no per-seed regression. Recheck tool approvals at selection/playback; no automatic approval or live execution. Explicit manual reset to declarative champion is available. New CI required.

Review of PR #18: rotate benchmark arms per seed, filter discovery by runtime image, record scope and protect concurrent promotion and approval-generation changes.

## Offline reward discovery — after PR #18

Baseline PR #18 merged at `2b8f1c9`, reviewed CI 221 regular tests and all five Docker cases passed. Add native-labeled offline transition classification, development-only fitting, disjoint holdout validation and immutable visual-proxy reports. No automatic objective activation, terminal inference or reward-driven promotion. New CI required.

Review: enforce cumulative frame-read limits, leave terminal status unknown, and test decoded-image leakage across alternate PNG encodings, byte budgets and CLI report roundtrip.

## Hierarchical planning — after PR #19

Baseline PR #19 merged at `325ab16`, reviewed CI 229 regular tests and all five Docker cases passed. Add bounded hierarchical subgoals with mutually exclusive observation-selected alternatives, catalog-only model plan proposals, immutable snapshots, guarded replay, benchmark and policy selection. No arbitrary model-defined actions, live activation, recursive planning or automatic recovery after a failed action. New CI required.

Review: enforce roundtrippable expanded JSON size and pinned capabilities; align selected-policy evaluation/playback with 32-step hierarchy budget. Add regressions for missing branches, partial failure, full-length benchmark, and explicit generation authorization without action execution.

## Roadmap increments #21–29

Reviewed and merged baselines: #21 `be3449d` integration diagnostics; #22 `d049818` independent benchmarks; #23 `9196b2e` visual perception; #24 `9e3935f` temporal analysis; #25 `18e293b` trajectory learning; #26 `2452a67` multi-action experiments; #27 `881a561` recovery; #28 `fd63c77` autonomous training; #29 `8f1fdf1` reactive scheduling. Each passed its five-job reviewed CI matrix. See [roadmap](roadmap.md) for individual acceptance gaps.

## External environment integration — PR #30

Optional pinned Gymnasium library with three whitelisted offline tasks, pixel-only adapter, scoped credit policy persistence and paired independent seed evaluation. Dedicated actual-dependency CI must pass before merge, including improvement on deterministic FrozenLake. Taxi and MountainCar are smoke-tested only. No desktop automation result, generalization to unseen maps, or automatic champion promotion is claimed. Native interactive desktop and actual model quality require operator validation. See [external games](external-games.md).

## PR #31 — Versioned learning algorithm registry

Introduce trusted built-in versioned algorithm descriptors and typed decision/feedback protocols. Route CLI exploration, persistent exploration construction and trajectory-credit construction through the registry without changing existing storage IDs, CLI selection, broker, promotion or native reward semantics. Registry entries are not executable plugins; no user-controlled imports. Add factory and compatibility regression tests. Final reviewed CI is required; external vision and interactive Windows validation remain open.

## PR #32 — Persistent experience replay

Versioned, environment and action-scoped replay imports completed offline training sessions with matching SQLite evidence, actual RGB frames and verified hashes. FIFO whole-episode eviction, bounded logical bytes/transition count, native-only deterministic transition sampling. Explicit import avoids silently retaining additional screenshots; legacy, live, external and evaluation recordings are not admitted. No automatic replay-driven training or champion changes yet. Reviewed CI required.

## PR #33 — Immutable credit-policy checkpoints

Content-addressed, scope-bound frozen credit values with bounded registry, checksum validation, explicit compare-and-swap selection/rollback and checkpoint-specific evaluation. No training rewind, executable deserialization, external checkpoint imports or automatic champion promotion. Exact mid-episode resume and neural optimizer state remain future work.

## PR #34 — Independent benchmark v2

Dedicated visual relay fixture with disjoint randomized layout ranges and a two-stage holdout mechanic; training only sees train and development seeds. A pinned frozen policy manifest and scratch-only evaluation compare empty, random and candidate arms on paired resets. Public holdout tests measure bounded transfer, not secret-test or arbitrary-game generalization.

## PR #35 — Integration validation framework

Operator-run structured diagnostics with synthetic local capture/decision/dispatch latency, synthetic vision and decision-contract endpoint requests and explicitly authorized native Windows captures with an optional single human-selected test tap. Reports distinguish passed, failed, unsupported and not-requested checks. No native frames are uploaded, no input delivery or game-learning success is inferred, and CI uses mocks rather than real interactive desktops or paid endpoints.

## PR #36 — Optional trainable visual neural policy

Trainable RGB convolutional encoder and discrete key head, optional CPU/CUDA PyTorch, explicit supervised warm start on positive native replay transitions, canonical non-executable content-addressed weights, paired frozen evaluation against initialized and random policies. No DQN, automatic champion promotion, live input or independent unseen-layout generalization claim. CPU dependency CI required; GPU performance remains unverified.

## PR #37 — Deep Q-learning on native replay

Bounded DQN updates use native reward transitions only, a periodically synchronized target network, seeded epsilon-greedy exploration and terminal-aware bootstrapping. The dedicated delayed-reward chain uses reserved train seeds and a fresh profile; immutable checkpoints are evaluated on public development or holdout layouts in temporary profiles. GPU performance and general game mastery remain unverified. Optimizer and exact mid-run resume are not implemented.

## PR #38 — Parameterized-action actor-critic

Optional shared pixel encoder, actor logits and critic value estimates. A versioned finite catalog contains capability-authorized key taps, normalized point bins, holds/chords, moves, clicks, scrolls and bounded drags; on-policy updates use complete native trajectories, generalized advantages, a fixed exploration floor and a native-positive auxiliary objective for this dense-reward fixture. Initial pure policy-gradient CI failed; the learning acceptance criterion was retained. Dedicated click-then-hold benchmark uses disjoint public seed/layout ranges and frozen evaluation. Finite bins are not continuous coordinate or duration optimization. No live input, self-play or automatic promotion.

## PR #39 — Recorded demonstration imitation

Explicit operator-supplied action sequences or frozen agent checkpoints are executed in reserved offline fixtures through the existing broker. Only complete positive native trajectories without negative feedback are admitted; frame hashes, action labels, seed/split identity and evidence are checked. Behavior cloning uses training sessions only, reports development accuracy separately, and evaluates immutable policies on public holdout layouts. Operator sequences are not live human input recording, and a teacher's prior training history is not verified.

## PR #40 — Frozen-generation two-player self-play

Independent visual two-player take-away fixture, two-role local match broker, native zero-sum terminal outcomes, on-policy candidate updates against frozen prior promoted policies, immutable generation records, development-only role-balanced head-to-head and random-baseline promotion gate, read-only public holdout tournaments. No holdout-based promotion, arbitrary external game self-play, optimizer resume or claim of universal mastery.

## PR #41 — Session-local visual identity tracking

Conservative local or supplied semantic scene associations using label/color/area, motion prediction, mutual-nearest separation, bounded missed observations and explicit ambiguity. Recorded-session analysis validates ordered events and hashed RGB screenshots and never dispatches input. Stable IDs are hypotheses, not certified semantic identities; occlusion and crossing ambiguity can cause abstention or new IDs. A layout-independent descriptor-count representation supports future learned mechanics.

## PR #42 — Autonomous visual objective candidate discovery

Reserved offline reasoning relay explores bounded key sequences through the normal broker. Native-labeled verified screenshot transitions yield descriptor-count appearance/disappearance/presence candidates. Training-only selection and development-only acceptance measure precision, recall and specificity; frozen content-addressed artifacts evaluate on public holdout layouts. Confidence is empirical balanced accuracy, not a causal probability. No inferred cue replaces native reward or authorizes promotion.

## PR #43 — Empirical visual world model

Learn action-conditioned categorical transition, reward and terminal distributions over bounded descriptor-count state features from verified native training observations. Abstain on unknown, low-support or ambiguous consequences. Immutable scoped model artifacts and paired independent development/holdout metrics report coverage, joint/component accuracy, empirical confidence and reward error. Predictions are not native game rewards or action authority; finite state abstraction can alias hidden game state.

## PR #44 — Generated declarative simulator

Compile a frozen learned world model into a reachable, bounded finite transition graph with explicit support/confidence, simulated reward provenance and abstention on unknown edges. Validate individual predictions and multi-step simulated trajectories against actual reserved native observations. A separate public holdout run measures independent layout transfer; development is reused for world and simulator gates. No executable imports, live game inputs, native Outcome objects or automatic policy promotion.

## PR #45 — Receding-horizon planning and curriculum

Bounded positive-terminal search over validated simulator edges; recompute plans on actual visual state, compare native action feedback with predicted consequences, block failed edges and recover only within a fixed budget. A two-level curriculum schedules an observed intermediate subgoal then a complete task, advancing or regressing from actual native returns and observed outcomes. Development and holdout compare real native performance with paired random controls. The finite reference fixture does not establish general strategic planning; curriculum scheduling does not update neural weights and no simulated reward enters native training or champion promotion.

## PR #46 — Shared candidate-only knowledge library

Explicitly export exact historical declarative champion snapshots from supported offline profiles into a separate bounded content-addressed SQLite library. Entries retain source environment, capability scope, source version and snapshot digest. Search checks the target action scope and current visual predicates, and never modifies a game profile or dispatches input. Export does not certify target applicability or retain native reward authority. Raw recordings, secrets, generated code and neural checkpoints are not copied.

## PR #47 — Controlled cross-game skill transfer

Validate capability-compatible source candidates in an independent transfer reference game's initial click objective with larger irrelevant objects, comparing with the existing relative learner trained from scratch under the same eight-action budget. Frozen development and public holdout runs measure native reward and abstention. This is one subtask, not full-game transfer; no transferred reward or champion promotion.

## PR #48 — Isolated parallel rollout workers

Spawn bounded independent processes for deterministic native training rollouts in the neural chain fixture. Every episode owns its profile; the parent verifies recorded frames, seed assignments, action sequence and native provenance. An atomic completion manifest is emitted only after all workers exit successfully. Serial/parallel benchmarking measures actual elapsed time with identical seeded action sequences, without a speedup guarantee. No shared learner or automatic profile merge.

## PR #49 — Shared batched neural inference

A single frozen scoped neural checkpoint serves up to four spawned offline environment workers through bounded synchronous requests and microbatches. Parent verifies served action/frame identities and deterministic native outcomes; each episode owns its profile. Report batch sizes, queue time, inference time, throughput and exact single-vs-batch action trajectory equivalence. CPU/CUDA selection is explicit; actual GPU throughput remains unverified. No optimizer updates or live inference.

## PR #50 — Bounded algorithm and hyperparameter tuning

Collect one verified native training dataset using isolated workers, then fit four frozen neural candidates: native-positive supervised warm start and DQN, each at two fixed learning rates with equal optimizer-step budgets. Select only on paired development performance, requiring strict improvement over both initialized and random controls; ties use step count and fixed config order. Revalidate stored development results and dataset/checkpoint lineage before evaluating only the selected policy on public holdout. A failed gate does not promote or fall back to another holdout candidate. Search is bounded and not a universal optimizer; exact optimizer recovery and hardware-specific scaling remain open.

## PR #52 — Bounded asynchronous capture

A single-slot latest-frame mailbox allows independent consumers to skip outdated frames. Equal digests refresh capture identity and timestamp, not action authority. Capture sources are constructed, used and closed on one worker thread; failures wake consumers and shutdown timeouts are explicit. The offline clock-driven diagnostic `cv-play capture-demo --frames 20 --interval-ms 50 --consumer-ms 100` reports capture latency, frame age, duplicate and skipped frames, and throughput. No action dispatch, live Windows capture thread, model calls, recording or promotion. Native capture cancellation and hybrid gameplay integration remain future work.

## PR #53 — Hybrid real-time gameplay foundation

One bounded asynchronous reasoning callback and a fast local skill path share immutable frame identities. The environment stays on its owner thread. Exact frame/geometry, action generation, freshness, cancellation and authorization checks precede dispatch. Conflicting simultaneous proposals abstain. Offline API only, with bounded request budgets; no native desktop CLI activation, neural updates, model gateway configuration or learning promotion. A blocked callback cannot be forcibly interrupted by Python and shutdown reports this explicitly.

## PR #54 — Supervised sequences and bounded controller contract

A trusted operator can supply up to sixteen fixed visual skills, all pre-authorized; each step requires two fresh identical captures and a matching predicate. Cancellation, deadline, terminal and changed geometry stop execution. Separate controller command and scope contracts bound buttons, normalized analog axes and pulse duration; a trusted driver must check focus and authorization, and neutralization is attempted after every injection. No native controller driver, model-generated sequences, or automatic learning is enabled. Hardware and native desktop validation remain outstanding.

## PR #55 — Independent cooperative stop watchdog

A spawned process monitors owner-written heartbeats in a private temporary directory and latches an existing stop-sentinel contract on timeout, parent exit or failure. A dead monitor fails closed in the owner. `cv-play watchdog-demo --timeout-ms 500` performs fault injection without input. The watchdog has no OS input authority and cannot guarantee key release after a hard process kill; native adapter integration and interactive validation remain separate.

## PR #56 — Supervised native hybrid integration

Opt-in native Windows hybrid playback uses the existing foreground/identity/lease/F12 checks, scoped local catalog or optional separately authorized endpoint, independent owner-heartbeat watchdog, exact frame and generation verification and bounded recording. Visual objectives are diagnostics only; unknown native rewards remain unknown. Actual endpoint, Windows input, native controller drivers, live human demonstrations and autonomous native learning are not validated or claimed. The owner thread cannot interrupt a blocked native call, and the watchdog does not force-release OS inputs after a hard crash.

## PR #57 — Common offline learning orchestration

A dedicated SQLite run pins algorithm, fixture, episode budget, seed and device. Trusted relative relay, DQN and actor-critic adapters train in isolated candidate profiles. Separate atomic phase claims run training, development and explicitly authorized holdout; a rejected candidate cannot advance to holdout. The existing relative training may create its internal champion, but the orchestrator never promotes across profiles. Interrupted or failed claims are not silently retried. No arbitrary game or native desktop training, cross-game score comparisons or exact optimizer resume.

Example: `cv-play --profile .cv-play/run learning-create --algorithm relative --episodes 8`, then `learning-advance` twice, `learning-status`, and only if accepted `learning-advance --holdout`.

## PR #58 — Numeric DQN optimizer recovery foundation

Content-addressed canonical JSON bytes capture online/target weights, Adam moments and step, learning rate, action scope, seed, update count and local sampling RNG. Restore verifies checksum, pinned CPU runtime, bounds, parameter names/shapes and exact roundtrip; no pickle. Tests compare uninterrupted and resumed optimizer updates across target synchronization. CPU update-boundary equivalence only: caller must supply identical subsequent verified replay batches; a bounded atomic SQLite slot pins a dataset digest and completed update cursor with compare-and-swap. Whole-episode recovery, actor optimizer and CUDA equivalence remain future work.

## PR #59 — Iterative isolated rollouts and shared learner

CPU DQN rounds collect verified native random trajectories and, after the first round, trajectories from the prior frozen checkpoint through shared batched inference. The parent replays and validates each manifest, retains bounded accumulated replay, updates one learner and saves a dataset-scoped durable optimizer boundary per round. Development-only selection uses paired native metrics; no holdout is used or promotion performed. `cv-play --profile .cv-play/iterative iterative-train --rounds 2 --episodes 8 --updates 16 --workers 2`. This is a bounded neural-chain reference implementation, not continuous live training, cross-game replay or automatic recovery of incomplete round collections.

## PR #60 — Development-guided autonomous declarative skill refinement

Run up to three independent bounded reference attempts, recording native training outcomes and deriving positive-only declarative candidates. An explicitly authorized vision model receives only training screenshots and development aggregate feedback; default local exploration needs no network. Frozen paired development metrics select one candidate; the separate read-only holdout command verifies lineage and does not call the model or refine. `cv-play --profile .cv-play/refine skill-refine-train`, then `skill-refine-evaluate ARTIFACT`. No Python tool approval, live learning, or promotion. Actual vision-provider quality remains unverified.

## PR #61 — Adaptive curriculum and candidate strategy selection

On the same independent target game, compare adaptive and relative explorers and optionally a candidate-only source library augmented relative explorer. Two bounded training rounds advance from a one-action objective to the full task using native returns, with fallback on repeated failures. Imported skills must earn target-native positive evidence; separate phase catalogs use only preceding positive native feedback to avoid ambiguity between objectives; all candidate catalogs are frozen and compared with paired empty/random controls on development. The separate holdout command rechecks selection and evaluates only the selected strategy. `cv-play --profile .cv-play/strategy strategy-train [--library PATH]`, then `strategy-evaluate ARTIFACT`. Equal episode and maximum action budgets, not equal realized action counts; no neural/declarative cross-game score comparison, automatic promotion or native desktop training.

## Application service and UI increments #63–67

- #63: Loopback-only versioned HTTP API with a per-process token, strict Host/Origin checks, bounded requests/concurrency and cooperative single-worker jobs. Fixed intermittent Windows heartbeat sharing contention with bounded retries.
- #64: Managed UUID game profiles with immutable capabilities and non-secret model metadata; packaged responsive HTML/CSS/JS with no CDN.
- #65: Durable reference training jobs with pause/cancel at iteration boundaries and explicit resume; independent bounded CPU learning phases and separate holdout authorization.
- #66: Offline and opt-in native preview/playback of frozen declarative catalogs, window identity checks, human-only JPEG preview and cooperative stop. No remote model requests from the dashboard or arbitrary browser input injection.
- #67: Read-only policy history, native-qualified candidate/evidence browser, data-only operator catalog validation and paged recording review. Referenced PNGs are checked by digest and dimensions, then displayed as derived JPEGs. Recording completeness is structural, not proof of native reward authenticity. Browser smoke test on Linux plus HTTP regression tests.

The service is a local research workspace, not a multi-user or remote-control server. Do not expose it through a proxy/tunnel. Native interactive Windows, actual controllers, provider quality and autonomous native learning still require separate validation. Jobs are not automatically recovered after a crash. Large histories are bounded, and aggregate storage retention/quotas remain future work.

## Production qualification increments #69–73

- #69: pinned build backend and clean wheel/source installation; deterministic member-content comparison in one environment.
- #70: conservative CPU/memory estimates and opt-in automatic worker allocation; explicit CUDA admission, no silent fallback or OS-level hard quota.
- #71: bounded storage inventory, verified offline backup and restore, explicit retention plan and cooperative workspace lease.
- #72: six public reference genres with frozen candidate catalogs and paired native outcome comparisons. A failed qualification is a valid result, not a promotion.
- #73: fixed HTTP read deadline, malformed header regression and bounded local API/capture diagnostics.

These are production-readiness foundations, not proof of arbitrary-game mastery or production certification. Actual GPU, interactive native Windows, physical controller, external-provider and previously unseen commercial-game qualification remain open. No automatic backup pruning, distributed scheduler or hard OS resource enforcement.

### v0.9.0 qualification result

The full six-genre reference run in [PR #73 CI](https://github.com/freeDom-/cv-play/actions/runs/48242906109/job/148094141576) completed successfully as a procedure but qualified **0 of 6** games. The frozen declarative candidates did not achieve positive terminal outcomes on the reserved seeds; the board fixture also reported initial-frame overlap. This is a negative learning result, not a software CI failure. Do not equate packaging/security checks with autonomous-game mastery.

## Adaptive learning increments #75–80

- #75: bounded structured-output fallback, validated reasoning controls and completion-budget retries, decision-schema normalization for reported gateway responses. Real endpoint retest remains outstanding.
- #76: repeated multi-algorithm public comparison with native evidence diagnostics and development-only selection.
- #77: bounded persistent novelty exploration, periodic exploitation and recent-repeat suppression.
- #78: contiguous native multi-step DQN targets and reward-prioritized replay, compatible numeric optimizer continuation.
- #79: relational visual context, bounded progress hierarchy and candidate-only source transfer with target-native values and negative-transfer suppression.
- #80: adaptive pilot/retraining selection, new public seed ranges, durable per-game boundaries, all-game replay before holdout, CLI and local dashboard.

### v0.10.0 qualification

The [reviewed PR #80 neural CPU qualification](https://github.com/freeDom-/cv-play/actions/runs/48300337104/job/148290630040) reproduced the initial six-genre v3 results with two repetitions, two pilot episodes, twelve pilot steps, a twenty-four-step full budget, optional CPU neural learners and up to four retraining episodes. **0 of 6 games qualified.** No game met the development gate in either repetition; all selected candidates came from the pilot round. PR #80 passed all seven CI jobs and merged at `a973c6b`. The release revision has a separate CI gate.

| Genre | Selected learner | Positive candidate holdout outcomes | Random comparator |
|---|---|---:|---:|
| Board | credit-v1 | 1/4 | 0/4 |
| Platformer | dqn-v1 | 0/4 | 0/4 |
| Management | credit-v1 | 0/4 | 0/4 |
| Racing | credit-v1 | 0/4 | 0/4 |
| RPG | credit-v1 | 1/4 | 1/4 |
| Strategy | credit-v1 | 4/4 | 4/4 |

These are public reference fixtures, not a statistically independent commercial-game test. The changed seeds, board fixture, learners and budgets prevent a controlled comparison with the earlier v1 result. No candidate was promoted.


## v0.11.0 and v0.12.0

v0.11.0 introduced recorded visual objective and lifecycle candidates,
supervised key-only exploration, offline demonstrations, and paired actual
external-game comparisons. See [v0.11.0 release notes](releases/v0.11.0.md).

v0.12.0 adds temporal DQN, PPO with truncated trajectory learning,
empirical model-based RL, explicitly admitted accelerated batched DQN,
and bounded development-only learning search. The reviewed #92 CI
completed all seven jobs. Its fresh reference experiment qualified **0/6**,
and all three external-game candidates had zero positive holdout terminals.
Actual CUDA tests were skipped. See [v0.12.0 release notes](releases/v0.12.0.md)
for selected configurations, native returns, budgets and caveats.


## v0.13.0 — Persistent knowledge and continual learning

PRs #94–98 passed all seven CI jobs and merged. The reviewed #98 neural CPU experiment reproduced the staged continual/fresh DQN comparisons. Neither continual candidate achieved a positive holdout terminal; no continual advantage was established. Existing six-genre qualification remains 0/6. See [release notes](releases/v0.13.0.md) for all measured stage curves, actual costs and split-overlap limitations. CPU exact resume requires the original verified source recordings; continuous resets are offline-only.


## v0.14.0 — Learning effectiveness and independent validation

PRs #100–104 passed all seven CI jobs and merged. The final reviewed #104 neural CPU job reported 130 passed and three skipped CUDA tests. In the matched longer-budget experiment both DQN arms solve Stages 4/4 at the final checkpoint, guided reaching that result earlier; Stages initial frames overlap across splits. Both reach 2/4 positive holdout terminals on Platformer. In the separate shorter transfer probe, guided solves the original and inset Stages conditions but fails the palette cycle; no positive terminal occurs on reserved Platformer. Existing six-genre qualification remains 0/6. See [measured release notes](releases/v0.14.0.md). Per-game recovery, resource admission and dashboard controls are bounded CPU research tools, not native desktop or hard-quota validation.


## v0.15.0 — Robust visual learning and extended research

PRs #106–110 passed all seven CI jobs, were reviewed and merged with identical tested trees. Reviewed #110 neural CPU CI: 156 passed, three actual CUDA tests skipped. Augmented and dueling DQN each achieve 4/4 Stages positive terminals in separate small single-seed comparisons; augmentation fails the palette cycle, and neither approach solves Platformer in these experiments. Self-supervised pretraining shows no downstream advantage. Two-seed Double versus plain DQN smoke test shows identical paired returns but strong seed dependence. Six-genre learning search remains 0/6. See [measured release notes](releases/v0.15.0.md). Extended CPU research, dashboard and CLI are implemented; maximum budgets, actual CUDA and native gameplay remain unverified.


## v0.16.0 — Learning reliability and strategic generalization

PRs #112–116 were reviewed, passed seven CI jobs and merged with identical tested trees. Final #116 neural CPU CI: 173 passed, three actual CUDA tests skipped. Dueling and plain DQN both achieve 12/12 Stages positive terminals, Double 8/12; none solve Platformer. Canonical RGB achieves 12/12 palette trace agreement but zero positives. Frontier exploration finds Workshop training positives but no holdout success. Extended six-genre evaluation produces RPG 4/8 and Strategy 3/8 positives versus random 1/8 each; all development gates fail, 0/6 qualified. No promotion. CPU timeout and bounded HTTP rejection fixes are validated. See [measured release notes](releases/v0.16.0.md); actual native desktop and CUDA remain unverified.

## v0.17.0 — Transferable representations and learning

All feature PRs #118–122 were reviewed, passed seven CI jobs and merged with identical tested file trees. Final #122 neural CPU CI: 195 passed, three actual CUDA tests skipped. Foreground-relative and canonical inputs preserve palette-cycle traces but have zero positive terminals; plain solves 4/8 original Stages episodes and none under transformed views. Multi-source reward-blind pretraining improves source embedding separation, not demonstrated playing strength. Few-shot Platformer frozen transfer underperforms scratch at 16 updates; fine-tuning ties scratch. Independent two-target transfer evaluation has zero positive terminals for every arm and no final-stage mean reward advantage. Managed local transfer validation is implemented; no promotion or native/CUDA qualification. See [measured release notes](releases/v0.17.0.md). Release #123 retains separate CI and publication gates.

## v0.18.0 — Experience efficiency and effective learning

All feature PRs #124–128 reviewed, passed all 35 pull-request CI jobs and corresponding push CI, and merged with identical tested file trees. v0.17.0 published. Integrated #128 neural CPU: 222 passed, three actual CUDA tests skipped; standalone reports reproduce the earlier measurements exactly. Success-aware replay increased positive-trajectory exposure but did not improve final holdout return. Causal action history achieved 4/4 positive Stages terminals in a single-seed study with initial-frame overlap; Platformer learning lost an untrained-control advantage. Independent adaptive exploration collected more positive training terminals but did not outperform uniform holdout rewards, with zero positive holdout terminals. Managed independent validation is implemented. No promotion or native/CUDA qualification. See [measured release notes](releases/v0.18.0.md). Release #129 retains separate CI and publication gates.

## v0.19.0 release candidate — provisional

Feature PRs #130–134 implemented and reviewed; final integrated CI, merge identities and measured results remain pending. See [draft release notes](releases/v0.19.0.md). The release gate remains closed until evidence and preceding release publication are verified.
