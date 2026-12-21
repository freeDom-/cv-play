# Visual agent learning: training-to-gameplay architecture

See [current evidence and the operator retests](status.md#visual-agent-acceptance)
for what has merged and what remains open. This page describes the targets.

## Objective and operating contract

The primary product is a visual game-learning agent that first spends time
learning a previously unknown game, then plays efficiently using persistent
knowledge and a frozen local strategy. Windows and the qualified local X11
backend are the initial native paths. Wayland feasibility remains a separate
platform workstream, not a dependency of learning development. The actual
Marble Age (#183) and Roguelike (#184) retests remain P0.

A real-game agent receives only authorized screenshots or an ordered video
stream, its own issued actions and timestamps, and optional explicitly
provided objectives/operator labels. No process memory, game internals,
privileged game APIs or hidden state are required. Registered test fixtures
may provide trusted native rewards and terminal outcomes for evaluation;
these must not leak into visual policy inputs or be assumed available in
commercial games.

Separate modes and their authorization:
- **Discover/train:** bounded exploration, optional explicitly authorized
  multimodal model requests, persistent learning opt-in, pause/resume and
  explicit per-profile action capabilities. Discover controls, screens,
  objectives, transitions and recoveries before optimizing gameplay.
- **Evaluate:** frozen candidate, no training writes, independent scenarios,
  paired incumbent/baseline comparisons, explicit task and success criteria.
- **Play:** frozen approved per-game bundle; default strict model-free
  execution, no remote calls or generated code and no learning writes.
  Lightweight local visual recognition, action-history tracking and policy
  inference are still necessary. Unexpected/ambiguous states abstain or stop.
  An independently authorized assisted mode may request model help, but
  is not counted as model-free play. Training and evaluation stay distinct.

## Architecture and data flow

    capture adapter -> bounded observation stream -> visual state encoder
         -> recognition and memory retrieval -> training planner OR frozen policy
         -> existing capability/freshness broker -> authorized action
         -> reobserve -> transition/evidence recording (training only)
         -> validation -> immutable game-policy bundle -> frozen gameplay

Reuse the existing capture regions, native visual states, control ledger,
session recordings, visual memory, mixed-action learner, causal history,
subgoal/plans, policy selection and reviewed catalogs. Do not fork a new
parallel dashboard or another standalone algorithm benchmark disconnected
from the actual live workflow. Existing CLI and profiles remain compatible.

### Training agent

One durable orchestrator manages bounded specialist roles (local routines or
model-assisted when authorized), not independent unbounded LLM loops:

1. Perception: recognize screen types (title, menu, settings, gameplay,
   pause, dialogue, end state), visible widgets, text, objects and temporal
   motion. Store crops, relative anchors and uncertainty. Unknown is valid.
2. Control discovery: inspect visible settings/help when available; propose
   scoped taps, clicks, holds, chords or drags only through the broker;
   compare before/after windows with no-action controls and repeat under
   comparable states. Distinguish menu actions from gameplay controls.
3. Mechanics discovery: build competing hypotheses for transitions, costs,
   objectives, feedback, death/reset and delayed effects; test informative
   reversible actions with bounded risk. Do not infer causation or success
   solely from animation, screen change or a model's description.
4. Strategy discovery: explore useful subgoals, compose guarded skills into
   branching plans, learn recovery and use local memory to avoid repeating
   failed probes. For turn-based tasks use a bounded learned transition
   graph/planner; for time-critical games learn a reactive local policy.
5. Validation: repeat candidate controls/skills on distinct trajectories
   and scenarios; test state aliases, alternative paths and failure cases.
   Freeze a strategy candidate, evaluate independently, then explicitly
   approve or retain the incumbent. Preserve rollback.

An episode may be a bounded native session without reset or known terminal;
do not fabricate either. Persist completed verified recording references,
with staged/incomplete data separate. For actual games use independently
specified visible success criteria and/or operator-confirmed outcome labels;
mark inferred/proxy rewards as such and never promote from them alone.
Training can use unverified descriptions to propose tests, not to authorize
actions or assert game rules. Budget model calls, wall time, actions, retries
and storage; show progress/coverage and stop safely on uncertainty.

### Per-game memory and fast retrieval

Use the existing profile database and recording store. Add versioned,
transactional, rebuildable indexes and immutable bundles; migrate explicitly.
Keep raw evidence and derived facts separate.

| Layer | Contents | Retrieval |
| --- | --- | --- |
| Evidence | timestamped screenshot/keyframes, ordered short clips or frame references, issued action and result, source/region/scope, episode ID and provenance | content-addressed artifacts, indexed episode/state/time; lazy frame decoding |
| Visual states | exact hashes, compact perceptual fingerprints, relative regions, optional local embedding and short action/frame history; screen labels and aliases | exact index first, bounded candidate lookup/verification; cache hot states |
| Control knowledge | contextual action and observed effects, repeated support, contradictions, no-action baseline, scope and confidence/evidence links | indexed by state/context and capability; rank supported hypotheses, never silently resolve conflicts |
| Transition graph | state/action/outcome edges, counts, latency, alternate outcomes, failure/recovery and goal tags | adjacency index by state/action; bounded local search |
| Skills | visual preconditions, parameterized actions, postconditions, timeout, failure path and evidence | indexed by state/goal, immutable version and scope |
| Strategy | frozen state recognizer, approved skill graph/compiled policy, optional small local neural checkpoint, fallback/abstention rules | load once per session, bounded in-memory decision path |

SQLite indexes and bounded LRU caches first; add local vector similarity
only after measured retrieval benefit. Embeddings are not semantic identity;
exact/approximate matches must pass context, scope and ambiguity checks.
Use content hashes for evidence deduplication (never count copies as
independent support), quota-aware retention, pinned evidence for approved
bundles, atomic import/commit, crash recovery, schema versions and safe
migration. Never silently delete evidence or mutate a frozen policy.
Keep per-game scope (game/profile, capture geometry, action contract, encoder
version); cross-game transfer remains candidate-only and must be retested.

For screenshots: before/after and optional temporal context, preserve original
capture age. For video: bounded ring buffer, timestamped sampled keyframes,
change-triggered windows and optional short clips around actions; retain
motion/history without storing every frame indefinitely. Drop stale frames,
preserve ordering/gaps, bound memory and backpressure. No assumption of
real compositor PTS semantics. Exact hashes are for evidence; perceptual
recognition and context are for decision candidates.

### Model-free runtime

Load one approved bundle and verify version, evidence, encoder/capability
compatibility and scope. On each fresh observation resolve state locally;
choose an approved guarded skill or run a compact local policy. Use bounded
planning only where game pacing allows; reobserve between actions and check
postconditions. Maintain bounded history and action deadlines. Missing,
ambiguous or out-of-distribution states stop/abstain; no implicit LLM,
permission expansion, or unchecked input. Keep inference fast by precomputing
features/indexes in training and loading only the hot strategy at runtime.
Generated tools, if used, retain existing approval and isolation contract.

## Delivery sequence

### v0.27.0 — persistent visual discovery (priority P0)

Each numbered item is a proposed independently reviewable PR, not an
assigned GitHub number.

1. Shared recording/observation contract and native evidence import. Reuse
   existing recordings and control ledger; add timestamped ordered frame
   windows, screenshot/video adapters for recorded data, scope and provenance.
   Tests: incomplete/cancelled, corrupt, duplicate, scope changes, bounded
   ingestion, restart and existing profiles.
2. Indexed per-game state memory and retrieval benchmark. Exact/perceptual
   candidates, local relative features, temporal aliases and bounded caches.
   Tests: unseen layout, identical-looking screens with different histories,
   ambiguous/unknown abstention, cold/warm lookup and memory at 1k/10k/100k
   synthetic state entries (no production capacity claim until measured).
3. Screen/menu graph and discovery planner. Local screen candidates plus
   optional model annotations, bounded goal-directed navigation, transition
   verification, resume and known-screen reuse. Deterministic unseen menu
   fixture with moving widgets, back paths, modal and failure scenarios.
4. Contextual mixed-control discovery. Extend tap-only descriptive ledger
   with scoped mouse/key/hold/drag candidates and repeat/no-action tests.
   Native reward optional, no inferred reward promotion. Test animation-only
   confounds, negative evidence, aliases and unauthorized actions.
5. Durable native discovery job and existing dashboard integration. Progress
   by discovered/verified/unknown screens and controls, evidence inspector,
   model budget, persistent session resume, explicit Train/Evaluate/Play
   modes and safe stop. Use current UI styles and API conventions.
6. Independent paired discovery benchmark and supervised retest pack
   for Marble Age menus and Roguelike controls. Compare first vs resumed
   sessions and memory-enabled vs scratch; publish actual costs and outcomes.
   Release only after reviewed feature CI, integrated CI and release gates.

### v0.28.0 — mechanics, reusable skills and strategy compilation

1. Contextual transition/mechanics hypotheses, delayed outcomes and visible
   objective labeling with provenance. Unknown reward remains unknown.
2. Active experiment scheduling with coverage, information gain, risk,
   reversibility and persisted failures; support bounded nonresettable sessions.
3. Mine guarded skills and recovery paths from distinct verified trajectories;
   use existing declarative plans, catalog, approval and rollback mechanisms.
4. Compile immutable per-game strategy bundles from the graph and skills;
   bind encoder and scope, support export/import, fast indexed lookup, no
   promotion from proxy outcomes. Strict no-network/no-model play path.
5. End-to-end unseen mixed-action menu-to-game fixture: train from scratch,
   restart, freeze, evaluate and play with endpoint disabled; compare
   against scratch, incumbent, and model-assisted teacher where authorized.
   Measure success, latency, memory, unknown-state behavior and model costs.

### v0.29.0 — reactive and long-horizon gameplay

1. Video temporal representation and action-aligned histories, frame
   sampling and local tracking; compare with screenshot-only baseline.
2. Distill successful verified trajectories into a compact local
   vision/action policy; compare behavior cloning, retrieval/graph and
   native-reward RL only where a true reward exists. Report failures.
3. Hierarchical strategy with reactive skills and bounded local planning;
   profile-based pacing and postcondition/recovery checks.
4. Independent multi-genre test: a turn-based strategy/management task,
   a reactive movement task and a menu-heavy task. Freeze before holdout;
   compare compute, data efficiency, task success and model-free throughput.
5. Supervised real-game runs on qualified native backends with user-provided
   objectives; no claim of general game mastery from fixture results.

### v0.30.0 and beyond — continual improvement and transfer

Longitudinal learning across sessions, versioned strategy upgrades and
rollback, selective re-training on unknown states, storage compaction and
rebuild, local CPU/GPU optimization, and separately tested candidate transfer.
Only extend the platform or action authority with independent qualification.
Wayland actual consent/capture/clock/input tests can continue separately
when operator evidence becomes available.

## Initial acceptance targets (proposed, not measured)

Use reproducible fixture seeds/layouts, split train/development/holdout by
episode and scenario, record actual budgets, and freeze before evaluation.
Avoid tuning on the holdout; reserve new scenarios when used for development.
Compare paired seeds and report per-game outcomes, uncertainty and failures,
not cross-game pooled reward.

| Metric | Proposed target |
| --- | --- |
| Discovery fixture | >=90% known screen/control/task transitions verified on reserved scenarios; report precision, recall and false associations separately |
| Restart reuse | exact persisted evidence, no duplicate imports; >=50% fewer repeated probes on matched resumed tasks than scratch |
| Model-free play | zero model/network calls; >=90% terminal/task success on selected independent deterministic qualification scenarios; no regression vs approved incumbent |
| Safety | zero unauthorized dispatches; ambiguous/unrecognized states abstain, stale/focus-loss/stop cases fail closed |
| Lookup | p95 <=10 ms warm local index lookup at 10k entries; cold and 100k results reported separately |
| Runtime | p95 <=50 ms local observation-to-decision computation on documented CPU for reactive fixture, excluding capture/dispatch but also report end-to-end latency; turn-based planning separate |
| Data efficiency | report model calls, actions and wall time per newly verified state/control/skill; compare against matched scratch baseline |
| Storage | measured bytes per episode/state, peak RAM, growth/compaction and pinned artifact integrity under explicit quotas |

Targets are initial engineering gates for the fixtures, not a universal real
game promise. Record baseline on named hardware and revise thresholds with
evidence before expanding scope. Actual capture and dispatch latency, native
game delivery, visual objective accuracy and independent real-game success
are separate from local inference performance.
