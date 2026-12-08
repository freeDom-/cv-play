# Architecture

## Goal and scope

A game-independent framework for learning rules, controls and strategies from observations; producing reusable executable skills; playing using validated knowledge; and improving from logs. Native game adapters expose capabilities without requiring internal game APIs. Strict discovery must avoid preexisting game-specific information, although pretrained models may know the game. The initial reference environment demonstrates the loop, not general intelligence.

## Components

| Module | Responsibility |
|---|---|
| `core` | Typed observation, action, outcome, skill and model contracts |
| `models` | OpenAI-compatible multimodal gateway and bounded structured outputs |
| `storage` | SQLite evidence, immutable champion versions and JSONL/PNG recordings |
| `engine` | Observation-action loop, evaluation, candidate promotion |
| `objectives` | User-configured visual progress and terminal proxy; never native promotion evidence |
| `analysis` | Deterministic session analysis and improvement suggestions |
| `demo` | Isolated visual reference environment and generic grid-based offline exploration policy |
| `puzzle` | Independent four-gate reference fixture with off-center visual cues |
| `discovery` | Bounded region-based spatial proposals, progressive temporal sampling and native-feedback trial memory |
| `markers` | Fourth synthetic reference fixture with off-grid targets and a narrow hold window |
| `experiments` | Declarative trials, atomic claims, checkpoints and recorded verdicts |
| `sandbox` | Experimental local Linux Docker screenshot-to-key execution and bounded IPC |
| `tools` | Immutable source versions, independent validation reports, explicit approval and revocation |
| `tool_workflow` | Bounded development-only repair, final holdout validation and pinned reference benchmarks |
| `windows` | Experimental foreground window capture and keyboard adapter |
| `actions`, `relative` | Extended action capabilities and object-relative declarative skills |
| `exploration_memory`, `hypotheses` | Durable scoped trial memory and controlled hypothesis lifecycle |
| `training` | Durable training jobs and iteration checkpoints |
| `plans`, `hierarchy`, `policies` | Bounded plans, alternative selection and frozen policy benchmarking |
| `rewards` | Offline native-labeled visual proxy validation |
| `integration` | Read-only health checks, supervised capture probe and cooperative stop sentinel |
| `cli` | User-facing local commands |

## Data flow

Environment -> Observation -> skill matcher / model -> validated Decision -> allowlisted Action -> Environment -> Outcome -> Recording / evidence -> candidate skills -> benchmark -> champion version -> later gameplay.

- `Observation`: bounded RGB PNG, monotonic capture timestamp, SHA-256 identity, normalized pixel access.
- `Action`: one authorized keyboard key. All environment writes use the environment adapter.
- `Outcome`: optional independent scalar reward and terminal indicator; unknown reward is not zero.
- `Decision`: optional action, unverified hypothesis, optional declarative skill.
- `Skill`: normalized image coordinate, RGB value, tolerance, keyboard action. Ambiguous matches defer to the configured model or stop.
- `Profile`: persistent evidence records and immutable version records in SQLite. Current champion is the latest promoted version; rollback creates a new immutable champion version.
- `Recording`: per-session JSONL events and content-addressed PNG files; action requests and results correlated by step.

A successful visual rule is eligible for evaluation when its proposed predicate actually matches the observation and the independently supplied reward is positive. Contradictory non-positive observations exclude the exact candidate. The rule is not assumed to be a universally valid game mechanic. Candidate policies are evaluated without LLM assistance or training writes on fixed benchmark seeds; improvement, terminal success and complete reward observations are required for promotion. Promotion checks that the evaluated champion has not changed. Proxy rewards are recorded separately and excluded from candidate qualification; grouped hypothesis outcomes are descriptive, not calibrated truth. Evaluation seeds are profile-scoped. Some fixtures repeat states modulo the seed; disjoint seed numbers alone do not imply unseen mechanics or states. The benchmark is small and must be replaced with robust held-out evaluation before production. The offline exploration policy receives direct native action-outcome feedback through an optional `observe_outcome` hook, including the final action of an episode; it does not infer feedback from historical frame hashes.

## Controlled experiment contract

An experiment binds an environment identifier, hypothesis, visual precondition/action (`Skill`), predicted native reward sign or frame change, initial seed and bounded trial count. The canonical specification hash is its identifier. `ExperimentStore` persists claims and trial outcomes in a separate SQLite database and uses the existing frozen-policy episode loop for one action per fresh reset. Nonmatching conditions and unknown reward predictions are inconclusive. The outcome is descriptive, not calibrated causal proof. Experiment sessions do not write learning evidence; a completed experiment is not an authorization to promote tools. A crashed claim needs explicit recovery after the worker stops; only committed trials are checkpoints. New CLI profiles bind to an environment identifier when a valid operation is accepted; legacy profiles require the user to select their original environment. The default stages profile is protected against path aliases. Real Windows games still require separate user-selected profiles.

## Action contract v2 (first increment)

`Action` is the unchanged key-tap contract. `ExtendedAction` and `ActionCapabilities` describe bounded holds, chords, mouse movement, clicks, scroll and drags. Capability discovery is optional: adapters without an extended contract expose only their existing key allowlist. The broker pins capabilities for the session, validates proposals, rechecks frame hash and optional geometry, and refuses changed capabilities at dispatch. A model may implement `decide_action` to consume the advertised contract; legacy `decide` remains valid. Extended actions are single bounded operations, not nested sequences or persistent input state. Windows pointer mode maps normalized positions into a DPI-aware captured client area, validates geometry and hit-tests the authorized window, and checks for cancellation during timed operations. This is experimental and not a process-external input safety guarantee.

The legacy key-tap skill and Python tool contracts remain unchanged; existing approvals do not authorize any additional input. Extended evidence uses canonical `action-v2:` labels in the existing key field, preserving SQLite schema compatibility; JSONL includes structured actions and optional geometry. Extended actions cannot create key-only declarative skills. The separate action-v2 Python contract below explicitly versions tool schemas, validation fixtures and approval policies; v3 declarative skills and controlled reference experiments now support extended actions.

## Python tool contract (v1)

Model generation returns source only. The registry content-addresses `(name, source, contract)`, records pending or completed independent fixture validations, and requires explicit approval of the latest passing report for a specific immutable image and current runtime policy. Validation compares decoded frame identity and rejects duplicate or contradictory inputs; the original observation hashes remain in the report. Each run receives bounded raw RGB and a key allowlist via JSON stdin. The trusted broker validates the JSON result; generated code has no access to the environment object. Approved tools can be selected explicitly for a reference episode; normal freshness checks and action authorization still apply. Each session pins the approval generation and validation ID, rejects changes to that approval before and after a proposal and checks again before dispatch. The session records the tool ID, image, runtime policy, validation, approval generation and distinct tool-call count. No automatic champion promotion or live-tool activation exists. Runtime isolation requires a trusted local Linux Docker daemon; see security limitations.

## Tool refinement and benchmarking

`refine_tool` validates both fixture sets before any execution, separates their decoded pixels, and records each development attempt and replacement in a durable workflow audit. It sends a failing development image and structured development outcomes to the repair model, never holdout data. A classified candidate syntax error, ordinary Python exception or invalid proposal is repairable only after successful container exit and confirmed cleanup; only a fixed error code reaches the model. Unclassified execution and infrastructure errors abort rather than risking further launches after a sandbox failure. The runtime policy is selected by the immutable tool contract; existing current approvals remain valid. A passing development candidate gets exactly one independent holdout validation eligible for explicit approval; no development result is an approval record. The final validation transaction refuses to invalidate an existing approval. Source IDs remain immutable, and lineage is recorded in repair events.

`benchmark_tool` freezes the existing declarative champion and the selected tool's approval, executes paired episodes on the reserved seeds with alternating arm order, records session identifiers and per-seed score deltas, and rejects unknown native rewards. A separate reference gate requires higher average score, terminal completion in every candidate episode and no per-seed score regression. It is not a promotion authorization. No model or training writes are used, and no champion is promoted. The workflow audit is persisted in the tool registry database; completed records reject further events and terminal-state changes. Goals are stored locally for reproducibility. An interrupted run is inspectable but not automatically resumed. Synthetic fixture variants and fixed seeds do not establish unseen-game generalization.

## Python tool contract (v2)

`action_tools` defines `screenshot-action-v2` with a separate Docker runner policy. A tool returns an action dictionary or null from `decide(frame, capabilities)`; only the trusted broker can execute authorized proposals. Immutable tool IDs include the contract. The registry adds a contract column with a key-v1 default and preserves existing key-v1 IDs and current approvals. V2 validation uses one explicit scope for all independently authored fixtures, distinct decoded frames, diverse expected actions, and representative coverage of every enabled extended action kind and every authorized click/drag button pair. Stored reports must meet the coverage requirement for approval and invocation; incomplete older action-v2 approvals are removed without deleting reports. The report pins scope, image and policy; `ApprovedActionTool` checks these and the approval generation before/after each invocation and the engine checks again before dispatch. Exact scope equality is conservative and intentionally does not allow implicit widening or narrowing. The shared refinement loop supports both contracts. Action-v2 requires one explicit scope throughout both fixture sets, repair requests, audit records and final validation. Both sets must independently meet scope coverage; repairs retain the original contract, and only development screenshots and structured outcomes are sent to the model. Reference playback and paired benchmarks use `TargetPuzzle`, requiring click, hold and drag rather than key taps. No automatic promotion or native Windows tool execution is enabled.

## ADRs

1. Python modular monolith and CLI initially; introduce HTTP/UI after lifecycle and authentication contracts are stable.
2. Visual-first environment API; discrete keyboard taps remain the minimum compatible surface, with opt-in versioned extended actions.
3. Declarative tools remain the default. Generated Python is staged and only executed inside the explicitly selected, restricted local Docker runtime; no unrestricted host fallback or automatic dependency installation.
4. Local SQLite plus per-session artifacts; no cloud dependency for the offline reference workflow.
5. Separate inference roles in future; initial provider abstraction supports a single decision role with multimodal inputs.
6. Freeze candidate and champion skills during evaluation. No training on evaluation events.
7. Reject changed frames instead of issuing stale actions. Real-time state comparison and action arbitration require dedicated validation.

## Extension contracts

New environment adapters must implement observe/act/reset/close and expose allowed keys. Unknown reset or reward must be handled explicitly. New model adapters must return validated decisions and observe request limits. New skill types must declare schemas, execution costs and capabilities; they cannot bypass the input broker. Future training workers must isolate environments, record profile versions and coordinate shared input ownership.

## Testing

Use deterministic reference environments, mocked API responses, recorded frames and adversarial inputs. CI must never require paid APIs. Test actual Windows input and graphics separately on an authorized interactive Windows session; headless CI cannot validate it.

Both refinement contracts use the shared profile-configured model gateway. Audit events distinguish logical repair attempts from physical HTTP requests, including retries. Reference benchmarks retain the profile's persistent evaluation seeds and reject differing paired initial frames.

## Extended declarative skills (schema v3)

`ExtendedSkill` reuses the bounded visual conjunction and batched pixel matching of the existing skill contract. Its payload is `schema_version: 3`, `all` (1–16 pixel predicates), and one structured `action`; key-only schemas are unchanged. Model proposals must associate the same action with the skill. The broker filters stored skills using the session capabilities and arbitrates distinct action objects, never coercing a hold or click into a key tap. Positive native outcomes feed the existing candidate/evaluation/version pipeline; v3 records use existing JSON fields and require no SQL migration. The offline action exploration policy samples a finite generic action catalog, receives direct native feedback and uses the existing visual probe grid. Resettable target experiments use the same capability checks. No executable Python contract changes.


### Adaptive reference discovery

`AdaptiveActionModel` consumes only the observation, advertised scope and direct action-outcome hook. It quantizes a thumbnail of at most 32 × 24 cells, identifies connected regions and selects up to six representative region cells. Region candidates precede 2 × 2, 4 × 4 and 8 × 8 grid centers; duration candidates span bounded coarse and intermediate values. The enumerator interleaves authorized action families and deduplicates full actions, exposing at most 256 proposals per observation. Process-local feedback memory holds at most 128 signatures (fixed probe colors plus detected region positions and sampled colors) and 256 actions per signature. A one-frame signature cache avoids redundant region detection when feedback or a new decision uses an unchanged screenshot. Drag sampling alternates visual and fallback paths and diagonally enumerates path/duration/button combinations to reduce early budget starvation. Observed states sharing all fixed probes cannot be distinguished by the current skill generator, which abstains from proposing new skills for them; earlier stored skills remain subject to the existing evaluation gate. Positive native feedback enables replay and v1/v3 skill proposals; an unsuccessful or unverified trial advances the search without qualifying a skill. No additional actions are issued once the relevant search budget is exhausted. Existing dispatch, evidence, candidate qualification, and frozen promotion gates remain authoritative.

The fourth fixture uses independent off-grid targets and a narrow hold window. Paired comparisons use the existing reserved seeds and separate fresh profiles. Heuristic visual signatures and absolute-coordinate skills are a deliberate limitation; no moving-object tracking, relative-coordinate skills, durable search checkpoints, statistical generalization or live automatic exploration is introduced.


### Object-relative declarative skills (v4)

`relative` shares a bounded 32 × 24 connected-region locator with adaptive discovery. A v4 skill stores a color/area anchor and a pointer action template, with a second distinct anchor for drag. The scope-only template must never be dispatched; the engine resolves current coordinates, arbitrates resolved actions alongside fixed skills, and reuses freshness, geometry and capability checks. Evidence is associated with a v4 candidate only when resolution equals the executed action. Relative candidates persist in the existing JSON columns; compaction only removes exact duplicate relative skills. The anchor fixture checks deterministic unseen reset positions, not real-game object recognition.
