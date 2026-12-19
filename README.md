# cv-play

Visual-first game learning and playing framework. Version 0.26.0 adds experimental Wayland portal feasibility diagnostics, isolated PipeWire capture qualification and simpler Live Play authorization. Production Wayland gameplay remains disabled. This is a research preview, not universal autonomous game mastery.

Development focus: [visual agent learning roadmap](docs/visual-agent-roadmap.md) — discover game controls, menus and mechanics during training, retain indexed game knowledge, and execute frozen local strategies without remote model calls.

## Quick start

Python 3.11+ is required. Windows native Python is required for actual Windows game capture and input; the reference environment runs on Linux, Windows and WSL.

```sh
python -m venv .venv
# Linux / WSL: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
python -m pytest -q
cv-play train-demo
cv-play play-demo
cv-play knowledge
```

The offline reference policy receives screenshots and action outcomes only; it is not an LLM. It explores a small visual game, proposes pixel-based tools, gathers evidence and promotes an improved agent on separate evaluation episodes. Gameplay then uses the stored champion without a model. All reference environments are intentionally small. Reference promotion uses a small, profile-pinned seed set; public development/holdout benchmarks also exist. These results do not establish generalization to real games.

Use a real multimodal model for the same experiment:

```sh
cv-play --profile .cv-play/llm-demo train-demo --endpoint http://127.0.0.1:8080/v1 --model YOUR_MODEL --max-calls 200
```

Set `CV_PLAY_API_KEY` in your environment if authentication is required. The endpoint must support OpenAI-compatible chat completions and image data URLs. Results depend on the model; promotion is not guaranteed. The application does not send game screenshots anywhere except the explicitly selected endpoint; the local demo does not need network access.

## Roadmap increments 21–30

- [Integration validation](docs/integration-validation.md), [independent benchmarks](docs/independent-benchmarks.md), [visual perception](docs/perception.md), [temporal analysis](docs/temporal.md).
- [Delayed reward learning](docs/credit.md), [autonomous training](docs/autonomous-training.md), [bounded recovery](docs/recovery.md), [reactive gameplay](docs/reactive-gameplay.md).
- [Supervised external environments](docs/external-games.md): optional actual Gymnasium integration, pixel-only training and frozen paired evaluation.

Native Windows interactive testing, actual vision-model quality, and generalization to previously unknown commercial games remain open.

## Controlled experiments and second reference game

Use a separate profile for the four-gate puzzle. The offline policy discovers cues on a generic 3×3 grid rather than assuming the center is informative.

```sh
cv-play --profile .cv-play/gates train-demo --game gates
cv-play --profile .cv-play/gates play-demo --game gates
cv-play --profile .cv-play/gates experiment-propose --game gates
cv-play --profile .cv-play/gates experiments
cv-play --profile .cv-play/gates experiment-run EXPERIMENT_ID --game gates --limit 3
```

Run the last command again to resume at the next uncommitted trial. An interrupted claim can be recovered with `experiment-recover EXPERIMENT_ID --confirm-worker-stopped` only after verifying that the original worker has stopped. Profiles are bound to their selected environment; older unbound profiles are assigned when a valid game operation is accepted, so select their original environment. Rejected CLI commands do not assign an unused profile. Use a distinct profile for each real game.

To queue an explicit hypothesis, save a JSON specification and run `cv-play --profile PROFILE experiment-queue FILE.json`:

```json
{"environment":"stages","hypothesis":"Red cue responds to s","skill":{"x":0.5,"y":0.5,"rgb":[220,40,40],"tolerance":0,"key":"s"},"expected":"positive_reward","seed":20001,"trials":6}
```

Seeds 10001–10004 are reserved for promotion benchmarks. If an experiment queued before this change uses seed 10004, queue a replacement with non-overlapping seeds; existing results remain inspectable. Predictions are `positive_reward`, `nonpositive_reward`, `screen_changed` or `screen_unchanged`. Each trial resets the environment and executes at most one matching, authorized action. A missing precondition or unknown reward is inconclusive; screen changes alone do not verify game progress. Experiment results live in `experiments.sqlite3` and link to normal session recordings. They do not automatically modify skills or promotion evidence. Only resettable reference games are exposed through this CLI; live Windows experiments are not supported.

## Experimental Python tools (Linux / WSL)

The first executable-tool contract is screenshot-to-key: source defines `decide(frame, allowed_keys)` and returns one authorized key or `None`. The frame contains `width`, `height`, and `rgb` (base64-encoded row-major RGB bytes). The tool gets no game adapter, API credentials, host mounts or network. A fresh restricted Docker container runs each invocation. Native Windows and environments without the required local Linux Docker daemon and resource controls fail closed; there is no native Python fallback.

Use a trusted local standard-library Python image. Pulling it is a separate, explicit operation; execution only accepts its immutable local image ID:

```sh
docker pull python:3.12-slim
IMAGE=$(docker image inspect --format '{{.Id}}' python:3.12-slim)
cv-play --profile .cv-play/tools-demo tool-stage my-policy policy.py
# Or request a candidate from a configured multimodal endpoint:
cv-play --profile .cv-play/tools-demo tool-generate my-policy frame.png --keys a,s,d --goal 'Choose the next move' --endpoint http://127.0.0.1:8080/v1 --model YOUR_MODEL --authorize
cv-play --profile .cv-play/tools-demo tools
cv-play --profile .cv-play/tools-demo tool-inspect TOOL_ID
cv-play --profile .cv-play/tools-demo tool-validate TOOL_ID fixtures.json --image "$IMAGE"
cv-play --profile .cv-play/tools-demo tool-approve TOOL_ID VALIDATION_ID --confirm
cv-play --profile .cv-play/tools-demo tool-run TOOL_ID frame.png --keys a,s,d --image "$IMAGE"
cv-play --profile .cv-play/tools-demo tool-play-demo TOOL_ID --game stages --image "$IMAGE"
cv-play --profile .cv-play/tools-demo tool-revoke TOOL_ID
```

Review staged source and prepare independently authored fixtures (2–16 PNGs with distinct decoded frames and expected outputs, at most 1280×960 each). Duplicate or contradictory decoded-frame/key-list inputs are rejected, even when PNG metadata differs. Paths are relative to the manifest directory:

```json
[
  {"frame":"red.png","keys":["a","s","d"],"expected":"s"},
  {"frame":"green.png","keys":["a","s","d"],"expected":"d"}
]
```

Approval is tied to the latest successful validation, exact image ID, current sandbox policy and a unique approval generation. Revalidation or revocation invalidates the pinned approval of an active session; approve again after inspecting the report, and start a new session. Tools validated under an older sandbox policy (including v2) require revalidation and explicit approval under v3; source versions and historical reports are preserved. Restart old application processes before using the updated runtime. Source and reports are stored in `tools.sqlite3`. The registry only validates screenshot-to-key behavior on supplied fixtures, not arbitrary future states. `tool-run` proposes a key without sending input; `tool-play-demo` executes through the existing guarded loop in synthetic reference environments only, records tool calls separately, and does not promote a champion. Use a separate profile per game. See [security](docs/security.md) for limitations before executing untrusted code.

### Automated candidate refinement and gameplay benchmarking

Prepare two independently authored manifests using the fixture schema above: `development.json` and `holdout.json`. Their decoded image contents must not overlap. Supply only authorized game screenshots; the repair endpoint receives the source, development labels, observed mismatches and one failing development screenshot per request. Holdout screenshots and labels never enter the repair request.

```sh
cv-play --profile .cv-play/tools-demo tool-refine TOOL_ID my-policy development.json holdout.json --image "$IMAGE" --goal 'Choose the next move' --endpoint http://127.0.0.1:8080/v1 --model YOUR_MODEL --max-repairs 3 --authorize
cv-play --profile .cv-play/tools-demo tool-workflows
cv-play --profile .cv-play/tools-demo tool-workflow WORKFLOW_ID
# Only after inspecting a successful holdout report:
cv-play --profile .cv-play/tools-demo tool-approve CANDIDATE_ID VALIDATION_ID --confirm
cv-play --profile .cv-play/tools-demo tool-benchmark CANDIDATE_ID --game stages --image "$IMAGE"
```

Refinement validates behavior on development examples, asks the model for a new immutable version on mismatches or classified candidate errors, and stops on repeated source, exhausted logical repair budget (1–5 repair requests; physical HTTP attempts include configured retries), unclassified execution errors or a single final holdout failure. A syntax error, ordinary Python exception or invalid proposal may be repaired only after successful container exit and confirmed cleanup. The model receives a fixed error category, not raw diagnostic output. Timeouts, resource failures, unexpected diagnostic output and uncertain cleanup still abort. Development results cannot authorize execution. The final holdout validation is eligible for explicit approval; refinement refuses to invalidate any existing approval. Do not reuse a failed holdout as an independent test; replace it if its results inform future changes. Different pixels do not guarantee statistically independent cases.

The benchmark runs the pinned approved tool alone and the frozen declarative champion (or empty baseline) on the same four reserved reference seeds, with no model requests or learning writes. It alternates arm order by seed and reports scores, terminal counts, steps, tool calls, session IDs and paired per-seed deltas. It requires known native rewards for all executed actions. Zero-action nonterminal episodes score zero; `improves_baseline` remains a score-only metric. `meets_reference_gate` additionally requires terminal completion on all candidate episodes and no per-seed score regression. This is a conservative reference-game gate, not a promotion authorization. It never changes the champion or approves a tool. Workflow events are persisted in `tools.sqlite3` and remain inspectable after interruption; automatic workflow resume is not implemented.

## Experimental Windows gameplay

Only use an offline game or an environment where automation is permitted. Start in a reversible, safe game state. Run from native Windows Python, not WSL. List windows:

```powershell
cv-play windows
```

Replace `123456` with the actual game window handle, supply an appropriate goal and explicitly restrict allowed keys. Do not authorize sensitive operations or game screens containing credentials.

```powershell
cv-play --profile .cv-play/my-game live --hwnd 123456 --keys a,s,d,w,up,down,left,right --goal "Explore basic movement" --endpoint http://127.0.0.1:8080/v1 --model YOUR_MODEL --steps 10 --learn --authorize
```

Focus the game in the five-second startup interval. Press F12 to latch a stop request (hold briefly to ensure polling detects it), or use Ctrl+C in the terminal. The agent stops when foreground focus is lost, the observation changes before an action, or limits are reached. By default it sends discrete keyboard taps only. Extended actions are opt-in (see below); controller input is not supported. Focus checks cannot eliminate the OS-level race between checking focus and global keyboard input. Keep the environment supervised. An independent polling thread latches F12 even during a model request; it does not cancel the HTTP request. A named Windows session-local lease excludes other cv-play input sessions. Neither mechanism eliminates the global keyboard focus race. Native capture and input are **not verified on Windows** in this initial delivery. Do not run unattended.

Live sessions record hypotheses; by default their rewards remain unknown. An optional `--objective objective.json` defines an experimental user-configured visual proxy for progress and terminal detection. For example:

```json
{"progress":[{"x":0.5,"y":0.5,"rgb":[40,180,60],"tolerance":5}],"terminal":{"x":0.5,"y":0.5,"rgb":[40,80,220],"tolerance":5}}
```

Coordinates are normalized within the captured frame. Each matching progress cue contributes one point; reward is the change in total points after an action. A matching terminal cue stops the session, including if present initially. Choose cues from observed screenshots; these example colors are illustrative only. Proxy rewards are labeled in logs, post-session analysis and knowledge and cannot qualify skills for automatic promotion. `cv-play knowledge` includes grouped hypothesis outcome counts and native candidate skills. No live skills are automatically promoted. Current exact-frame checks are deliberately conservative and will stop on continuously animated games. No anti-cheat bypass or process-memory access is implemented.

### Extended input (action contract v2, experimental)

Enable only the action types and mouse buttons that the game needs. For example, on native Windows PowerShell:

```powershell
cv-play --profile .cv-play/my-game live --hwnd 123456 --keys w,a,s,d,space --actions hold,chord,move,click,scroll,drag --buttons left,right --goal "Explore basic movement and safe interaction" --endpoint http://127.0.0.1:8080/v1 --model YOUR_MODEL --steps 10 --learn --authorize
```

The vision model receives the actual session's action capabilities. Existing `{"key":"w"}` decisions remain valid for taps. Extended decisions use `{"action": {"kind":"hold","keys":["w"],"duration_ms":250}, "hypothesis":"test forward movement"}` or `{"action":null}` to stop. Other examples (each is a single `action` object):

| Kind | Fields and limits |
|---|---|
| `hold` | `keys:["w"]`, `duration_ms:25..1000` |
| `chord` | `keys:["w","d"]` (2–3 distinct authorized nonmodifier keys), `duration_ms:25..1000` |
| `move` | `point:[0.5,0.5]` |
| `click` | `point:[0.5,0.5]`, `button:"left"` |
| `scroll` | `point:[0.5,0.5]`, `ticks:-3..-1 or 1..3` |
| `drag` | `point:[0.2,0.2]`, `end:[0.8,0.8]`, `button:"left"`, `duration_ms:25..1000` |

Pointer coordinates are normalized to the captured **client area**, not the whole desktop. Pointer opt-in uses client-area screen capture with per-monitor thread DPI awareness instead of the legacy window capture. Other visible content overlapping that area may appear in captures; keep the game unobscured and do not expose private content. Changed geometry, focus loss, an unexpected hit-test window, physically held input or stop requests cause refusal/interruption as applicable. Holds, chords and drags attempt to release their injected keys/buttons even when interrupted. F12 remains reserved. Timings are nominal, not hard real-time guarantees. OS-level global-input races and abrupt termination risks remain; use supervised, reversible gameplay only.

Each action is bounded; there are no persistent key-down commands, modifier chords, controller inputs or blind action sequences. The next decision requires a fresh observation. Session logs include action capabilities, structured actions and capture geometry. The legacy `key` field is unchanged for taps and uses a canonical `action-v2:` JSON label for extended actions; extended outcomes are recorded as evidence and can qualify v3 (not legacy) declarative skills. Existing screenshot-to-key tool approvals, fixtures and legacy trained skills remain key-tap-only; v3 declarative skills and controlled reference experiments support bounded extended actions. The separate action-v2 tool contract below requires its own validation and approval. Actual interactive Windows validation is still required; mock tests are not a substitute.

## Logs and analysis

Each profile has `knowledge.sqlite3` and `sessions/<session-id>/` containing PNG frames (deduplicated per session) and `events.jsonl`. Inspect a recorded session:

```sh
cv-play analyze SESSION_ID
```

Use the same `--profile` as the original session. Logs may contain sensitive screen content; store them locally and do not publish them without reviewing them. Per-session recording size is capped, but there is no global retention policy yet. Existing evidence databases are migrated automatically to add reward provenance. Monitor disk usage across repeated runs.

## Transfer research

See [transfer validation and dashboard](docs/transfer-dashboard.md), [foreground-relative representations](docs/relative-learning.md), [multi-source encoders](docs/multisource-encoder.md), [persistent retrieval](docs/transfer-retrieval.md) and [few-shot adaptation](docs/few-shot-adaptation.md). These are bounded research comparisons, not evidence of arbitrary-game mastery.

## Architecture and status

See [architecture](docs/architecture.md), [security](docs/security.md), [roadmap](docs/roadmap.md), and [development status](docs/status.md). The CLI is the first interface. The full web UI, fully autonomous tool deployment, reward discovery, real-time play, neural training and cross-game transfer remain planned. See the roadmap for precise limitations.

Windows input review: keep each adapter on its creating thread, including cleanup. The adapter verifies the selected window's process/thread identity, preflights chord keys and sampled drag targets, and rechecks pointer position while a button is held. These are conservative safety checks, not guarantees against global input races. Actual Windows desktop behavior still requires supervised testing.

## Screenshot-to-action Python tools (v2, experimental)

The second contract, `screenshot-action-v2`, defines `decide(frame, capabilities)` returning an action dictionary or `None`. It uses the same restricted Linux/WSL Docker isolation, with a separate runtime policy. The tool can propose taps, holds, chords, moves, clicks, scrolls and drags allowed by its exact approved scope; it cannot access OS input itself. Durations, coordinates and action fields are validated by the host. Existing key-v1 identifiers, v3 runtime approvals and fixture manifests remain valid.

For the `targets` reference game, save this as `scope.json`:

```json
{"keys":["space"],"extended":["hold","click","drag"],"buttons":["left"]}
```

Stage a local candidate or generate one from a screenshot using an explicitly authorized model request:

```sh
cv-play --profile .cv-play/targets tool-stage target-policy policy.py --contract screenshot-action-v2
cv-play --profile .cv-play/targets tool-generate target-policy frame.png --capabilities scope.json --goal "Complete the targets" --endpoint http://127.0.0.1:8080/v1 --model YOUR_MODEL --authorize
```

These are alternative ways to stage a candidate. Supply 2–16 independently labeled screenshot fixtures in a manifest, with distinct decoded frames and diverse expected actions. For example (the PNGs must be supplied by the user):

```json
[
  {"frame":"red.png","expected":{"kind":"click","point":[0.2,0.2],"button":"left"}},
  {"frame":"green.png","expected":{"kind":"hold","keys":["space"],"duration_ms":250}},
  {"frame":"blue.png","expected":{"kind":"drag","point":[0.2,0.5],"end":[0.8,0.5],"button":"left","duration_ms":300}}
]
```

For `targets` screenshots, use `cvplay.targets.TargetPuzzle`, call `reset(seed)` with seeds 0, 1 and 2, and save `observe().png` for each corresponding color. These are synthetic test cases, not independent unseen-game validation. Prepare a trusted local image ID as described above.

```sh
cv-play --profile .cv-play/targets tool-validate TOOL_ID fixtures.json --capabilities scope.json --image "$IMAGE"
cv-play --profile .cv-play/targets tool-approve TOOL_ID VALIDATION_ID --confirm
cv-play --profile .cv-play/targets tool-run TOOL_ID red.png --capabilities scope.json --image "$IMAGE"
cv-play --profile .cv-play/targets tool-play-demo TOOL_ID --game targets --image "$IMAGE"
cv-play --profile .cv-play/targets tool-benchmark TOOL_ID --game targets --image "$IMAGE"
```

The exact scope (including list order), image, contract, validation and approval generation must match for invocation. Validation must demonstrate every enabled extended action kind and every authorized mouse-button/kind pair for clicks and drags. This is representative coverage, not exhaustive validation of all keys, coordinates, durations or game states. Previously approved action-v2 tools lacking this coverage must be revalidated and explicitly approved; covered action-v2 and current key-v1 approvals are preserved. Paired action-v2 benchmarks require the approved scope in both arms. A changed scope requires revalidation and explicit approval. The `tools` and `tool-inspect` commands expose contract information. The registry migrates existing rows to key-v1 without invalidating current key-v1 approvals; stop older application processes before migration and back up the profile before downgrading. `tool-refine` also supports action-v2 with the same exact scope in both development and holdout sets. Both sets must independently cover all enabled extended actions and click/drag button pairs. Use distinct decoded frames; independently author the holdout instead of reusing development labels or images. The repair model receives only development feedback, one development screenshot and the fixed scope. Repaired source stays action-v2, and approval is still explicit. Action-v2 tools are limited to standalone proposals and the synthetic `targets` reference game through the CLI; no Windows tool execution or automatic promotion is enabled.

See [integration feedback and model setup](docs/integration-feedback.md) for endpoint diagnostics, retry settings, composite skills, evaluation seeds and champion rollback.

### Action-v2 refinement

```sh
cv-play --profile .cv-play/targets tool-refine TOOL_ID target-policy development.json holdout.json --capabilities scope.json --image "$IMAGE" --goal "Complete the targets" --endpoint http://127.0.0.1:8080/v1 --model YOUR_MODEL --max-repairs 3 --authorize
```

Both manifests use the structured action fixture format above. On success, inspect the workflow and explicitly approve its candidate and final validation ID before playback or benchmarking. A failed holdout ends the workflow; do not reuse it as an independent test if its results inform future changes. Key-v1 refinement must not receive `--capabilities`. Both contracts accept the profile model configuration or explicit endpoint/model options, with the same retry/deadline settings. Each repair attempt records its physical HTTP request count, including failed attempts. `--max-repairs` bounds logical repair calls; the CLI caps physical requests at six times that budget.


## Extended-action declarative skills

The new skill schema v3 associates 1–16 pixel predicates (all must match) with one bounded structured action. For example, an extended model decision can propose:

```json
{"action":{"kind":"click","point":[0.25,0.25],"button":"left"},"hypothesis":"Red cue may require a click","skill":{"schema_version":3,"all":[{"x":0.5,"y":0.5,"rgb":[220,40,40],"tolerance":0}],"action":{"kind":"click","point":[0.25,0.25],"button":"left"}}}
```

The proposed skill must match the executed action and the observation; positive native evidence qualifies it as a candidate, not an automatic champion. Existing paired benchmark gates and rollback apply. Unauthorized stored skills are excluded from matching; conflicting authorized actions require the existing fallback or stop. Every action is still rechecked by the broker before dispatch. The existing single-pixel and composite key schemas remain unchanged. No Python tool or Docker approval changes are required.

Train, inspect and replay the third synthetic game without Docker or a model endpoint:

```sh
cv-play --profile .cv-play/target-skills train-demo --game targets --offline
cv-play --profile .cv-play/target-skills knowledge
cv-play --profile .cv-play/target-skills play-demo --game targets --seed 2
cv-play --profile .cv-play/target-skills experiment-propose --game targets
cv-play --profile .cv-play/target-skills experiment-run EXPERIMENT_ID --game targets --limit 3
```

The offline reference learner uses a finite generic sample of allowed actions and native outcome feedback, not the game's hidden mapping. It does not optimize continuous coordinates, discover arbitrary controls, or guarantee mastery. Experiments on targets remain one-action resettable trials and do not promote skills. Real-game input still requires explicit authorization and interactive supervision; visual proxy rewards alone cannot qualify candidates. Back up profiles before downgrading: older readers cannot interpret v3 skills.


## Adaptive visual action discovery

The fourth synthetic reference fixture, `markers`, requires off-grid click and drag coordinates plus a hold duration outside the original finite explorer's samples. The adaptive offline policy detects small connected color regions in a bounded thumbnail, proposes actual region cells, then progressively samples a finer spatial grid and intermediate durations when previous actions fail. Action families are interleaved; drag samples balance different paths, durations and buttons. All proposals use the ordinary capability and freshness checks. Trial states include both probe colors and detected region positions/colors to reduce state aliasing. If observed layouts share all fixed probes, the explorer abstains from proposing a fixed-probe skill for those states. Positive native feedback can produce declarative skills; proxy/unknown feedback cannot. A state-local trial budget and a visual state budget limit exploration. The policy does not access the fixture's control mapping.

Compare the two offline policies using separate fresh profiles and identical training/evaluation settings:

```bash
cv-play --profile .cv-play/markers-finite train-demo --game markers --offline --explorer finite --episodes 6 --iterations 1
cv-play --profile .cv-play/markers-adaptive train-demo --game markers --offline --explorer adaptive --episodes 6 --iterations 1
cv-play --profile .cv-play/markers-adaptive play-demo --game markers --seed 2
cv-play --profile .cv-play/markers-adaptive experiment-propose --game markers
```

The acceptance test expects the finite explorer to fail to promote and the adaptive explorer to promote three skills, score 3/3 and replay without model calls. The default offline policy is adaptive for markers and finite for targets; `--explorer` explicitly selects either on these two fixtures. External model selection is unchanged. The policy's trial memory is process-local; recorded evidence and champion skills are persisted. Region sampling is heuristic, coordinates in skills are absolute and the fixture is deterministic: moving objects, unseen mechanics, continuous-action optimization and real-game generalization are not demonstrated.


## Object-relative declarative skills

Version 4 skills locate a unique connected quantized-color region in the current screenshot and resolve a single click or drag to its representative cell. Missing or ambiguous anchors abstain. The original v1–v3 schemas and the authorized action interface remain unchanged. The new offline anchor fixture varies the target's position by reset seed; the learner proposes an anchor for an actually sampled action and promotion uses native rewards on reserved seeds.

```bash
cv-play --profile .cv-play/anchors train-demo --game anchors --offline --episodes 4 --iterations 1
cv-play --profile .cv-play/anchors play-demo --game anchors --seed 48
```

`--explorer relative` selects this reference learner explicitly. Current anchors describe quantized RGB and bounded component area, not semantic object identities or continuously moving targets. Older releases cannot interpret v4 skill JSON; back up profiles before downgrading.

The `moving` fixture extends this to multiple objectives, distractors and target relocation after attempts. Use a separate profile with `train-demo --game moving --offline --episodes 8 --iterations 1`. The relative explorer shares bounded trial outcomes across layouts with the same detected color multiset; frozen promotion still uses native feedback and reserved seeds.

Use `--resume-explorer` with offline adaptive or relative training to keep completed trial memory across invocations. Memory is versioned by explorer, environment and exact capability scope, bounded by the existing state/proposal limits and committed in the same SQLite transaction as evidence. Existing profiles remain valid; earlier trials before enabling this option are not backfilled. A process killed before committing an action result may retry that uncommitted action; this is not yet a full resumable training job.

## Durable offline training jobs

```bash
cv-play --profile .cv-play/moving training-create --game moving --iterations 10 --episodes 8
cv-play --profile .cv-play/moving training-run JOB_ID --game moving --limit 2
cv-play --profile .cv-play/moving training-show JOB_ID
```

Jobs pin their environment, capability scope, explorer, iteration settings and benchmark seeds. Completed iterations and session references are durable. Pause/cancel requests take effect at iteration boundaries; run again to resume a paused job. Recover an abandoned claim with `training-recover JOB_ID --confirm` only after its worker has stopped. An interrupted iteration may already have committed evidence or promoted a champion; recovery reruns an iteration with fresh training seeds, not an exact mid-episode replay. Jobs are synchronous; one claimed job per profile. Do not mix other training writers with a running job.

## Automated hypothesis tests

`hypothesis-discover --game GAME` schedules bounded one-action experiments for recorded visual hypotheses, including unverified and contradicted proposals. `hypothesis-run --game GAME --discover --limit 6` discovers and executes pending trials; `hypothesis-list` reports pending, testing, paused, supported, contradicted, mixed or inconclusive evidence. Two positive native trials with no contradiction are required for supported status. Missing preconditions and unknown rewards remain inconclusive. Experiments do not change training evidence or champions; paused claims use the existing experiment recovery commands. No new model requests are made.

Repeated discovery returns newly scheduled hypothesis IDs only, scanning the latest 100 distinct proposed skills and skipping already-known experiments. The hypothesis listing is bounded to the latest 100 records by default.

## Independent turn-based reference game

`tictactoe` is a visual board-game adapter with alternating turns, illegal-move penalties, native win/loss/draw outcomes and seeded random/tactical opponents. The learner receives the normal screenshot/action interface only; rules and opponent logic stay in the adapter. Use a separate profile with `train-demo --game tictactoe --offline --explorer adaptive`. This is an integration and adversarial-reward benchmark, not a demonstration of learned optimal strategy. Neutral legal moves and delayed rewards expose the need for credit assignment and planning. Seeds vary opponent behavior even when initial screenshots are identical.

## Composable declarative plans

A plan JSON contains `schema_version: 1`, a name and up to 16 ordered steps, each with a v1–v4 `skill` and an `expect` of `positive_reward` or `screen_changed`. The entire capability scope is validated before execution; every step resolves from the latest observation and goes through the normal guarded broker. Missing preconditions, failed postconditions or negative rewards stop the plan. `plan-play-demo PLAN.json --game GAME` executes it on a resettable reference game; `plan-benchmark PLAN.json --game GAME` compares frozen plan and champion on paired seeds without promotion. A screen change is not native reward evidence. No loops, live plan activation or unrestricted sequences are introduced.

## Benchmark-selected policies

`policy-select --game GAME [--image SHA256_IMAGE] [--tool ID ...] [--plan PLAN.json ...]` evaluates frozen declarative skills, plans and previously approved compatible Python tools against the current selected policy (or declarative champion). With an image and no explicit tool IDs, it discovers a bounded batch of approved tools. Promotion requires strictly improved average native reward, terminal completion and no per-seed regression; ties retain the incumbent. `policy-play-demo` replays the selected snapshot; tool approval generation, validation, image and scope must still match. `policy-list` exposes versions and benchmark sessions. `policy-reset --game GAME --confirm` explicitly returns to the current declarative champion if needed. No new tool approvals or live activation are created by selection.

## Offline visual reward discovery

`reward-discover --development SESSION --holdout SESSION` fits a bounded change/changed-to-color rule at fixed visual probes on recorded native-labeled training transitions only. Repeat either option for up to 16 sessions per split. Both splits must contain at least two unique positive and two nonpositive transitions; identical decoded transition pairs cannot cross splits. Unknown and visual-proxy rewards are excluded. Both splits must have zero classification errors to pass. Reports are immutable; inspect via `reward-list` or `reward-show ID`. `reward-predict ID BEFORE.png AFTER.png` applies a passed rule locally. Its binary output is explicitly a visual proxy, not native reward magnitude or a terminal detector. Prediction reports terminal status as unknown (JSON null). Each split has a 128 MiB cumulative frame-read budget. Reusing the same holdout for iterative tuning is not independent validation. It never writes training evidence, promotes policies or automatically activates a live objective. Small held-out samples do not establish causal reward semantics or generalization.

## Hierarchical gameplay plans

A hierarchy has schema_version 1, a name and 1–8 ordered subgoals. Each subgoal has a name and 1–4 alternative ordinary plan JSON objects. At a subgoal boundary only one alternative may have a matching first-step precondition; zero or multiple matches stop safely. Every action is re-observed and checked through the normal broker; failed postconditions stop without attempting another branch after input. At most 64 declared steps and 32 executed steps, with expanded JSON limited to 64 KiB; no loops or recursion. The selected-policy benchmark and playback both permit the full 32-step budget. `hierarchy-generate --game GAME --authorize [--endpoint URL --model NAME]` asks a vision model for a proposal referencing the existing declarative champion skill catalog by zero-based indices, using a synthetic reference screenshot. It outputs a frozen hierarchy JSON; it does not execute or approve anything. `hierarchy-play-demo HIERARCHY.json --game GAME` executes locally, `hierarchy-benchmark HIERARCHY.json --game GAME` compares against the frozen champion, and `policy-select --game GAME --hierarchy HIERARCHY.json` can promote it only through the native-reward gate. This is bounded conditional planning, not general strategic reasoning or dynamic live replanning.

## Experience replay (offline reference profiles)

Import an explicit completed training session using `cv-play --profile PROFILE replay-import SESSION_ID`. Use `replay-status` for capacity and `replay-sample --count 8 --seed 42` for native-reward sample metadata. Python `ReplayStore.sample` returns actual PNG bytes as well. Evaluation, incomplete, unbound, legacy and external-provider recordings are rejected. The store is bounded to 4096 transitions and 64 MiB of logical payload, evicts complete oldest episodes, and does not delete original recordings. This is not a physical disk quota or an automatic training pipeline.

## Frozen credit-policy checkpoints

After `credit-train`, use `checkpoint-save --game GAME`, `checkpoint-list --game GAME`, and `checkpoint-select ID --game GAME --expected-generation N --confirm`. Selection is an auditable reference, not a rewind of the current training job. Evaluate a specific saved policy with `credit-evaluate --game GAME --checkpoint ID` or the explicitly selected policy using `--checkpoint selected`. Evaluation settings such as the step budget must be supplied consistently; prior per-episode training settings are not reconstructed. Existing default evaluation still uses the current credit store. Checkpoints are bounded canonical JSON, with no executable imports; neural optimizer and exact RNG state are not yet supported.

Audit an existing offline credit profile at a stable, trusted local path with
`cv-play --profile PATH checkpoint-list --game GAME --audit`. It validates
checkpoint hashes, scope and recorded selection generations in the standard
UTF-8 checkpoint database. It does not prove that the profile and registry
databases share physical provenance.
`returned_to_generation` points to the most recent earlier selection of the
same checkpoint after switching away, not a record of operator intent. The
audit does not initialize or change profile data, though SQLite may create
standard WAL coordination files. The audit cannot authenticate the selection
log, prove gameplay, or approve any strategy for live use.

To compare two explicitly pinned offline Tic-Tac-Toe checkpoints on the same
public starts, use a stable trusted profile path with the standard UTF-8
checkpoint registry:

```bash
cv-play --profile PATH checkpoint-compare --game tictactoe \
  --incumbent SHA256 --challenger SHA256 --split development --steps 12
```

The two artifacts are loaded without touching the active selection. The
comparison checks matched screenshots and native transition evidence in
temporary runs. It distinguishes a win, draw or loss by the native terminal
step, not by cumulative reward; budget cutoffs are censored. An observed
goal gain without regression requires every pair to finish with known
outcomes, no game-outcome regression (win > draw > loss), and at least one
additional win on a matched start. This is a fixture comparison, not a
qualification, promotion, novelty check, or verification of original
training provenance. Evaluation recordings are not retained.

## Independent benchmark v2

Run `cv-play --profile .cv-play/relay-v2 benchmark-v2-train` on a new path, then `cv-play --profile .cv-play/relay-v2 benchmark-v2-evaluate --split holdout`. If overriding `--steps`, use the same value in both commands. The held-out task relocates the target and requires a second hit. Evaluation uses the frozen training manifest, disposable profiles and no learning or promotion. Reports compare candidate, empty and seeded random policies. The holdout is public and deliberately small.

## Integration validation

Run `cv-play integration-validate` for local timing measurements without network or desktop access. Add `--model-probe --authorize-model --endpoint URL --model NAME` (or use a configured profile) for synthetic color and left/right decision-contract checks. These send only generated images, not game screenshots. On native Windows, use `cv-play integration-validate --hwnd HWND --authorize-window` to measure foreground capture; optionally add `--test-key a` for exactly one explicitly selected tap in a harmless offline test window. F12 remains the emergency stop; `--stop-file` accepts an absent absolute sentinel path. Model and window probes are independent and require separate authorization. The JSON report distinguishes skipped and unsupported checks; failed requested checks exit nonzero. Network latency includes retries; input dispatch latency includes the tap hold/release, not confirmed game response. Timings can include failed attempts and are diagnostic rather than pass/fail performance thresholds. CI does not establish real endpoint quality or native desktop delivery.

## Optional neural visual policy

Install `python -m pip install -e ".[neural]"` (for CPU-only PyTorch see the [official installation guide](https://pytorch.org/get-started/locally/)). Import completed training sessions using `replay-import`, then run `cv-play --profile PROFILE neural-fit --game stages --seed 0 --epochs 30`. Evaluate the returned checkpoint ID using `cv-play --profile PROFILE neural-evaluate ID --game stages`. This is supervised fitting to positive native transitions, not reinforcement learning; evaluation uses public paired seeds and does not certify training/holdout isolation for an arbitrary existing replay. `--device cuda` requires a compatible CUDA PyTorch installation. Model weights use bounded canonical JSON, not pickle. Neural learning never promotes a declarative champion automatically.

## Native replay DQN

Install the optional neural extra, then run `cv-play --profile .cv-play/dqn-chain dqn-train --episodes 80 --seed 0` on a new path. Evaluate the returned checkpoint using `cv-play --profile .cv-play/dqn-chain dqn-evaluate ID --split holdout`. Training collects pixel-only episodes with delayed native reward and updates a DQN from the bounded replay store. Evaluation is paired, uses a frozen checkpoint, and does not update the source profile. The public held-out layouts are intentionally simple; this is not evidence of arbitrary-game generalization or an exact optimizer resume capability.

## Parameterized-action actor-critic

Run `cv-play --profile .cv-play/actor-challenge actor-train --episodes 512 --seed 0`, then `cv-play --profile .cv-play/actor-challenge actor-evaluate ID --split holdout`. The neural policy learns which authorized action kind, coordinate bin and hold duration to use. It uses a finite versioned catalog (up to 128 actions), not arbitrary continuous actions. The engine retains action authorization; complete native feedback trains the actor and critic using GAE, a fixed exploration floor and an explicitly reported native-positive auxiliary objective for this dense-reward fixture. Evaluation uses the same catalog for the random baseline, an initialized neural baseline and the frozen trained policy. Training and evaluation require the optional neural extra.

## Demonstration imitation learning

Use a separate profile with `demonstration-record --game neural-chain --split train --seed 100 --operator-actions actions.json` (a JSON list of keys), or replace the sequence option with `--teacher-profile PATH --teacher-checkpoint ID` to record a frozen neural teacher. For actor-challenge, use structured authorized action objects from its catalog. Use reserved development seeds 100000100–100000107 for separate validation demonstrations and training seeds 100–107 for training. Each action is executed only in the offline reference fixture, and failed/negative-feedback demonstrations are rejected from the dataset. Record both splits, inspect `demonstration-list --game GAME`, then run `imitation-train --game GAME` and `imitation-evaluate ID --game GAME --split holdout`. All commands use the same explicit demonstration profile. Live human input capture and verification of a teacher's historical training data are not included.

## Frozen-generation self-play

Run `cv-play --profile .cv-play/selfplay selfplay-train --generations 2 --matches 256 --seed 0` on a fresh profile. Candidates learn from both roles against frozen prior promoted checkpoints. Each promotion requires positive role-balanced head-to-head score against the current champion and no aggregate regression against the same seeded random opponent on development seeds. Inspect `selfplay-list` and run `selfplay-evaluate --split holdout` using the same profile. Holdout results never promote. The reference game is a small two-player visual take-away fixture, not arbitrary commercial-game self-play; public seed sets can share visual starting states.

## Native discovery evidence

Import a completed Windows or X11 training recording using the
[discovery evidence CLI](docs/discovery-evidence.md). This indexes bounded
screenshot and passive-keyframe references without sending input or promoting a skill.

## Visual object tracking

Run `cv-play --profile PROFILE track-session SESSION_ID` for a completed gameplay recording. The local tracker associates quantized-color regions across ordered frames, reports tentative or associated IDs, velocities, missed sightings and spatial relationships. It abstains on ambiguous matches; missing observations are not proof of occlusion or destruction. Tracking is read-only and local; no action dispatch, inferred rewards or champion promotion occurs. Python `ObjectTracker` also accepts validated scenes with unverified semantic labels from a separately authorized perception backend.

## Visual objective discovery

Run `cv-play --profile .cv-play/reasoning objective-discover` on a fresh directory, then `cv-play --profile .cv-play/reasoning objective-evaluate ID` using the returned artifact ID. This collects bounded real executions in a reserved offline reference fixture, discovers candidate visual associations with positive/negative native reward and termination, rejects weak candidates on development data, and evaluates accepted frozen candidates on public holdout layouts. It does not discover native reward from screenshots alone or enable proxy-based promotion. Artifacts are bounded canonical JSON in SQLite; no model requests or live input occur.

## Learned visual mechanics and world model

Run `cv-play --profile .cv-play/world world-train` on a new path and `cv-play --profile .cv-play/world world-evaluate ID` using the returned artifact ID. The finite world model estimates next descriptor-count state, reward and termination from actual native-labeled train transitions. It reports empirical support and confidence and abstains when a state/action is unknown or ambiguous. Development validation is separate from fitting; holdout is read-only and public. These predictions are not native feedback and cannot promote policies.

## Generated simulator

After `world-train`, use `cv-play --profile .cv-play/world simulator-generate WORLD_ID`, followed by `simulator-evaluate SIMULATOR_ID`. The simulator is automatically generated as a bounded declarative graph, derived from supported reachable world-model transitions. It can execute symbolic rollouts locally but is not a game environment or native reward source. Generation rechecks the reserved development observations; evaluation compares frozen one-step and full-trajectory predictions with public holdout executions. Unknown transitions stop rather than inventing outcomes.

## Dynamic planning and curriculum

After `simulator-generate`, use `cv-play --profile .cv-play/world planning-train SIMULATOR_ID`, then `planning-evaluate PLANNING_ID`. The planner performs bounded receding-horizon search over supported simulator edges and proposes one authorized action at a time through the ordinary broker. Unexpected actual consequences invalidate an edge for that episode; recovery is bounded and unsupported plans stop. Training schedules a one-action visual subgoal before the complete native-reward task and advances or regresses based on actual outcomes. Independent real holdout episodes compare native returns against a paired random baseline. This is scaffolded curriculum scheduling on the offline reference fixture, not general autonomous task synthesis or neural optimization.

## Global declarative knowledge library

Export an exact version using `cv-play --profile SOURCE knowledge-export --game stages --version VERSION --library LIBRARY`. List candidates using `cv-play knowledge-list --library LIBRARY [--source-game stages]` and search a bounded local RGB PNG with `cv-play knowledge-search --library LIBRARY --target-game gates SCREENSHOT.png`. The library is separate from all game-specific champion stores. Search filters matching visual predicates and authorized action types, not proven applicability; no actions are executed and no rewards or promotion authority transfer. Initial support is restricted to declarative skills from registered offline reference games.

## Controlled cross-game transfer

Export an anchor-game declarative champion to a separate library, then run `cv-play --profile .cv-play/transfer transfer-train --library LIBRARY` on a fresh directory. Evaluate with `cv-play --profile .cv-play/transfer transfer-evaluate ID`. Compatible skills are tested on actual independent distractor-fixture initial-click episodes against a scratch relative learner; development checks precede frozen public holdout. This measures sample efficiency for the initial subtask, not completion of the full moving game. No target champion is installed.

## Isolated parallel rollouts

Run `cv-play --profile .cv-play/parallel parallel-collect --workers 2 --episodes 8 --seed 0` on a fresh directory. Spawned workers write separate native training profiles for a fixed offline game and a seeded random policy. The parent verifies recordings, orders results by episode index and writes a completion manifest only after successful collection. Use `cv-play parallel-benchmark --workers 2 --episodes 16` to compare actual one-worker and multi-worker throughput and deterministic transition equivalence. Limits: four workers and 64 episodes; no live input, shared mutable learner, or automatic champion promotion. Failed collections may leave partial profiles without a completion manifest.

## Shared batched neural inference

Install the neural extra and use an existing neural-chain checkpoint (for example from `dqn-train`). Run `cv-play --profile .cv-play/batch batch-collect --source SOURCE CHECKPOINT --workers 2 --episodes 8 --batch-size 2`. The source is read-only and the target must be fresh. A single parent model serves bounded screenshot requests from independent spawned workers, verifies their native recordings, and publishes a completion manifest. Use `cv-play batch-benchmark --source SOURCE CHECKPOINT --workers 2 --episodes 16 --batch-size 2` to measure actual throughput against batch size one with the same worker count, and check trajectory equivalence. The 10 ms coalescing window is not a hard latency guarantee; queue latency and inference throughput are measured explicitly. Small CPU workloads may be slower; GPU performance is not established by CPU CI.

## Automated algorithm and parameter tuning

Install the neural extra, then run `cv-play --profile .cv-play/tuning tuning-train --workers 2 --seed 0 --device cpu` on a fresh directory. It collects 64 native training episodes in isolated profiles, compares supervised warm start and DQN at two fixed learning rates under equal optimizer-step budgets, and freezes all four checkpoints. The warm-start candidate uses only native-positive examples while DQN uses all native transitions; equal updates do not imply equal computational cost. Selection uses only paired development runs and must beat initialized and random baselines. Run `cv-play --profile .cv-play/tuning tuning-evaluate ID --device cpu` using the returned artifact ID to verify the source dataset, repeat the pinned development gate, and evaluate only the selected checkpoint on public holdout. Use the same device and runtime versions. No automatic champion replacement, unlimited search or guarantee of hardware speedup.

## Experimental supervised hybrid playback (native Windows)

Run only against an authorized offline game in a reversible state. Use a separate profile and a previously reviewed visual skill catalog (schema from reactive gameplay), or its frozen champion:

```powershell
cv-play --profile .cv-play/hybrid-game hybrid-live --hwnd 123456 --keys a,s,d --goal "Practice movement" --skills skills.json --authorize
```

For mouse-only playback, omit `--keys` and use `--actions click,drag --buttons left` with an authorized pointer catalog. `live` and `reactive-live` also accept pointer-only scopes; `visual-explore-live` remains explicitly key-only. F12 remains the emergency stop, not an allowed game input.

Optional `--authorize-model --endpoint http://127.0.0.1:8080/v1 --model YOUR_MODEL` permits selected screenshot uploads to the explicitly configured endpoint. Requests are bounded, stale and changed frames abstain. F12 and a separate cooperative heartbeat monitor stop input on supported paths. `--objective objective.json` records visual proxy diagnostics, never native reward. Run `capture-demo`, `watchdog-demo` and the existing integration validation first. Recordings contain game screenshots; do not capture sensitive content. Native interactive operation, endpoint latency, controller hardware, human demonstrations and learning arbitrary desktop games remain unverified. A hard crash can leave inputs held; the watchdog does not inject release events.

## Local graphical workspace (experimental)

Run `cv-play serve --workspace .cv-play-app --port 8765` and open the exact tokenized loopback URL printed in your terminal. The token grants access to this local service; do not share it. A new service process creates a new token. Stop with Ctrl+C; active work is asked to stop cooperatively. Managed profiles are isolated under the workspace and compatible with the existing CLI profile format. Do not edit the workspace concurrently with the service or expose the loopback port using a proxy/tunnel. Saving model metadata does not send network requests. Refresh models explicitly authorizes a metadata GET; Test saved model explicitly authorizes bounded synthetic-color vision probes. No external CDN or frontend build is required.

The Live gameplay page defaults to offline preview. Native Windows supervision requires `cv-play serve --enable-native`, an explicitly scoped Windows profile, an authorized visible game window and confirmation for each session. The five-second focus delay does not activate or switch windows automatically. Use F12 for immediate cooperative stop from the foreground game; browser stop uses the same owner-thread action guards. Preview mode never dispatches input. Play reviewed catalog uses only the supplied bounded declarative catalog or existing profile champion and makes no remote model requests. Model-assisted play is separate: save model and thinking settings, authorize the exact endpoint/model and screenshots for each session, and set a request budget of 1–16 (default 4). Delayed model decisions require a fresh exact recapture of the original pixels and geometry. Animated screens may abstain. No automatic promotion or native learning is claimed. The displayed JPEG is a human preview, not learning evidence. Native hardware operation remains unverified; hard-crash input release is not guaranteed.

The Training page starts bounded durable reference jobs (pause/cancel after an iteration), and separate fixed-fixture CPU learning runs with explicit holdout evaluation. Interrupted runs are not silently recovered. The Knowledge & replay page shows recent native-qualified candidates, evidence, immutable versions and recorded session frames with checksum validation. Catalog validation is data-only; copying to live setup does not authorize or start input. The viewer reports structural recording completeness, not independent validation of reward authenticity. Use the existing CLI for workflows not exposed in the dashboard.

## Distribution builds

Use Python 3.11 or 3.13 and a virtual environment. Install the pinned build tools with `python -m pip install -r requirements-build.txt`, then build with `python -m build --no-isolation`. The wheel includes the local web UI; ordinary installation requires Pillow only. Optional extras: `[neural]` for PyTorch, `[external]` for Gymnasium/Pygame and `[dev]` for pytest. Windows native gameplay requires native Windows Python, not WSL. The optional [x11] extra enables the limited native Linux backend; see [Linux X11 limitations and setup](docs/native-linux-x11.md). For CPU-only neural installations, install the matching CPU PyTorch wheel from its official CPU index first. GPU builds depend on the local driver and PyTorch platform support.

Run `python scripts/verify_distribution.py` to build twice with fixed source epoch, compare archive member content, and install the wheel and source distribution in separate fresh environments outside the repository. This tests deterministic member contents in one environment, not byte-identical compressed archives across platforms or fully locked transitive runtime dependencies. CI runs this check on Linux and Windows.

## Resource planning

`cv-play resource-plan --episodes 8 --workers auto` reports CPU slots, available memory and a conservative allocation. Add `--device cuda --gpu-mib 512` for an explicitly requested PyTorch CUDA probe. CUDA requests never silently fall back to CPU. `--workers auto` is supported by parallel, batched, iterative and tuning CLI workflows; existing numeric worker settings retain their original bounds. Automatic planning reserves one CPU slot where possible and 512 MiB of known available memory, estimates 256 MiB per worker, and limits the pool to four workers. These are admission estimates, not process memory caps; external allocations and GPU memory can change. Linux discovery considers affinity and cgroup v2 limits visible at the standard mount; Windows uses available physical memory. Unknown memory permits one automatic worker. The dashboard exposes CPU/memory diagnostics only.

## Remove or restore dashboard profiles

Game library → Remove profile hides the selected managed profile through an atomic local metadata transaction. Its UUID directory, recordings, model settings and knowledge are retained; restore it from Removed profiles. Removal is blocked while an application job is active or a profile-local durable training/experiment claim is outstanding. Stop external CLI writers first. Archived profiles count toward the workspace profile limit; older dashboard versions do not recognize the archive marker. Back up before any manual filesystem maintenance.

## Workspace storage maintenance

Stop the service and all external CLI writers before maintenance. Commands:

```sh
cv-play workspace-storage usage --workspace .cv-play-app
cv-play workspace-storage backup --workspace .cv-play-app --backup ./backups
cv-play workspace-storage verify --backup ./backups/BACKUP_ID
cv-play workspace-storage restore --backup ./backups/BACKUP_ID --workspace ./restored-workspace
cv-play workspace-storage retention --backup ./backups --keep 3
```

Backup uses SQLite's snapshot API and hashes every copied regular file; it publishes a new directory only after verification. Restore requires a new destination and verifies member hashes and SQLite integrity. A service/maintenance lease rejects overlapping supported processes; external CLI writers must be stopped separately. Retention is an explicit **plan only** for old verified backup IDs, never automatic deletion of recordings or learning data. The local filesystem is trusted; checksums detect corruption, not malicious rewriting of both manifest and data. Inventory is bounded to 20,000 entries and 16 GiB. Keep an independent backup on another device. No crash-resume or cross-process transaction across databases is implied.

## Public multi-genre qualification

`cv-play --profile .cv-play/qualification qualification-train` trains six independent bounded reference tasks (board game, platformer, management, racing, turn-based quest and discrete logistics strategy) using only visual observations and native outcomes. Optionally select a subset with `--games racing rpg strategy`. Development reports are frozen with the declarative catalogs. Run `cv-play --profile .cv-play/qualification qualification-evaluate ARTIFACT_ID` separately to replay public training/development and evaluate the frozen catalogs on reserved seeds. Compare paired empty and seeded random controls within each game; report native reward coverage, positive terminal rate, action budget, model calls and overlap, without averaging incomparable rewards across games. A failed gate is a valid result. These are small public synthetic fixtures, not a claim of commercial-game mastery or real-time RTS control.

## Local system qualification

Run `cv-play system-qualify` for bounded local HTTP latency and observation capture metrics plus authorization/security-header checks. The JSON report includes latency percentiles, capture statistics and functional pass/fail checks, not hardware-independent speed thresholds. The service has a fixed request-read deadline in addition to its inactivity timeout; incomplete requests cannot keep a connection slot indefinitely. No model calls, native input, external requests or GPU activity are performed by this command. CI runs the diagnostic on Linux and Windows.

See [reasoning model and structured-output compatibility](docs/reasoning-gateway.md) for provider-specific reasoning controls, automatic JSON fallback, adaptive token budgets and diagnostics.


### Repeated multi-algorithm qualification (v2)

The original qualification commands retain their v0.9.0 meaning.
Run a new comparison with a separate unused directory:

```sh
cv-play --profile .cv-play/comparison qualification-compare-train --games racing rpg --episodes 4 --steps 24 --repetitions 3
cv-play --profile .cv-play/comparison qualification-compare-evaluate ARTIFACT
```

By default compare finite, adaptive, relative and Monte Carlo credit learners.
With the optional neural extra installed, explicitly include `dqn-v1` and
`actor-critic-v1` with `--algorithms`. Unsupported DQN pointer scopes
are reported, not silently substituted. CPU neural runs can be expensive.
Evaluation replays training/development and checks exact policy digests first;
use the same runtime and thread settings. See [roadmap](docs/roadmap.md)
for budget, split, qualification and interpretation limits.

### Unified adaptive qualification (v3)

The training dashboard includes an adaptive six-genre run. CLI equivalents:

```sh
cv-play --profile .cv-play/unified qualification-unified-create --neural
cv-play --profile .cv-play/unified qualification-unified-advance
# repeat the advance command until the state is ready
cv-play --profile .cv-play/unified qualification-unified-advance --holdout
cv-play --profile .cv-play/unified qualification-unified-status --game racing
```

Omit `--neural` for dependency-free learners (install `.[neural]` for CPU
neural candidates). Each game is a durable boundary; a partially interrupted
claim is not automatically repeated. Selection uses only development feedback.
Holdout requires explicit authorization and replays all training/development
evidence before accessing any holdout seed. A completed evaluation may qualify
zero games. See [release notes](docs/releases/v0.10.0.md) for measured results
and limitations.


### Learning experiments in v0.12.0

- [Recorded visual objectives](docs/visual-objectives.md), [lifecycle recognition](docs/visual-lifecycle.md), [supervised exploration](docs/visual-exploration.md) and [operator demonstrations](docs/operator-demonstrations.md) remain available from v0.11.0.
- The opt-in v2 comparison candidates now include temporal-dqn-v1,
  temporal-control-v1, ppo-v1, model-based-v1 and td-control-v1.
- [Accelerated DQN](docs/accelerated-training.md) collects verified
  neural-chain rollouts with shared batched inference and optional explicit
  CUDA FP16/BF16 training.
- [Fresh learning search](docs/learning-search.md) compares bounded
  hyperparameter configurations and evaluates development-selected policies
  on reserved public seeds, separately for reference and external games.

See [v0.12.0 release notes](docs/releases/v0.12.0.md) for measured evidence.
This remains a research preview; native Windows and GPU performance,
unseen-game learning and automatic live promotion are not qualified.

### Persistent learning in v0.13.0

The new workflows are described in [visual memory](docs/visual-memory.md), [guarded subgoal mining](docs/visual-subgoals.md), [continual DQN](docs/continual-dqn.md), [continuous offline play](docs/continuous-play.md), and [longitudinal evaluation](docs/longitudinal.md). See [v0.13.0 release notes](docs/releases/v0.13.0.md) for measured evidence and limitations.

### Active learning experiments in v0.14.0

The new workflows are described in [active collection](docs/active-collection.md), [compute-matched learning curves](docs/active-learning.md), [reserved adapter and visual variation probes](docs/active-transfer.md), and [durable active training and dashboard](docs/active-run.md). See [v0.14.0 release notes](docs/releases/v0.14.0.md) for measured evidence and limitations. CPU only for these experiments; no native desktop learning, actual CUDA validation or unseen commercial-game qualification claim.

### Robust visual learning in v0.15.0

See [visual robustness](docs/visual-robustness.md), [self-supervised encoders](docs/self-supervised.md), [advanced DQN ablations](docs/advanced-dqn.md), [extended research](docs/research-run.md), and [research dashboard and CLI](docs/research-dashboard.md). See [v0.15.0 release notes](docs/releases/v0.15.0.md) for measured outcomes and limitations. These workflows are CPU-only; six-genre qualification remains 0/6.

### Learning reliability in v0.16.0

See [dueling validation](docs/dueling-validation.md), [palette learning](docs/palette-learning.md), [strategic learning](docs/strategic-learning.md), [extended reference evaluation](docs/extended-reference.md), and [reference dashboard](docs/reference-dashboard.md). See [v0.16.0 release notes](docs/releases/v0.16.0.md) for measured outcomes and limitations.

### Transferable representations in v0.17.0

See [foreground-relative representations](docs/relative-learning.md), [multi-source encoders](docs/multisource-encoder.md), [persistent retrieval](docs/transfer-retrieval.md), [few-shot adaptation](docs/few-shot-adaptation.md), and [transfer validation dashboard](docs/transfer-dashboard.md). See [v0.17.0 release notes](docs/releases/v0.17.0.md) for measured evidence and negative transfer outcomes.

### Experience efficiency in v0.18.0

See [native experience diagnostics](docs/experience-diagnostics.md), [success-aware replay](docs/success-replay.md), [causal action context](docs/causal-context.md), [adaptive exploration](docs/adaptive-exploration.md), and [learning validation dashboard](docs/learning-validation-dashboard.md). See the [v0.18.0 release notes](docs/releases/v0.18.0.md) for integrated measured outcomes and limitations.

### Converting successful experience in v0.19.0

See [successful trajectory corpus](docs/success-corpus.md), [native success conversion](docs/success-conversion.md), [causal replication](docs/causal-replication.md), [hybrid conversion](docs/hybrid-conversion.md), and [conversion validation dashboard](docs/conversion-validation.md). See the [v0.19.0 release notes](docs/releases/v0.19.0.md). See the [v0.20.0 release notes](docs/releases/v0.20.0.md).


### Persistent offline Live Play learning (Phase 4)

See [offline Live Play learning](docs/live-learning.md) for the explicit learning and frozen evaluation modes, reward provenance, separate evidence ledger, reproducibility, and limits.


### Offline recording maintenance

Stop the dashboard service and all external CLI writers before running `cv-play workspace-storage frame-dedup-plan --workspace .cv-play-app`. Inspect the estimate, then explicitly confirm the exact plan token with `cv-play workspace-storage frame-dedup --workspace .cv-play-app --confirm-plan TOKEN`. Only checksum-verified referenced frames in complete recordings of the same managed profile may share an inode. Existing paths and bytes are preserved; never edit these immutable PNGs in place. Unsupported filesystems may refuse hardlinks. Deduplication shares file metadata with the source inode; identical mode/owner fields are required. On Windows, new links also require matching readable full security descriptors and attributes, with no named data streams; unverifiable metadata causes refusal. See [Windows storage qualification](docs/windows-storage-metadata.md). An interrupted operation may leave a temporary alias; `cv-play workspace-storage frame-dedup-recover --workspace .cv-play-app` removes only fully verified temporary aliases. Backups and restored workspaces retain independent copies. No recordings are deleted.

Use Diagnostics → Inspect storage for logical and unique file bytes, or Review recording retention for an age/quantity inventory. `cv-play workspace-storage recording-retention-plan --workspace .cv-play-app --keep 10 --older-than-days 30` provides an offline review. All recordings remain protected; arbitrary research-artifact dependencies have not been exhaustively resolved. No automatic deletion or cleanup of raw evidence is enabled. See [storage maintenance](docs/storage-maintenance.md).


### v0.21.0
See [measured release notes](docs/releases/v0.21.0.md), [offline learning](docs/live-learning.md), [storage maintenance](docs/storage-maintenance.md), and [native qualification](docs/native-windows-qualification.md).


### Experimental Wayland feasibility

`cv-play wayland-check` reports advertised desktop portal capabilities without requesting permission, capturing pixels or injecting input. This is a diagnostic only; Wayland gameplay is not enabled. See [Wayland feasibility design](docs/native-wayland-design.md).

### v0.26.0

Wayland feasibility and Live Play authorization. See [release notes](docs/releases/v0.26.0.md) and [native Wayland design and interactive qualification](docs/native-wayland-design.md). Production Wayland gameplay is not enabled.

### v0.25.0

Managed Linux desktop qualification. See [release notes](docs/releases/v0.25.0.md), [Linux X11 setup and qualification](docs/native-linux-x11.md), and [operator retest guide](docs/native-stabilization-retest.md). Openbox is tested on isolated Xvfb; other window managers, compositors, physical multi-monitor/scaling and Wayland remain unqualified.

### v0.24.0

Native Linux/X11 testability and native Live gameplay diagnostics. See [release notes](docs/releases/v0.24.0.md), [Linux X11 setup](docs/native-linux-x11.md), and [operator retest guide](docs/native-stabilization-retest.md). The Linux backend is limited to a local, single-screen uncomposited display with directly mapped windows; Wayland and general window-manager support remain future work.

### v0.23.0

Native Live gameplay stabilization following the December 13 session review. See [release notes](docs/releases/v0.23.0.md), [native visual states](docs/native-visual-state.md), [capture regions](docs/native-capture-region.md), [control observations](docs/native-control-observations.md) and [live telemetry](docs/native-live-telemetry.md). Control observations are opt-in and do not establish causal control mappings or game rewards. Real Windows and provider qualification remain outstanding.

### v0.22.0
See [mixed-action learning](docs/mixed-live-learning.md), [causal context](docs/mixed-causal-context.md), and [measured release notes](docs/releases/v0.22.0.md).
