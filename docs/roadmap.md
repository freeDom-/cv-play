# Roadmap and acceptance status

| Phase | Current status | Next acceptance criteria |
|---|---|---|
| P0 architecture | Initial specification and ADRs | Expand versioned schemas, threat model and platform contracts |
| P1 environment | Partial: CLI, demo, experimental Windows window/key capture, session recording, latched F12 polling and Windows session-local input lease, opt-in action v2 holds/chords and client-area mouse actions | Interactive native validation, controller, supervised action sequences, process-external watchdog |
| P2 model gateway | Partial: vision chat completions, validated JSON, request budgets, bounded retries/deadlines, profile model configuration, capability-scoped extended action proposals | Actual endpoint integration tests, provider capability detection, UI, stream capture |
| P3 discovery | Partial: evidence, hypotheses, basic outcome-driven key, finite action and bounded adaptive visual/temporal exploration, grouped hypothesis outcomes, optional visual proxy objectives, persistent controlled reference experiments, relative anchors and moving layouts, durable explorer memory, automated evidence-based hypothesis scheduling and offline holdout-validated visual reward proxies | Semantic state recognition, independent model-driven hypothesis design, safe live experiments, curriculum, knowledge retrieval, causal objective discovery |
| P4 tool generation | Partial: declarative single-pixel/composite key tools and v3 extended-action skills, staged model-generated Python, immutable registry, independent fixtures and explicit approval, experimental Docker isolation, bounded behavioral repair, separate holdout validation and reference playback, action-v2 Python proposals with exact capability-scoped validation/approval and bounded refinement, v4 relative skills, bounded composable plans | Stronger isolation, live integration, general composition and transfer |
| P5 gameplay | Partial: frozen key/extended skill-only or model-assisted loop, bounded extended model actions, approved action-v2 reference playback, bounded hierarchical plans with catalog-only model proposals and observation-selected alternatives, benchmark-gated policy selection | Dynamic replanning, richer arbitration, recovery and human takeover |
| P6 training/evaluation | Partial: episode iterations, champion comparison, persisted versions, provenance-aware rewards, promotion compare-and-swap, opt-in efficiency tie-breaks, rollback, configurable seed benchmarks, trial-level checkpoints, paired Python tool benchmarks and workflow audit, logs and analysis, durable iteration-level training jobs, multi-policy paired benchmark and immutable selections | Exact mid-episode recovery, parallel workers, broader independent evaluation, replay UI, improvement proposals integrated into training |
| P7 advanced learning | Planned | Validated simulator generation, algorithm registry, RL/imitation/self-play |
| P8 real-time | Planned | Timestamped streaming, reactive policies, latency benchmarks |
| P9 transfer | Planned | Global skill library, held-out games and applicability checks |
| P10 scaling | Planned | Isolated workers and resource-aware scheduling |
| P11 production | Planned | Web UI, packaging, security verification, backups, retention, migrations and upgrades |

## Initial vertical slice acceptance

The deterministic visual reference game must be solvable through exploration without supplying the policy the control mapping. It must persist evidence, generate safe executable visual tools, improve a frozen candidate over an empty baseline, reject a tied challenger, and replay later with no model calls. Record screenshots and action outcomes and expose offline analysis. Automated tests must check invalid decisions, stale frames, conflicting tools, storage quota and unverified evidence. This slice is not the full P0–P6 milestone: native live validation and broader functionality remain open.

## Subsequent reference environments

A second synthetic puzzle fixture (GatePuzzle) now tests off-center visual cues and four controls. The independent TicTacToe fixture now covers turn-taking and delayed rewards. Next: platformer, management simulation, RTS and RPG. Keep game-specific implementations outside the framework. Reserve independent game instances and held-out mechanics for evaluation. Document failures and avoid claiming universal game mastery.

`TargetPuzzle` is a third synthetic fixture requiring click, timed hold and drag proposals. It tests action-v2 tools and finite generic extended-action exploration, declarative champion playback and resettable experiments, not autonomous discovery of real-game controls.

Integration feedback: bounded model retries, safe diagnostics, profile endpoint settings, composite conjunction skills, pinned evaluation seeds and explicit champion rollback are implemented in the integration follow-up. Real gateway validation, semantic state recognition, independent held-out mechanics and fully resumable training remain open. See [integration feedback](integration-feedback.md).


`MarkerPuzzle` adds a fourth deterministic fixture, with off-grid click/drag targets and a narrow hold window. The adaptive explorer uses image-derived region candidates, progressive spatial/temporal samples and state-local direct-feedback memory with explicit budgets. Compare it with the original finite policy on identical seeds and fresh profiles. Next discovery priorities: independent mechanics and moving targets, relative visual action representations, semantic state abstraction, durable search memory and model-driven experiment scheduling. These are not completed by the marker fixture.


After PR #10: v4 relative pointer skills and an anchor reference fixture introduce bounded localization at unseen reset positions. Next: randomized multi-stage layouts, distractors, richer state recognition and independent held-out mechanics; then durable exploration/training, autonomous hypotheses, independent board games, composition, policy selection, reward discovery and planning.

## Roadmap increments #11–20

PRs #11–19 delivered the bounded reference implementations described in [status](status.md): relative skills, moving layouts, persistent exploration, durable training jobs, hypothesis scheduling, TicTacToe, composed plans, champion policy selection and offline reward discovery. PR #20 adds bounded hierarchical gameplay with catalog-constrained model proposals and the same native-reward benchmark gate. These are incremental acceptance tests, not completion of all P0–P6 criteria. Native Windows input and real model-provider behavior require supervised integration validation; broader game generalization, adaptive strategic replanning, exact recovery, neural learning, real-time streaming, transfer, scaling and production UI remain open.

## Roadmap increments #21–30

| PR | Implemented increment | Remaining acceptance gap |
|---|---|---|
| #21 | Profile health diagnostics, cooperative external stop, loopback HTTP vision checks | Hard aggregate quota/retention, native Windows and actual model provider verification |
| #22 | Independent timing and resource tasks, paired public split benchmarks | Sealed holdout and real-game generalization |
| #23 | Bounded local/vision-model scene descriptions and approximate retrieval | Robust semantic identity and perception validation |
| #24 | Temporal observations, movement descriptors and passive samples | Causal discovery and persistent semantic identity |
| #25 | Native-only trajectory credit assignment and paired evaluation | Generalized strategic learning, neural policies |
| #26 | Controlled multi-action hypothesis experiments and refinement | General symbolic mechanics and real-game experimentation |
| #27 | Bounded recovery among frozen alternatives | General dynamic subgoal synthesis and live recovery |
| #28 | Durable autonomous exploration/experiment/evaluation loop | Exact crash recovery and experiment-driven candidate synthesis |
| #29 | Local reactive scheduling and clock-driven reference gameplay | Real native desktop latency and asynchronous capture pipelines |
| #30 | Optional external educational environment library with paired pixel-only benchmark | Native commercial-game platformer/RTS/management validation and unseen mechanics |

See the linked [status](status.md) and [external integration guide](external-games.md). These are bounded research increments, not completion of the original universal game-learning goal. Next research priorities: pluggable algorithm interfaces, replay-based RL, neural visual policies, imitation, self-play, validated simulator generation, transfer and parallel isolation; then UI and production packaging. Release numbers remain unchanged until an explicit release decision.

## Learning infrastructure increments #31–35

| PR | Target | Acceptance criteria |
|---|---|---|
| #31 | Versioned learning algorithm registry | Existing explorer and credit construction use trusted registry; no change to dispatch, persistence or promotion |
| #32 | Unified replay buffer | Bounded persistent provenance-aware experience, reproducible sampling and split isolation |
| #33 | Checkpoint registry | Immutable scoped configuration and checkpoints, integrity verification and explicit rollback |
| #34 | Independent benchmarks v2 | Held-out mechanics/layouts, split isolation and paired metrics |
| #35 | Integration validation | Operator-run Windows and real endpoint checks, capture/inference/dispatch latency reports |

Neural learning, arbitrary plugin loading and real desktop validation are not established by #31. Release 0.2.0 marks the #35 milestone.

## Advanced learning increments #36–40

| PR | Target | Acceptance |
|---|---|---|
| #36 | Optional neural visual encoder/policy | Trainable pixel encoder, scoped discrete actions, safe weights and paired CPU benchmark |
| #37 | DQN | Native replay targets, target network, bounded exploration, reserved evaluation |
| #38 | Actor-critic and extended action learning | Scoped action kinds, coordinates and timing, bounded native-return optimization |
| #39 | Imitation | Provenance-aware demonstrations, train/validation isolation and frozen evaluation |
| #40 | Self-play | Frozen opponents, role-balanced paired matches and benchmark-gated policy improvement |

Keep PyTorch optional and legacy learning methods unchanged. GPU support requires operator validation; synthetic tests do not establish arbitrary-game mastery. Releases remain explicit decisions.

### Advanced-learning milestone limits

PRs #36–40 target bounded offline neural warm start, native replay DQN, finite parameterized actor-critic, recorded demonstration behavior cloning and frozen-generation two-player self-play. Continuous action optimization, live human recording, exact neural optimizer resume, general world models, transfer and real desktop validation remain future increments. Public reference benchmarks do not prove universal learning. The 0.3.0 release covers PRs #1–40, including the completed advanced-learning increment.

## Release milestones

- 0.1.0: initial framework, PRs #1–30.
- 0.2.0: learning infrastructure, PRs #31–35.
- 0.3.0: advanced neural learning, PRs #36–40.
- 0.4.0: autonomous reasoning, PRs #41–45.
- 0.5.0: transfer and scaling, PRs #46–50.
- 0.6.0: real-time desktop foundations, PRs #52–56.
- 0.7.0: unified offline learning foundations, PRs #57–61.
- 0.8.0: local application service and graphical workspace, PRs #63–67.
- 0.9.0: production-readiness and qualification foundations, PRs #69–73.
- 0.10.0: adaptive autonomous learning, PRs #75–80.

## Autonomous reasoning increments #41–45

| PR | Target | Acceptance criteria |
|---|---|---|
| #41 | Semantic game state and tracking | Bounded scene identity association, motion, uncertainty, read-only recording diagnostics |
| #42 | Objective discovery | Generate descriptive candidate reward/terminal cues, native-labeled train/development separation, reject misleading cues |
| #43 | Learned mechanics/world model | Action-conditioned next-state/reward/terminal estimates, calibrated abstention and independent prediction metrics |
| #44 | Simulator generation | Generate bounded declarative simulators from learned transitions; validate against reserved observed trajectories, no executable imports |
| #45 | Dynamic planning/curriculum | Bounded planning with learned models, real feedback, recovery and adaptive task selection; independent native evaluation |

Retain the action broker and native reward authority. Predictions and simulations are not native game evidence. Release 0.4.0 covers the autonomous reasoning increment. Next priorities: cross-game transfer and isolated parallel learning.

## Transfer and scaling increments #46–50

| PR | Target | Acceptance criteria |
|---|---|---|
| #46 | Global game knowledge library | Bounded immutable declarative candidates, explicit source provenance, read-only search, no implicit promotion |
| #47 | Cross-game transfer | Capability and visual applicability checks, target-native controlled validation, paired scratch baseline |
| #48 | Isolated parallel environment workers | Independent offline profiles, bounded process concurrency, deterministic seed assignment, explicit failures |
| #49 | Batched neural inference | Frozen scoped model, bounded batch/queue limits, equivalent decisions and measured throughput |
| #50 | Automated algorithm/parameter tuning | Fixed search budget, development-only selection, frozen independent holdout comparison and no simulated promotion |

Release 0.5.0 covers the transfer and scaling increment. Next priorities: asynchronous capture, real-time desktop control, advanced input and supervised native desktop validation. Preserve all native-evidence and input-authorization boundaries.

## Real-time desktop increments #52–56 (v0.6.0)

| PR | Target | Acceptance |
|---|---|---|
| #52 | Asynchronous capture | Owner-thread source lifecycle, bounded latest-frame mailbox, freshness, latency and shutdown diagnostics |
| #53 | Hybrid real-time gameplay | Concurrent bounded proposals, fresh-frame arbitration and guarded owner-thread dispatch |
| #54 | Advanced input | Capability-scoped sequences and controller interface, cancellation and cleanup |
| #55 | External watchdog | Independent liveness monitoring, emergency stop and fault-injection validation |
| #56 | Supervised native integration | Explicit authorization, endpoint and desktop validation, demonstrations and diagnostics |

Native Windows input, actual endpoints and physical controllers require separate operator validation. Release 0.6.0 covers the bounded real-time foundations, not validated native learning or guaranteed hard-crash input release.

## Unified autonomous learning increments #57–61

| PR | Target | Acceptance |
|---|---|---|
| #57 | Common learning orchestration | Durable bounded train/development/holdout phases for trusted relative and neural algorithms |
| #58 | Recoverable neural training | Numeric optimizer and RNG checkpoint integrity, deterministic resumed update equivalence |
| #59 | Iterative distributed learning | Verified isolated native rollouts, shared learner and frozen evaluation |
| #60 | Autonomous skill improvement | Bounded candidate proposal, validation, refinement and native benchmark gate |
| #61 | Adaptive strategy | Development-only curriculum, transfer and algorithm decisions with independent frozen evaluation |

Keep native provenance, no automatic approval of generated code, and no holdout-based selection. Release 0.7.0 covers these bounded offline learning foundations. Exact whole-episode/GPU recovery, continuous native learning and general game mastery remain open. Next milestone: application service and graphical UI.

## Application service and UI increments #63–67 (v0.8.0)

| PR | Target | Acceptance |
|---|---|---|
| #63 | Local application API | Versioned loopback API, session token, origin/host checks, bounded requests and cooperative jobs |
| #64 | Game library and configuration | Isolated managed profiles, capability scope, model metadata and responsive local UI |
| #65 | Training dashboard | Bounded existing learning/training workflow, durable progress and explicit pause/cancel |
| #66 | Live supervision | Fresh preview, native opt-in authorization, cooperative stop and watchdog reliability |
| #67 | Knowledge and replay | Read-only evidence, policy history and bounded validated recording review |

No external bind, arbitrary commands, browser-supplied code, implicit network requests or automatic native input. Real interactive desktop validation remains an operator task.

Release 0.8.0 covers these local application foundations. Next priorities: reproducible packaging, resource-aware CPU/GPU scheduling, storage retention and recovery, multi-genre qualification, and security/fault/performance validation. Native interactive desktop and actual provider/controller validation remain outstanding.

## Production qualification increments #69–73 (v0.9.0)

| PR | Target | Acceptance |
|---|---|---|
| #69 | Distribution | Pinned build tools, deterministic member contents, clean wheel/source installation |
| #70 | Resources | Conservative CPU/GPU discovery, bounded worker/memory planning, explicit device selection |
| #71 | Storage | Bounded usage, explicit retention plans, verified offline backup and restore |
| #72 | Multi-genre evaluation | Independent paired fixtures, native outcomes, frozen candidate evaluation |
| #73 | Reliability qualification | Fault injection, API hardening and measured diagnostics |

Native hardware, provider and unseen-game validation remain separate qualification requirements.

Release 0.9.0 completes the qualification infrastructure, not game mastery. The full public benchmark in PR #73 CI qualified 0 of 6 games. Next priorities: improve exploration and long-horizon credit assignment, learn transferable policies with native feedback, qualify real model providers and supervised native hardware, then independently evaluate unseen games. A 1.0 release should be evidence-gated rather than inferred from feature completion.

Integration feedback F10–F12: bounded structured-output fallback, profile reasoning controls, adaptive completion budgets and capability-specific decision prompts/normalization. Real provider compatibility/latency measurements remain required. See [reasoning gateway](reasoning-gateway.md).

## Multi-algorithm comparison and adaptive qualification (#76–80)

The gateway compatibility follow-up #75 is merged independently of this milestone.
The v1 qualification commands and 0/6 result remain unchanged.

| PR | Target | Acceptance |
|---|---|---|
| #76 | Repeated multi-algorithm qualification | Matched native action/episode budgets, split-disjoint public repetitions, development-only selection, frozen-policy digest replay, coverage and abstention diagnostics |
| #77 | Novelty-driven exploration | State/action novelty, bounded persistent search and loop avoidance; matched-budget development comparison |
| #78 | Long-horizon credit | Multi-step targets, replay sampling and temporal representation; independent sparse reward comparison |
| #79 | Transferable visual hierarchy | Relative/semantic representations and native-evidence validated transfer |
| #80 | Unified learner | Adaptive strategy and curriculum integration, dashboard and fresh independent qualification |

#81 prepares release metadata and records the reviewed 0/6 v3 qualification result. No candidate was promoted. Publication requires all seven successful CI jobs on the exact release merge. The comparison v2 uses new public split seed ranges, two seeds per
split per repetition, and legal preplayed board openings with distinct initial
frames across splits. This is a changed fixture, not a retroactive correction
of the v1 board result. Other mechanics and seeded control mappings are unchanged.
Four classical learners are dependency-free; optional CPU DQN (key-only)
and actor-critic are explicitly selected. Actor updates require native terminal
episodes; DQN accepts nonterminal step-limit transitions. Training budgets
are matched by maximum episodes and actions, not compute time or actual steps.
Coverage counts are exact-frame/action diagnostics, not semantic state or
continuous action-space coverage. Repetitions use disjoint public seed pairs,
not a statistical guarantee or secret test. Only the development-selected
algorithm per game is evaluated on holdout. Its policy digest and all
training/development results must reproduce before any holdout access.
The stored artifact is a reproducibility manifest, not a deployable neural
checkpoint. Qualification requires the existing native gate in every repetition;
same-start overlap is reported and still fails the gate.

### Novelty exploration (#77)

Opt-in `novelty-v1` comparison candidate: quantized spatial fingerprints, bounded
state/action visitation counts and recent-repeat tie breaking, existing authorized
visual/temporal action enumeration, and transactional SQLite memory stored with
episode evidence. Positive counts require native feedback; novelty is not a reward.
Frozen candidates use the existing exact visual skill predicates and native evidence
gate. The default v2 algorithm set and earlier artifacts remain unchanged.

Compare explicitly on matched public train/development budgets:

```sh
cv-play --profile NEW_PROFILE qualification-compare-train --algorithms finite-v1 adaptive-v1 relative-v1 credit-v1 novelty-v1
```

Coarse fingerprints can alias distinct states; memory caps stop exploration rather
than silently evicting records. Counts are exploration diagnostics, not semantic
coverage or demonstrated generalization. No native desktop activation or promotion.

Review: every third visit offers bounded exploitation of actions with at least
half positive native outcomes; exact recent repeats suppress exploitation.
Other visits prioritize unvisited proposals. The heuristic is not an optimal
exploration schedule and does not change frozen evaluation.

### Multi-step native replay (#78)

Opt-in `dqn-nstep-v1` comparison uses contiguous, verified episode windows of
up to three actions; discounted native returns bootstrap with the actual
horizon unless a native terminal occurred. Step-limit truncation is not a
terminal. Seeded reward-magnitude prioritized sampling with replacement uses
normalized importance weights (alpha=.6, beta=.4). These are not TD-error
priorities. The existing one-step learner, architecture and optimizer format
remain unchanged. Numeric continuation requires the same dataset/windows and
sampling RNG; regression tests exercise target synchronization after resume.
Compare on the sparse native racing, RPG and strategy fixtures with equal
maximum actions, episodes and one update per collection episode. No claim of
positive qualification. Multi-step windows supply temporal credit, not a
stacked or recurrent policy input; learned temporal observation encoders
remain a subsequent research task.

Review: validate bounded frame bytes and session identities before admitting
sequence transitions, reject nonfinite bootstrap predictions, and check exact
one-step equivalence against the legacy trainer. Multi-step off-policy returns
can be biased by exploratory intermediate actions; importance weights correct
relative replay sampling frequency, not that off-policy bias.

### Relational credit and candidate-only transfer (#79)

Opt-in `relational-v1` learns discounted native returns over an object color
inventory, bounded area bands and pairwise relative geometry. A bounded
positive-feedback progress context provides a simple two-level policy; it is
not semantic subgoal discovery. Unique click/drag anchors are represented
relative to visible objects, not source coordinates. Each episode has separate
policy state; frozen evaluation never learns or accepts source priors.
`relational-transfer-v1` selects a distinct registered source of identical
capabilities by fixed order, trains on source training seeds, then uses
positive source values only to suggest untested target actions. Target values
are learned solely from target native complete trajectories. Source training
cost and target trial counts are reported separately, and source initial
frames count toward overlap checks. Unsupported scopes are reported explicitly.
Coarse context aliases, changed control mappings and lack of useful source
matches can cause negative or zero transfer; compare to the scratch relational
arm and report failures. No claims of semantic identity or general transfer.

Review: retain the episode's bounded progress across the engine's sliding
history window; block source proposals after target-native negative feedback
even when an episode is truncated; frozen relational policies abstain unless
a positive target-native estimate exists. Report blocked source actions.

### Unified adaptive qualification (#80)

Version 3 uses fresh public split seed ranges. A short-budget pilot compares
trusted classical, novelty and relational learners and optionally CPU neural
learners. Development uses the full action budget. The development-selected
algorithm receives a larger-budget independent retraining round if its pilot
does not qualify; select the better round using development evidence only.
Report target and additional source training costs separately. This is
adaptive budget allocation and retraining, not weight continuation or
automatic tuning of arbitrary hyperparameters. Full-game boundaries are durable;
interrupted claims fail closed. Reproduce all games before any authorized
holdout, and preserve failed qualifications. No native input or promotion.

```sh
cv-play --profile NEW_PROFILE qualification-unified-create --neural
cv-play --profile NEW_PROFILE qualification-unified-advance
# repeat advance for each game, then explicitly authorize frozen holdout:
cv-play --profile NEW_PROFILE qualification-unified-advance --holdout
cv-play --profile NEW_PROFILE qualification-unified-status --game racing
```

The existing local training dashboard exposes this workflow and compact
per-game reports. CPU jobs are serialized to bound resource use; parallel
adaptive rollouts and recurrent observation inputs are not included.

Review: workspace run listings read only bounded metadata, not every stored
game report on each poll. Validate durable state/game boundaries and report
byte lengths, and require the complete frozen repetition set before holdout.
The dashboard returns compact summaries; detailed per-game evidence remains
available through the CLI. This remains a serial CPU reference workflow.

## Next priorities after v0.10.0

Proposed next milestone: visual-only objective discovery, menu and restart
recognition, supervised native exploration, operator demonstrations and
independent real-game evaluation. Actual provider, Windows and GPU
qualification remain outstanding. Stacked/recurrent visual input,
parallel adaptive rollout collection and stronger exploration/credit learning
remain research tasks. Version 1.0 is evidence-gated, not feature-count-gated.

## Visual-driven experimentation increments #82–86 (v0.11.0 target)

| PR | Target | Acceptance |
|---|---|---|
| #82 | Recorded visual objectives | Unlabeled change hypotheses, explicit operator annotations, frozen development and holdout validation; no native authority |
| #83 | Visual lifecycle | Bounded screen phase inference, restart/menu candidate validation, uncertain state abstention |
| #84 | Supervised exploration | Explicit session and action scope, bounded exploration, operator stop, visual feedback never native reward |
| #85 | Human demonstrations | Explicit recording, provenance and split isolation, imitation-assisted exploration with independent evaluation |
| #86 | Independent game integration | Real external offline game trials, matched baselines, learning diagnostics and documented native hardware limits |
| #87 | Release | Review and CI, measured results, release metadata and publication |

The v0.10.0 result was 0/6 qualified. New public results must distinguish
actual learning from successful benchmark execution. Native hardware
validation remains operator-run. No visual cue alone authorizes actions,
changes native evidence or proves game understanding.

#82 adds [recorded visual objectives](visual-objectives.md): generic completed
engine recording analysis, bounded descriptive hypotheses, human label
calibration, frozen candidate checks and conservative decoded-frame split
isolation. Actual autonomous interpretation of unlabeled cues remains open.

#83 adds [visual lifecycle recognition](visual-lifecycle.md): bounded
operator-labeled phase prototypes, ambiguity abstention, and exact recorded
menu/resume/restart candidate actions. Native input, active restart execution
and automatic semantic phase discovery remain separate tasks.

#84 adds [supervised visual exploration](visual-exploration.md) through the
existing owner-thread hybrid action broker and local dashboard. The native
path is explicitly authorized key-only exploration, no automatic restart or
learning promotion. Visual state changes never become native reward.

#85 adds [explicit operator demonstrations](operator-demonstrations.md):
interactive local screenshot/keyboard choices for registered offline
key-only games, provenance-tagged recordings, split-isolated action-label
imitation, abstention and candidate-only offline exploration hints. Native
human recording and proof of successful gameplay remain distinct.

### v0.11.0 external comparison (#86)

Paired actual Gymnasium experiments compare exact visual credit and quantized visual credit under the same budgets, with a seeded random evaluation baseline and frozen training/development replay before holdout. See [external comparison](external-comparison.md). Results are diagnostic, not cross-game qualification or native desktop validation.

## Learning effectiveness and neural acceleration (#88–93, v0.12.0 target)

| PR | Scope | Acceptance |
|---|---|---|
| #88 | Causal temporal visual representation | Episode-isolated stacks and sequence replay; equal-architecture repeated-current control; reproducible matched comparison |
| #89 | PPO with truncated trajectory learning | Native reward and correct termination/bootstrap, clipped updates, paired evaluation |
| #90 | Model-based reinforcement learning | Bounded learned transitions, uncertainty-aware candidate planning, native evaluation |
| #91 | CUDA, batched rollouts and mixed precision | Explicit device admission, resource limits, CPU compatibility, honest hardware evidence |
| #92 | Automated tuning and independent evaluation | Development-only search, fresh heldout experiments, report all negative outcomes and compute budgets |
| #93 | Release | Review, seven green CI jobs, measured results, release metadata and publication |

#88 adds opt-in temporal-dqn-v1 and temporal-control-v1 in qualification v2.
The three-frame history is oldest to newest, repeated initial frame at
episode start, advanced for both greedy and epsilon-random decisions. Replay
constructs identical causal stacks from contiguous recorded native transitions;
nonterminal step-limit truncations bootstrap. Both arms share architecture,
initialization, training budget and target synchronization; the control repeats
the current frame three times. No recurrent state, native desktop input,
standalone optimizer recovery or positive qualification claim. Existing
default algorithms, v3 selection and prior artifact behavior remain unchanged.

Review: every post-initial decision verifies the preceding action/observation
chain and training checks the digest of each actual decision stack against
the independently reconstructed recording. A stale or reused episode context
fails closed. The equal-capacity control is a diagnostic ablation; it does not
by itself prove improved temporal reasoning or generalization.

#89 adds opt-in ppo-v1, reusing the existing actor/critic network and finite
authorized action catalog. Each rollout stores the exact mixture-distribution
action probability and critic estimate; replay checks recorded native action
identity, policy generation and behavior probabilities. GAE distinguishes
native terminals from explicit step-budget truncation and uses the final
recorded observation to bootstrap only the latter. Three clipped full-batch
optimizer epochs per collected prefix; the rollout cannot be reused after
an update or a partial optimizer failure. The comparator retains the existing
complete-episode actor. Collection budgets match, but optimizer compute does
not; report it explicitly. No checkpoint/resume format change, live PPO or
positive learning claim.

Review: record and verify the full behavior action distribution, not just
the sampled action's probability. Report the final mean behavior-to-updated
categorical KL on the rollout states. Reject nonfinite updated outputs and
test tampered behavior samples and nonzero single-step policy gradients.
KL is diagnostic, not a hard trust-region bound. Frozen evaluation retains
the existing greedy actor action selection.

#90 adds opt-in model-based-v1 and td-control-v1. Both collect identical kinds
of native key-only visual evidence, update one-step TD values from complete
and truncated trajectories, and retain bounded coarse-state/action outcome
counts. Only model-based-v1 uses three-step finite-horizon dynamic programming
over modal edges with at least three observations and 80% frequency, falling
back to observed TD values for unsupported continuations. Predictions rank
actions only; they never become native feedback or simulated training data.
Record prediction agreement, support, planned actions and fallback counts
against actual observations. Visual aliasing and empirical confidence limit
generalization; matched episode budgets need not yield equal compute.
No learned neural dynamics, native input or promotion.

Review: supported modal edges additionally need evidence from at least two
collected episodes, preventing a repeated loop in one episode from meeting
the frequency gate by itself. Freeze derived planning scores and episode
support as well as native TD values and observed counts. Check the actual
recorded action against the estimate used by the policy. Repeated public
seeds still do not provide calibrated or statistically independent confidence.

#91 adds the [accelerated DQN training path](accelerated-training.md):
verified isolated neural-chain rollout groups, owner-process batched
inference and native replay, explicit resource admission, CUDA FP32/FP16/BF16
updates, FP32 master parameters, overflow accounting and numeric checkpoints.
Generalized vectorized multi-game rollouts and actual GPU performance
measurements remain future work.

#92 adds [fresh bounded learning search](learning-search.md): fixed algorithm
and learning-rate/TD-step-size grid, four public seeds per split, matched
collection budgets and recorded compute proxies, development-only selection,
all-candidate reconstruction and independent selected-policy holdout. The
reference suite and explicitly authorized third-party educational games use
separate metrics. CPU-only measured search; no generic GPU tuning or
cross-game mastery claim. CI records fresh six-genre neural and three-game
external non-neural results without requiring positive qualification.

## Persistent knowledge and continual learning (#94–99, v0.13.0 target)

| PR | Scope | Acceptance |
|---|---|---|
| #94 | Persistent visual knowledge | Verified native training import, scoped visual abstractions, alias and outcome diagnostics |
| #95 | Reusable subgoals and hierarchical skills | Native-supported bounded sequence candidates, target validation, uncertainty abstention |
| #96 | Continual learning and recovery | Persistent replay and optimizer state, exact resume boundaries, no silent evidence mixing |
| #97 | Supervised continuous gameplay | Explicit authorization, bounded sessions/recovery, cancellation and watchdog |
| #98 | Automated curricula and longitudinal evaluation | Longer bounded budgets, independent frozen learning curves and controls, measurable outcomes |
| #99 | Release | Review, seven green CI jobs, measured evidence, publication |

#94 adds [persistent visual memory](visual-memory.md), a separate local
descriptive store of verified offline training trajectories, exact/spatial/
relational identities and observed outcome associations. It does not claim
semantic understanding, grant action authority, or replace original replay.

#95 adds [guarded visual subgoal candidates](visual-subgoals.md): bounded
native-supported sequence discovery, independent memory trajectory checks,
frozen candidate reproduction, and observation/reward-guarded offline
execution with actual native diagnostics and random controls. Semantic goal
names, guaranteed seed-disjoint source data and live skills remain open.

#96 adds [recoverable continual DQN](continual-dqn.md): verified append-only
native replay manifests, completed-stage admission, atomic CPU optimizer and
RNG update boundaries, stale-writer rejection, exact resumed training tests
and numeric checkpoint export. Original source recordings remain required;
no mixed-precision resume or independent source-seed claim.

#97 adds [continuous supervised offline gameplay](continuous-play.md):
shared bounded run budgets, owner-thread dispatch, separate recording
boundaries and native-terminal-only automatic resets in registered offline
adapters. Native desktop resets and automatic policy updates remain excluded.

#98 adds [progressive longitudinal curricula](longitudinal.md): shared
verified native collection, predeclared increasing horizons, durable
continual versus fresh-stage optimizer controls and equal evaluation
budgets. All stages and development results reconstruct before frozen
holdout curves. CI measures two registered reference adapters; no
qualification, cross-game reward aggregation or automatic promotion.

## Learning effectiveness and independent validation (#100–105, v0.14.0 target)

| PR | Scope | Acceptance |
|---|---|---|
| #100 | Active experience collection | Paired guided/uniform exploration, native replay, coverage diagnostics |
| #101 | Longer-budget learning comparison | Explicit matched update/collection budgets, learning curves and independent frozen controls |
| #102 | Unfamiliar-game and visual-variation evaluation | Reserved adapter/variant scope, separate native outcomes, no unseen commercial-game claim |
| #103 | Durable training orchestration | Explicit resource and stage limits, recovery/cancel boundaries, verified persisted state |
| #104 | Dashboard and deployment readiness | Existing UI styles, diagnostic visibility, installation/compatibility/security regressions |
| #105 | Release | Review, seven green jobs, measured evidence, exact release publication |

#100 adds [active native experience collection](active-collection.md) with
two opt-in DQN comparison candidates. No reward shaping, default suite
changes or live action authority.

#101 adds [compute-matched active learning curves](active-learning.md):
predeclared longer collection horizons, persistent native replay and
optimizer state, identical minibatch sizes and update counts, all-stage
frozen evaluation against uniform, initial and random controls.
CPU research path; no guaranteed playing-strength or wall-time advantage.

#102 adds [reserved adapter and visual variation probes](active-transfer.md)
with exact key scope, final frozen source checkpoints, all-source replay
before target access, paired native random controls and no target updates.
Reserved registered adapters are not genuinely unseen commercial games.

#103 adds [durable active training orchestration](active-run.md):
checksummed per-game boundaries, cooperative lease/cancellation, explicit
training recovery, resource admission and separate non-retried holdout.
Mid-game optimizer state is not persisted by this experiment path.

#104 exposes the durable active run in the existing Training dashboard:
bounded managed runs, per-game progress, native learning diagnostics,
cooperative stop and explicit recovery/holdout, optional dependency
compatibility and API/browser tests. Existing release distribution and
local boundary checks remain mandatory.

## Robust visual learning (#106–111, v0.15.0 target)

| PR | Scope | Acceptance |
|---|---|---|
| #106 | Matched visual augmentation | Shared verified native replay, original controls, held-out visual variants |
| #107 | Self-supervised visual representation | Temporal/action-conditioned learning, numeric frozen encoders, matched downstream controls |
| #108 | Advanced DQN | Double/dueling/distributional variants and explicit replay/exploration ablations |
| #109 | Extended multi-seed research | Bounded configurable budgets, resource admission, native learning curves and uncertainty |
| #110 | Managed experiment UI | Existing application patterns, progress, recovery, comparison/export |
| #111 | Release | Review and seven green jobs, measured evidence, exact publication |

See [visual robustness](visual-robustness.md). Native evidence and frozen
holdout boundaries remain mandatory. No universal-game or positive
qualification claim. Larger experiments and real CUDA performance require
separate actual measurements.

#107 adds [self-supervised visual encoders](self-supervised.md): reward-blind
contrastive, action-conditioned temporal pixel and inverse-action objectives,
numeric encoder snapshots and matched downstream DQN curves. Extra pretraining
cost is reported separately; semantic recognition and generalization are unproven.

#108 adds [advanced DQN ablations](advanced-dqn.md): seven matched native-replay
arms from plain DQN through Double/dueling/categorical/multi-step/reward-prioritized
and noisy heads. Fixed collection does not test noisy exploration; native
reward, clipping and compute limitations are reported.

#109 adds [extended research runs](research-run.md): durable independent
repetitions, rolling native replay, numeric frozen checkpoints, larger explicit
CPU budgets and paired seed-level descriptive uncertainty. No CUDA claim.

#110 exposes the [research dashboard and CLI](research-dashboard.md): managed
CPU research configurations, single/all repetition jobs, bounded status and
comparisons, explicit recovery/holdout, compact report export and local boundary tests.


#106–110 are merged with reviewed seven-job CI. [v0.15.0 release notes](releases/v0.15.0.md) report both positive and negative measured outcomes. The next cycle should prioritize multi-seed verification of dueling/augmentation, improved palette robustness and strategic learning, not automatic promotion or a universal-game qualification claim. Release #111 retains a separate CI and publication gate.

## Learning reliability and strategic generalization (#112–117, v0.16.0 target)

| PR | Scope | Acceptance |
|---|---|---|
| #112 | Multi-seed dueling validation | Shared native replay, plain and Double controls, seed-level frozen results |
| #113 | Palette-robust visual representation | Explicit color-permutation controls, matched replay, untouched native evidence |
| #114 | Strategic exploration and credit | Longer native horizons, coverage and matched baseline, no fabricated reward |
| #115 | Extended independent cross-game evaluation | Fresh public splits, separate per-game metrics and compute budgets |
| #116 | Research workflow integration | Existing dashboard styles, bounded status and export, compatibility checks |
| #117 | Release | Review, seven green jobs, measured evidence, exact publication |

#112 adds [multi-seed dueling validation](dueling-validation.md), with
three matched learners, untrained/random controls, explicit parameter
counts, per-seed outcome differences and all-game replay before holdout.

#113 adds [global palette-invariant neural inputs](palette-learning.md), paired
color augmentation and ordinary-input controls, multi-seed native outcomes
and exact trace agreement under the heldout RGB cycle. Arbitrary recoloring
and successful learning remain unproven.

#114 adds [frontier exploration and native longer credit](strategic-learning.md),
a four-arm factorial comparison of observed-transition-guided versus uniform
exploration and one-step versus five-step credit on shared seed budgets.
No intrinsic reward, live action authority or holdout winner selection.

#115 adds [extended public reference evaluation](extended-reference.md), with
curated candidates, separate training/evaluation split widths, 2–3 repetitions,
larger explicit budgets, actual optimizer counts and all-game reconstruction
before authorized holdout. No legacy default or artifact scope change.

#116 exposes [extended reference evaluation](reference-dashboard.md) in the
existing Training dashboard, with managed bounded phase claims, explicit
holdout, compact native diagnostics and report export. Whole-phase jobs are
noncancellable; interrupted claims are not automatically retried.

#112–116 are merged with reviewed seven-job CI. [v0.16.0 measured release notes](releases/v0.16.0.md) document both positive and negative outcomes. Priority remains effective representation and learning, independent multi-seed validation, and native/CUDA testing; visual invariance alone does not qualify a policy. #117 retains its separate reviewed CI and publication gate.

## Transferable representations and learning (#118–123, v0.17.0 target)

| PR | Scope | Acceptance |
|---|---|---|
| #118 | Foreground/object-relative visual features | Matched native replay, spatial maps, alias diagnostics, visual variants |
| #119 | Multi-source transferable visual encoders | Reward-blind pretraining, numeric encoder checkpoints, balanced source accounting |
| #120 | Persistent skill and experience retrieval | Evidence-backed bounded retrieval, exact action compatibility, no automatic input |
| #121 | Few-shot adaptation | Frozen versus fine-tuned versus scratch, matched target experience and holdout |
| #122 | Independent transfer evaluation and dashboard | Reserved adapters, visual variation, multi-seed diagnostics and managed export |
| #123 | Release | Review, seven green CI jobs, measured evidence, exact publication |

#118 adds [foreground-relative visual features](relative-learning.md).
They are contrast-derived spatial hypotheses, not semantic object detection.
Native evidence, development/holdout separation and explicit authorization
remain mandatory. Negative transfer and collisions are measured rather
than hidden. No universal-game or GPU qualification claim.

#119 adds [balanced multi-source visual encoders](multisource-encoder.md),
game-local reward-blind auxiliary heads, source-only development probes and
numeric reconstruction before reuse. Reserved target experience remains zero.

#120 adds [persistent transfer retrieval](transfer-retrieval.md): bounded read-only
cross-game memory snapshots, exact capability compatibility, trajectory deduplication,
source-local outcome uncertainty and separate exported skill hypotheses. No target
action selection or automatic execution.

#121 adds [few-shot adaptation](few-shot-adaptation.md), with four matched target
learners, new target-local heads, frozen numeric encoder controls, optimizer
curves and native paired holdout deltas. Source evidence reconstructs first;
no automatic selection or qualification.

#122 adds [independent transfer validation and dashboard](transfer-dashboard.md):
separate reserved target adapters, disjoint repetition seeds, reconstruction of
all source/target evidence before any holdout, native paired visual-variant
metrics and managed report export. No automatic promotion.

#118–122 are merged after dedicated review and all seven CI jobs, with identical tested trees. [v0.17.0 measured release notes](releases/v0.17.0.md) record source representation diagnostics, negative transfer and zero positive target terminals. #123 retains a separate reviewed CI and publication gate. Next research should focus on useful learning rather than automatic transfer promotion; source pretraining alone has not established target sample-efficiency gains.


## Experience efficiency and effective learning (#124–129, v0.18.0 target)

| PR | Scope | Acceptance |
|---|---|---|
| #124 | Native experience diagnostics | Verified reward sparsity, successful trajectory coverage, causal context conflicts, bounded read-only CLI |
| #125 | Success-aware trajectory replay | Matched native windows, uniform control, explicit sampling distribution and support, no synthetic rewards |
| #126 | Temporal representation and action history | Causal frame/action contexts, identical parameter controls, fresh per-episode state |
| #127 | Adaptive exploration and longer learning budgets | Target-native collection, compute-matched controls, coverage, positive terminal and resource curves |
| #128 | Independent multi-seed learning evaluation and dashboard | Fresh seeds, all-run reconstruction before holdout, native paired results and managed export |
| #129 | Release | Review, seven green jobs, measured evidence, exact publication |

#124 adds [native experience diagnostics](experience-diagnostics.md), including
reward sparsity, exact/resize/history conflict summaries, distinct successful
trajectory support and bounded explicit read-only source inspection. No
automatic promotion or new input scope.

#125 adds [success-aware trajectory replay](success-replay.md), matched native
three-step windows, identical optimizer budgets, explicit sampling mass and
zero-success exact uniform fallback. No fabricated reward or automatic promotion.

#126 adds [causal frame and action context](causal-context.md): four matched
representations with identical architecture and native minibatches, fresh
per-episode contexts, and representation-specific frozen controls.

#127 adds [longer-budget adaptive exploration](adaptive-exploration.md),
uniform and fixed frontier controls, a completed-native-training-only
success-rate epsilon floor, and matched optimizer/episode budgets.

#128 adds [independent learning validation and dashboard](learning-validation-dashboard.md),
fresh seed bands for the online exploration comparison, all-run reconstruction
before holdout, descriptive per-game repetition ranges and actual resource costs.
The success-aware and causal-context studies retain separate comparison results.

#124–128 are merged following dedicated review and green pull-request and push CI, with identical tested trees. The [v0.18.0 measured release notes](releases/v0.18.0.md) document positive trajectory collection and action-history findings alongside negative independent holdout results. #129 retains a separate reviewed CI and publication gate. Further research should prioritize converting successful experience into independently reproducible native terminal outcomes.


## Converting successful experience into reliable gameplay (#130–135, v0.19.0 target)

| PR | Scope | Acceptance |
|---|---|---|
| #130 | Successful trajectory corpus | Distinct verified native successful trajectories, causal label conflicts and read-only coverage |
| #131 | Learning from successful experience | Matched DQN, all-experience cloning, success-only cloning and frozen controls |
| #132 | Independent causal-context replication | Fresh seeds, identical causal architectures, representation-specific untrained controls |
| #133 | Combined imitation and reinforcement learning | Auxiliary successful-action supervision with matched native Bellman and optimizer budgets |
| #134 | Independent success-conversion validation and dashboard | Fresh repetitions, all-run reconstruction before holdout, native paired outcomes and resource accounting |
| #135 | Release | Review, green PR and push CI, measured results, exact guarded publication |

#130 adds [successful trajectory corpus](success-corpus.md), retaining original
native outcomes, deduplicating trajectory content and measuring causal
label ambiguity. No optimal-action claim or automatic promotion.

#131 adds [native success conversion](success-conversion.md), with matched
causal DQN and cloning controls, original native action labels, explicit
empty-success behavior and authorized reconstructed holdout.

#132 adds [independent causal replication](causal-replication.md), using
fresh seeds and the existing factorial architecture, all-run reconstruction,
paired representation-specific initial controls and measured native costs.

#133 adds [hybrid success conversion](hybrid-conversion.md), a fixed auxiliary
successful-action loss on top of original native Bellman targets, matched
primary and auxiliary sample transcripts, and exact DQN fallback.

#134 adds [independent success conversion and dashboard](conversion-validation.md),
fresh model and environment seeds, all-run reconstruction before holdout,
paired native terminal outcomes and actual auxiliary/optimizer costs.

#130–134 are merged with reviewed green PR/push CI and identical tested trees. [v0.19.0 measured release notes](releases/v0.19.0.md) record mixed native learning results. #135 retains the exact reviewed release CI and publication gate.


## Live Play usability and native Windows qualification (#136–150, v0.20.0 target)

This supersedes the earlier learning-first and Windows-only sequencing. Prioritize user-reported Live Play problems before expanding neural algorithms. Use existing dashboard styles and API conventions. Reviewed catalog Play remains frozen and network-free; model-assisted play is separate and explicitly authorized. Preserve these separate authorizations.

| PR | Scope | Acceptance |
|---|---|---|
| #136 | Native Windows qualification fixture | Supervised known window capture, ordered key/mouse delivery, cursor checks, explicit input permission, JSON evidence |
| #137 | Fix reviewed catalog startup | Reproduce Start session with a validated catalog and with existing champion; visible validation/empty-catalog/no-match errors, explicit countdown, job ID/progress, double-submit prevention; no model dependency or requests; browser and API regressions |
| #138 | Mouse-only Live Play | Empty/omitted keys accepted for pointer-enabled `live`, `hybrid-live`, `reactive-live` and dashboard profile/play; reject truly empty capabilities and keyboard-only actions without keys; F12 stop stays reserved; pointer-only catalog and model-assisted tests |
| #139 | Model discovery and selection | Explicit Refresh models against configured /models endpoint, bounded authenticated GET with no screenshots, sanitized IDs, selectable dropdown plus manual ID fallback, error/stale response handling; no credential disclosure, redirects across origins or automatic outbound calls |
| #140 | Thinking control and model-assisted Live Play | Auto/off/low/medium/high via existing reasoning configuration, preserve CLI settings and old profiles, optional backend selector; explicit separate network/image authorization and model-assisted mode, bounded requests, timeout, token and stop handling; freeze settings per session |
| #141 | Remove dashboard profile | Clear confirmation naming profile; prefer recoverable archive/removal with safe UUID-scoped storage, reject active/claimed jobs and unsafe paths, consistent list/selection refresh; no arbitrary recursive deletion or external profile changes |
| #142 | Phase 1 integration and diagnostics | Explicit synthetic vision test, execution and request telemetry, browser coverage of catalog, model discovery/assisted play, archive and restore; exact static-frame revalidation |
| #143 | Phase 2 capture reliability | DPI-aware client capture, blank/obstruction detection, preview-only diagnostics, revalidate old keyboard catalogs |
| #144 | Phase 2 native input admission | Checked SendInput, event counts, release/stop guards, separate fixture delivery and unknown game outcomes |
| #145 | Phase 2 session diagnostics | Versioned live context, stage-specific sanitized failure records, preview and input metrics; preserve incomplete trajectory rejection |
| #146 | Interactive native qualification harness | Extend supervised fixture with keyboard-only capture, pointer-only input, uniform preview, geometry refusal and cancellation; document DPI/monitor/dashboard/endpoint acceptance runs. Actual Windows results must be collected separately |
| #147 | Phase 3 adaptive exploration | Try scoped taps before stagnation, optional authorized holds, configurable post-action settling |
| #148 | Phase 3 menu intent and model recovery | Authorized one-action visual menu navigation, bounded action history, model fallback on unchanged catalog state |
| #149 | Phase 3 delayed reasoning | Exact default revalidation, optional tightly bounded peripheral-drift menu clicks, explicit wait budget and stale diagnostics |
| #150 | Release v0.20.0 | Reviewed green PR/push CI and exact publication; document actual results and remaining unverified behavior |

### Known investigation points

- Catalog startup: `app_live.py` rejects missing or empty catalog/champion before scheduling. `app.js` resets catalog and authorization during refresh/profile changes; distinguish these cases and unmatched/abstaining playback from a failed start. Actual user's failure is not reproduced yet.
- Pointer-only scopes are accepted by `ActionCapabilities` and managed profiles; #138 makes keyboard keys optional for native CLI playback. Native random visual exploration remains restricted to keys and explicitly authorized holds; pointer navigation requires a reviewed catalog or model authorization.
- #139–140 expose bounded explicit discovery, reasoning effort/backend and separately authorized model-assisted play. Model decisions may use a bounded older proposal only if freshly recaptured exact pixels, geometry and generation agree; animated native screens remain unqualified.
- #141 archives profile metadata transactionally without deleting or moving files; restore is explicit. Active or claimed jobs prevent removal.

The December 11 dashboard test archive found zero model requests, idle sessions, unusable capture and no native delivery evidence. The apparent F04 profile/window mismatch was an intentional user test, not a confirmed defect; explicit window identity guards remain mandatory. Phase 1 (#137–142) is merged and CI-qualified. Phase 2 (#143–146) is merged and CI-qualified; actual interactive qualification remains outstanding. Phase 3 (#147–149) is merged and CI-qualified; it adds bounded recovery, menu intent and opt-in peripheral-only menu revalidation. General animated gameplay remains exact-only and unqualified. All changes require dedicated review and seven green CI jobs. Interactive Windows runs must be reported separately from mocked Windows CI. No unattended input, hidden authorization expansion, game protection bypass or policy promotion from visual proxy rewards.


## Phase 4 — Measurable offline Live Play learning (#151–154)

| PR | Scope | Acceptance |
|---|---|---|
| #151 | Relative reward statistics | Observed connected visual regions, scoped actions, positive evidence across distinct training seeds and conflicting outcome rejection; no hardcoded colors or coordinates |
| #152 | Explicit persistent learning | Completed recorded offline episodes only, fresh seed reservations, shared budgets, cancellation, separate ledger and CLI |
| #153 | Paired frozen holdout | Disjoint seed range, matched initial frames, exact training-frame overlap and unseen action metrics, verified transition logs, per-kind positive rate, mean reward, terminal coverage and no learning writes |
| #154 | Dashboard integration | Separate learn/evaluate authorizations, progress, knowledge summary, offline-only scope and integration tests |

Moving fixture historical dashboard archive: 32/300 positive actions (10.67%), mean reward -0.7867; 18/227 clicks and 14/73 drags. This is historical exploratory evidence, not a matched baseline. The new benchmark compares frozen rules to the original novelty explorer at identical holdout seeds and equal per-arm budgets. Targets: >=90% positive actions, >=95% clicks, >=90% drags, mean reward >=0.80 and >=90% terminal coverage. Measured results are documented in [offline Live Play learning](live-learning.md); #151–154 are merged. No holdout updates, native desktop learning, universal generalization or automatic champion promotion. Phase 5 retains storage and telemetry work.


## Phase 5 — Recording telemetry and storage maintenance (#155–158)

| PR | Scope | Acceptance |
|---|---|---|
| #155 | Unified session telemetry and measured Phase 4 results | Bounded capture/dispatch timings, explicit known/unknown outcomes and recorded visual changes; no causal claims; preserve legacy log fields |
| #156 | Explicit frame deduplication | Verify frame hashes and complete referenced sessions, profile-local content identity, preserve original paths, maintain workspace backup/restore compatibility |
| #157 | Storage and retention planning | Logical vs unique file bytes, explicit maintenance plan, read-only dashboard inventory, no automatic evidence deletion |
| #158 | Managed Live Play recording admission | Explicit free-space floor, optional profile logical recording quota, worst-case batch admission before capture/input/model submission; no automatic deletion or global filesystem reservation |

#153's measured holdout passed every MovingPuzzle threshold (100% positive actions, 8/8 terminals and zero exact training-frame overlap). See [actual results](live-learning.md). This is not a native Windows qualification.


Phase 5 integration (2026-12-12): #156–158 reviewed and merged into main, exact-head PR CI 21/21 jobs successful across Linux/Windows Python 3.11/3.13, external games, neural CPU and Docker. Merge tip d62df4dbbf8b5c75e82c98171d5102129d0cc8db; main push CI was in progress at review. Independent local clone failed DNS resolution; no new interactive native or real endpoint result is claimed.

## Phase 6 — Native qualification and operational reliability

Prioritize actual supervised Windows testing over additional learning algorithms. Proposed target v0.21.0 after the existing release history is verified and all release gates are satisfied; do not claim native qualification from mocked CI.

| Priority | Finding / work package | Acceptance |
|---|---|---|
| P0 | Native capture and delivery evidence remains outstanding | Run the interactive fixture and dashboard against authorized real windows at 100%, 125%, 150% scaling and multiple monitors; record capture validity, coordinates, checked delivery, focus loss and stop behavior. Retest Marble Age capture as a deliberate cross-window test, not a confirmed profile mismatch defect. |
| P0 | Real model endpoint and reviewed catalog startup remain unverified | Explicit model discovery, selectable model, thinking settings, mouse-only scope, model-assisted menu/play and reviewed catalog/champion start; capture sanitized request counts, first action, timeout, stale proposal and cancellation results. Distinguish no matching skill from failed job start. Never send screenshots without explicit authorization. |
| P1 | F19: storage inspection and quota admission scalability (source-confirmed) | Existing scan caps 20,000 entries and 16 GiB logical bytes; quota admission walks unrelated profiles and hashes linked frames. Separate bounded profile-local accounting from strict backup/dedup verification; report specific limit/unsupported-member diagnostics, test unrelated profile isolation and large workspaces; preserve fail-closed behavior and no automatic deletion. |
| P1 | F20: batch free-space drift (source-confirmed coverage gap) | Recheck remaining recording budget at each continuous/learning/evaluation episode or arm boundary; handle ENOSPC safely during recording and ledger writes; preserve completed evidence, mark incomplete recordings, stop without extra input. Test space loss after first episode and cancellation precedence. No filesystem reservation claim. |
| P1 | F21: NTFS hardlink metadata and realistic storage performance (unverified risk) | Measure actual dedup savings and scan/apply/backup/restore duration on representative copied workspace; verify Windows ACL policy or reject uncertain metadata explicitly; exercise interruption and recovery. No raw evidence deletion. |
| P2 | Broaden offline learning validation | Repeat frozen matched evaluations on independent pointer environments and multiple seeds, report per-action and terminal metrics, generalization failures, training costs and exact-frame overlap; retain separate holdout and learning ledgers. |

Release gates: dedicated review per PR, seven green exact-head CI jobs, green main push CI, clean install and browser smoke; interactive Windows and real endpoint results reported separately with reproducible commands, sanitized evidence, and limitations. Do not equate visual change or input submission with game success. No unattended desktop input or implicit authorization. If interactive testing is unavailable, document it as outstanding rather than treating it as passed.

Phase 6 implementation sequence (v0.21.0 target): #160 F19 profile-local quota accounting (merged, seven green PR jobs); #161 F20 remaining-budget admission at each managed episode/arm boundary; next, disk-full write recovery, NTFS metadata and performance checks, supervised Windows qualification, real model endpoint qualification, independent pointer learning evaluation, and guarded release. Native/endpoint acceptance remains operator-dependent. PR numbers after #161 are provisional.


Phase 6 implementation #160–166 is merged. #162–166 each passed seven exact-head CI jobs and were reviewed. Integrated main CI and the release CI remain separate gates. See [measured v0.21.0 notes](releases/v0.21.0.md): Moving reproduced its positive results, Anchors tied the baseline, and Markers failed to solve. Actual Windows, real endpoint and representative NTFS performance remain outstanding.

## Phase 7 — Mixed-action learning and native retest (v0.22.0 proposal)

| Work package | Acceptance |
|---|---|
| Ambiguity diagnostics | Record bounded reasons for proposal abstention; distinguish no region, ambiguous regions, unsupported action family and no qualified rule. |
| Mixed-action exploration | Bounded authorized tap/hold and relative click/drag candidates, native feedback only; no automatic live input or promotion. |
| Temporal context | Disambiguate repeated visual regions using causal action history and measured native transitions; abstain when uncertain. |
| Independent evaluation | Fresh seed bands, matched budgets, frozen policies, terminal and per-kind action metrics; explicitly report overlap and missing evidence. |
| Native operator retest | Collect actual DPI/monitor and endpoint reports, then reproduce dashboard catalog start and model-assisted play under supervision. |

Do not tune on the published replication holdout seeds. No automatic promotion or native qualification claim from offline results.


### Phase 7 implementation sequence (v0.22.0)

| PR | Scope |
|---|---|
| #168 | Visual ambiguity and abstention diagnostics (merged after seven green jobs) |
| #169 | Versioned mixed keyboard and relative pointer candidate contract |
| #170 | Bounded causal visual context |
| #171 | Explicit persisted mixed-v2 variant and isolated evidence scope |
| #172 | Fresh matched seed comparison and measured CI report |
| #173 | Dashboard variant selection, separate knowledge views and supervised retest integration |
| #174 | Release candidate, measured evidence and exact publication gate |

v0.21.0 publication verified. #168–173 reviewed and merged into main, with 42 successful exact-head CI jobs; retargeted dependency bases and merged source trees were checked. Matched replication on the #173 tested tree completed 11 of 12 evaluations, with no committed evidence in one legacy Marker repetition. Mixed-v2 solved all eight Marker holdout episodes with 24/24 positive actions, but all their initial and action frames overlapped training. Both Moving variants passed the existing acceptance thresholds with zero exact frame overlap. See [measured v0.22.0 notes](releases/v0.22.0.md). No publication before reviewed feature and release CI, successful exact integrated main push and measured release notes. Do not mark native qualification as completed without actual operator evidence.


## Phase 8 — proposed priorities after v0.22.0

Prioritize the outstanding supervised Windows capture/input matrix, real endpoint retest, and realistic NTFS measurements. For offline learning, add a relocated mixed-action fixture with genuinely novel holdout visuals and report unseen-frame performance; use new development and holdout seeds, not the published comparison. Measure context aliasing and failure recovery before any promotion or expansion of desktop authority.


### December 13 native test follow-up (v0.21.0 archive)

The 17-session archive contained six failed model-assisted sessions, false native visual stagnation, no committed learning evidence, and excessive capture overhead. These finding IDs refer to the December 13 archive, not the earlier December 11 report. Do not equate mocked CI with interactive qualification.

| Work package | Findings | PR / acceptance |
|---|---|---|
| Request lifecycle | F01, F03–F05, F07 | #175 merged after seven green jobs; real endpoint consecutive decisions, deadline/cancellation and sanitized error retest required. |
| Local visual state | F02, F12 | #176: replay all eight recorded movement transitions and distinguish unchanged Space actions; retain exact dispatch checks. |
| Adaptive exploration | F08 | #177: bounded productive tap streaks, state/action novelty and inverse preference; semantic menu detection remains unverified. |
| Capture region | F11, F12 | #178: explicit region preview, safe coordinate mapping, no full-frame catalog reuse; actual DPI and multi-monitor retest. |
| Native observation memory | F06 | #179: opt-in persistence and later reuse of repeated visual tap observations; no inferred causal control mapping, reward or promotion. |
| Capture/diagnostics | F09–F10 | #180: throttle pending model-only monitoring, bounded safe request timings and effective configuration; measure capture overhead on Windows. |

#175–180 are reviewed and merged, with 42 successful exact-head CI jobs. Each merged tree matched its tested head; stacked dependencies were retargeted to a content-identical main base. Integrated feature tip `7d21f220efd3f1ab380f3c98a7cedb5361f7e14b`; verify its main push CI and the v0.23.0 release gates separately. The private screenshot replay recognized 8/8 movements and 0/2 unchanged Space actions as changed, yielding four states per session. Synthetic fixtures, not the user's screenshots, are committed. The source fixes do not close actual native or endpoint acceptance. After integration, prioritize a supervised Marble Age menu test with at least three model decisions, Roguelike exploration and cross-session observation reuse, and the original DPI/focus/stop tests before expanding learning authority or making a release claim.

Release candidate v0.23.0: native stabilization, no new reward authority. Recover v0.22.0 only at its original tested release merge, if absent. Do not tag an untested later source tree. Next milestone: operator native qualification and genuinely novel offline holdout visuals, not additional desktop authority.


## Phase 9 — Linux-native testability and the two outstanding native defects

Operator retest on v0.23.0 (December 14): installation, version/dashboard startup, capture-only fixture, primary monitor at 100%, and Roguelike movement detection reported successful (5/25 checklist items). Input-authorized fixture, other display cells, native safety tests, reviewed catalog, and model/performance checks remain unqualified. Marble Age model navigation and Roguelike persistent control observations remain operator-reported failures; fresh logs were not supplied and their precise causes are unconfirmed. Keep these two defects P0, with Linux-native testability as their first enabling implementation dependency.

| Order | Work package | Acceptance |
|---|---|---|
| 1 | #182: explicit native backend contract | Windows behavior and existing profile/ledger keys remain compatible; shared scheduler selects only registered backends, no implicit fallback or input expansion. |
| 2 | #182: local Linux X11 capture/input | Opt-in X11 adapter with verified target, focus, geometry, bounded keyboard/mouse actions, crop, cancellation and release cleanup; fail closed on unsupported display/session. Exercise a real isolated Xvfb fixture in Linux CI; this is not Wayland or real-game qualification. |
| 3 | #182: CLI/dashboard native backend integration | Explicit backend/profile selection and target identity; shared native recordings, no Windows or offline fallback; deterministic local fixture runs through application API. |
| 4 | #183: model-assisted navigation | Mouse-only native fixture with a scripted loopback OpenAI-compatible endpoint, at least three consecutive accepted decisions, error, timeout, cancellation and stale-response cases. Actual Marble Age retest with operator endpoint still required. |
| 5 | #184: persistent native observations | Repeated real native sessions, opt-in and opt-out, completed recordings, persisted counts and later reuse across service restart; scope, cancellation and failure diagnostics. Actual Roguelike retest still required. |
| 6 | #182: broader Linux qualification and Wayland | Interactive X11/DPI/window manager coverage, then compositor-supported consent-based Wayland capture/input; reject unsupported modes. |

Prioritize deterministic fixtures and automated regression tests rather than trying to run a proprietary game or the operator's private inference endpoint in CI. Keep Windows focus/stop and remaining DPI/input qualification in parallel. Do not equate Xvfb success, OS input admission, or pixel changes with game-delivery proof or trusted rewards.

### v0.24.0 integration and next qualification

#185–188 merged, 28/28 exact-head CI jobs successful and merged trees verified. #188's Xvfb/loopback HTTP suite passes, including three sequential mouse-only menu actions, abstention, structured fallback request-budget exhaustion, stale response, cancellation and timeout. #189's first Ubuntu fixture run passed 17 other native tests but failed the movement scenario before persistence; static playfield contrast added to keep the blank-capture guard intact. Require updated #189 CI and actual ledger-restart evidence before release. v0.24.0 is a constrained native Linux automation milestone, not general Linux desktop or a claim that the original commercial-game defects are solved.

Next: supervised v0.24.0 Windows retest of #183/#184 and remaining safety gates; then X11 window-manager support and an interactive Linux qualification matrix, followed by consent-based Wayland integration. Keep the actual user-reported defects open until operator evidence is available. See [native stabilization retest](native-stabilization-retest.md).

Feature integration update: #189 passed all seven exact-head CI jobs after its fixture correction and merged at `ff717628df52714ea3fd96213103b860a995c997`. Both Ubuntu versions passed all 18 isolated native X11 tests, including the persistent ledger restart fixture. All five v0.24.0 feature PRs are integrated (35/35 jobs). The release remains gated on integrated main, release PR and exact release-merge CI. #191 is a separate v0.25.0 work package and must not enter this release.

Release blocker update: integrated push run 49316829051 reported `KeyError: http_requests` in the actual native catalog fixture. #193 separates expected deadline/cancellation from unexpected interruption and retains skipped-request provenance and zero-network counters. The precise trigger in that original run was not printed. Gate v0.24.0 on #193's exact head and corrected integrated merge, not a bypass of the failed push. #191 and #192 remain v0.25.0 work packages (single-frame X11 compatibility and actual Openbox qualification).

### v0.25.0 — managed desktop qualification

v0.24.0 was published on December 14 at 19:29 UTC (tag commit 27b4210d0d68ec32afb7c43f7cee16a5fffe188a); all required integrated and release merge checks passed. #191, #192 and #194 have merged with 21/21 successful exact-head CI jobs. Each Ubuntu run at #194 passed 810 general tests, 25 bare-Xvfb integration tests and five real Openbox tests, including three-step scripted menu navigation and persistent control observation reuse after an application restart. The merged trees retain only the disjoint v0.24.0 release metadata differences relative to those tested heads. Integrated main CI remains separate. These fixture results do not close #183/#184 without actual-game operator evidence.

Next: explicit read-only Linux server readiness diagnostics (bounded connection probe, no screenshot/input), then a portable operator qualification report and broader X11 coverage. Continue Windows actual-game and safety retests in parallel. Consent-based Wayland remains a distinct backend milestone, not an XWayland fallback.


#195 and #196 merged with 14/14 exact-head CI jobs; integrated #195 main
push passed. Both Ubuntu versions at #196 passed 832 general tests (102
skipped), 28 isolated native X11 and seven actual Openbox tests, including
the interactive capture/input subprocess and report checker. Next geometry
slice adds schema 2 logical root/region evidence, offscreen and edge fixtures,
and conservative root-size invalidation. Physical multi-monitor/DPI and
commercial-game operator retests remain outstanding; do not treat simulated
display resolution tests as those qualifications.

### v0.25.0 release preparation

The release candidate is stacked on #197. Require exact feature heads, reviewed merges, integrated feature push, release PR CI and release-merge CI before publication. After this milestone prioritize operator retests of #183/#184 and physical display arrangements; investigate consent-based Wayland capture/input in a separate phase. Unsupported compositors and XWayland must continue to fail closed. No general Linux desktop or actual commercial-game qualification claim.

Feature integration update: #197 passed all seven exact-head CI jobs and merged at `45934e8831239c591cdb5c43b68c82ba2c50c6de` with an identical tested tree. Both Ubuntu runs passed 835 general tests, 31 bare-Xvfb native tests, five alternate-resolution tests and seven Openbox tests. All six v0.25.0 feature PRs are merged (42/42 jobs); integrated and release CI still gate publication. The first Wayland work package is a read-only portal capability diagnostic and feasibility design; no input backend until consent, target isolation, revocation and stop semantics are qualified.

### v0.26.0 — Wayland feasibility

v0.25.0 published at 15:03 UTC December 15, 2026, tag b11d0ab9dee76cb062e5e6ab78a7975ecb673e2f verified. #199 and #200 merged with 14/14 exact-head CI jobs. Next private-bus fake portal and low-level transport checks precede any actual compositor or PipeWire experiment. Keep Wayland native profile/input disabled until target restrictions and stop semantics are established; actual game retests remain parallel work.

#201 merged after 7/7 exact-head jobs, including six real private-bus tests on both Ubuntu versions. Next explicit operator metadata-only consent check uses the pinned transport and private-bus preflight tests; actual compositor consent and capture remain distinct qualification gates. Follow with PipeWire capture-only negotiation, isolated compositor testing and target/stop feasibility before any input support.

#202 merged with 7/7 exact-head jobs, 888 general tests and ten private-bus tests per Ubuntu version. #199–202 total 28/28 feature CI jobs. Next separate descriptor transfer/lifetime qualification from PipeWire stream/frame negotiation. Keep actual remote descriptor access off the operator CLI until isolated qualification succeeds. No native Wayland input or gameplay registration.

#203 merged after 7/7 exact-head jobs, including 16 private D-Bus tests on both Ubuntu versions. #199–203 total 35/35 feature CI jobs. Next native PipeWire registry probe verifies ID/serial on an inherited socket using an isolated daemon and synthetic video source; no frame acquisition or portal descriptor handoff yet. Follow with a bounded capture worker and source/revocation checks before compositor qualification.

#204 merged after 7/7 exact-head jobs; both native PipeWire registry tests passed on Ubuntu Python 3.11 and 3.13 (42/42 Wayland feature CI jobs overall). Next fixed-format synthetic-frame checksum and pre-capture source-loss qualification on the isolated daemon, followed by actual portal FD handoff and compositor experiments. #205 separately simplifies the offline learning dashboard to a single explicit combined authorization; API/CLI gates unchanged.

At the first #206 tested head 72dc41d, both Ubuntu configurations passed four real PipeWire tests, including the independent RGBx checksum and source removal; all seven jobs passed. #205 was subsequently broadened to remove the remaining Live approval checkboxes, with reviewed mode-specific start authorization and disclosure. #206 was updated to that dependency and needs fresh CI. The next candidate connects the fake portal's real FD to the native frame worker and tests cancellation/revocation/reaping; actual compositor capture and input remain blocked on separate qualification.

#205–208 merged with 28/28 exact-head CI jobs; integrated #207 push passed. #208 qualified worker deadline and source removal on both Ubuntu configurations. Next candidate runs actual headless Weston with a native SHM window and verifies a surface frame callback and compositor-loss lifecycle. This is not a capture/portal test. Follow with an isolated compositor + actual single-window-capable portal backend; require explicit consent and fail closed on unsupported sources. No desktop capture, model or input authorization expansion.

#209 merged with 7/7 exact-head jobs, including actual headless Weston lifecycle on both Ubuntu configurations; #208 integrated push passed. Next interactive operator qualification candidate for actual single-window-capable portal: separate denied and selected metadata-only sessions, each requiring cleanup evidence. GNOME/Mutter is the initial proposed desktop; actual operator evidence still required before compositor-originated frame qualification. No production capture or input.

#210 merged with 7/7 exact-head jobs; #199–210 total 84/84. Integrated #209 has a successful full run and a duplicate run with an intermittent Docker action-tool deadline failure; failed jobs requested for rerun without loosening sandbox constraints. Actual interactive portal qualification still requires operator evidence. In parallel, qualify a second explicit packed format (BGRx) against the independent canonical RGB digest in the isolated PipeWire fixture, then padded strides and further format bounds. No claim of desktop capture.

#211 merged with 7/7 exact-head jobs (91/91 across #199–211), including isolated BGRx on both Ubuntu configurations. Both integrated #210 runs and the earlier Docker failed-job rerun passed. Next padded-row candidate tests a fixed larger positive stride and refusal of a truncated chunk; actual compositor capture remains blocked on operator consent evidence. Further work: offset/format bounds, multi-frame identity and freshness.

#212 merged with 7/7 exact-head jobs (98/98 across #199–212), including padded RGBx and truncated chunk refusal on both Ubuntu configurations. Both integrated #211 runs passed. Next isolated offset candidate checks a fixed nonzero prefix and rejects unexpected offset and negative stride. Follow with bounded multi-frame acquisition and source/link invalidation before freshness/timestamp experiments. Actual compositor portal consent and desktop frames still require separate operator qualification.

#213 merged with 7/7 exact-head jobs (105/105 across #199–213), including valid offset and malformed offset/stride refusal on both Ubuntu configurations. Both integrated #212 runs passed. Next bounded three-frame candidate validates distinct synthetic patterns and all-or-nothing evidence on later truncation. Follow with mid-batch source/link invalidation and timestamp/freshness checks. Actual compositor portal consent and desktop frames remain separate operator qualification.

#214 merged with 7/7 exact-head jobs (112/112 across #199–214), including bounded three-frame and later truncation qualification on both Ubuntu configurations. Both integrated #213 runs passed. Next candidate uses a compile-gated first-admitted-frame rendezvous to verify actual source/link removal rejects incomplete batches without evidence. Follow with timestamp/freshness checks and release regression qualification; real desktop portal consent and pixels remain separate operator gates.

#215 merged with 7/7 exact-head jobs (119/119 across #199–215), including deterministic mid-batch source/link removal and normal-build guard on both Ubuntu configurations. Both integrated #214 runs passed. Next isolated timestamp candidate negotiates SPA Header metadata and checks monotonic PTS/sequence and bounded age before publication. Follow with v0.26.0 release preparation and regression qualification; desktop portal consent, compositor clock/pixels and input remain unqualified.

#216 merged with 7/7 exact-head jobs (126/126 across #199–216); both integrated #215 runs passed. Both Ubuntu configurations qualified isolated SPA Header timestamps, sequence and freshness. Feature tip `1e1c798e3f9546d304f4de5f26224f760b7ccf2b`. v0.26.0 is a feasibility release, gated on the integrated feature push, exact release PR CI and release merge CI. See [release notes](releases/v0.26.0.md).

### v0.27.0 onward — visual agent discovery and model-free strategy

This replaces the previous compositor-first sequencing. Primary development
is now the end-to-end visual learning pipeline, reusing Windows and qualified
local X11 paths. Actual Wayland consent/capture remains a separate qualification
track. Keep #183/#184 P0 as real-game acceptance cases, not closed by fixtures.

See the [visual agent roadmap](visual-agent-roadmap.md) for architecture,
persistent evidence and state/skill/strategy indexes, training agent roles,
strict model-free runtime, per-PR acceptance and measured baseline targets.

| Milestone | Main deliverable |
| --- | --- |
| v0.27.0 | Persistent visual discovery: shared observation import, indexed state retrieval, screen/menu graph, contextual control discovery, durable training UI, paired discovery benchmark |
| v0.28.0 | Mechanics and goal discovery, guarded reusable skills, frozen compiled strategy bundles and zero-model end-to-end play |
| v0.29.0 | Temporal/video representation, compact local policy and hierarchical reactive strategy with multi-genre holdouts |
| v0.30.0+ | Continual learning, rollback, selective retraining, storage/runtime optimization and tested transfer |

No new standalone algorithm study should displace the integration path.
Actual-game unknown rewards are not trusted native outcomes; no promotion
from visual changes or model claims alone. Freeze evaluation, count remote
calls, measure actual learning and decision latency, and preserve authorization.
