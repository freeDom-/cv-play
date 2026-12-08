# Architecture (P0 baseline)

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
| `experiments` | Declarative trials, atomic claims, checkpoints and recorded verdicts |
| `windows` | Experimental foreground window capture and keyboard adapter |
| `cli` | User-facing local commands |

## Data flow

Environment -> Observation -> skill matcher / model -> validated Decision -> allowlisted Action -> Environment -> Outcome -> Recording / evidence -> candidate skills -> benchmark -> champion version -> later gameplay.

- `Observation`: bounded RGB PNG, monotonic capture timestamp, SHA-256 identity, normalized pixel access.
- `Action`: one authorized keyboard key. All environment writes use the environment adapter.
- `Outcome`: optional independent scalar reward and terminal indicator; unknown reward is not zero.
- `Decision`: optional action, unverified hypothesis, optional declarative skill.
- `Skill`: normalized image coordinate, RGB value, tolerance, keyboard action. Ambiguous matches defer to the configured model or stop.
- `Profile`: persistent evidence records and immutable version records in SQLite. Current champion is the latest promoted version; explicit rollback selection is not exposed yet.
- `Recording`: per-session JSONL events and content-addressed PNG files; action requests and results correlated by step.

A successful visual rule is eligible for evaluation when its proposed predicate actually matches the observation and the independently supplied reward is positive. Contradictory non-positive observations exclude the exact candidate. The rule is not assumed to be a universally valid game mechanic. Candidate policies are evaluated without LLM assistance or training writes on fixed benchmark seeds; improvement, terminal success and complete reward observations are required for promotion. Promotion checks that the evaluated champion has not changed. Proxy rewards are recorded separately and excluded from candidate qualification; grouped hypothesis outcomes are descriptive, not calibrated truth. Four fixed benchmark seeds cover all initial states of both synthetic fixtures. Because their states repeat modulo the seed, disjoint seed numbers do not imply unseen mechanics or states. The benchmark is small and must be replaced with robust held-out evaluation before production. The offline exploration policy receives direct native action-outcome feedback through an optional `observe_outcome` hook, including the final action of an episode; it does not infer feedback from historical frame hashes.

## Controlled experiment contract

An experiment binds an environment identifier, hypothesis, visual precondition/action (`Skill`), predicted native reward sign or frame change, initial seed and bounded trial count. The canonical specification hash is its identifier. `ExperimentStore` persists claims and trial outcomes in a separate SQLite database and uses the existing frozen-policy episode loop for one action per fresh reset. Nonmatching conditions and unknown reward predictions are inconclusive. The outcome is descriptive, not calibrated causal proof. Experiment sessions do not write learning evidence; a completed experiment is not an authorization to promote tools. A crashed claim needs explicit recovery after the worker stops; only committed trials are checkpoints. New CLI profiles bind to an environment identifier when a valid operation is accepted; legacy profiles require the user to select their original environment. The default stages profile is protected against path aliases. Real Windows games still require separate user-selected profiles.

## ADRs

1. Python modular monolith and CLI initially; introduce HTTP/UI after lifecycle and authentication contracts are stable.
2. Visual-first environment API; use discrete keyboard actions as the minimum viable control surface.
3. Declarative tools before arbitrary code. No generated Python execution until enforceable isolation and dependency controls exist.
4. Local SQLite plus per-session artifacts; no cloud dependency for the offline reference workflow.
5. Separate inference roles in future; initial provider abstraction supports a single decision role with multimodal inputs.
6. Freeze candidate and champion skills during evaluation. No training on evaluation events.
7. Reject changed frames instead of issuing stale actions. Real-time state comparison and action arbitration require dedicated validation.

## Extension contracts

New environment adapters must implement observe/act/reset/close and expose allowed keys. Unknown reset or reward must be handled explicitly. New model adapters must return validated decisions and observe request limits. New skill types must declare schemas, execution costs and capabilities; they cannot bypass the input broker. Future training workers must isolate environments, record profile versions and coordinate shared input ownership.

## Testing

Use deterministic reference environments, mocked API responses, recorded frames and adversarial inputs. CI must never require paid APIs. Test actual Windows input and graphics separately on an authorized interactive Windows session; headless CI cannot validate it.
