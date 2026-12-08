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
| `demo` | Isolated visual reference environment and offline exploration policy |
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

A successful visual rule is eligible for evaluation when its proposed predicate actually matches the observation and the independently supplied reward is positive. Contradictory non-positive observations exclude the exact candidate. The rule is not assumed to be a universally valid game mechanic. Candidate policies are evaluated without LLM assistance or training writes on fixed benchmark seeds; improvement, terminal success and complete reward observations are required for promotion. Promotion checks that the evaluated champion has not changed. Proxy rewards are recorded separately and excluded from candidate qualification; grouped hypothesis outcomes are descriptive, not calibrated truth. The benchmark is small and must be replaced with robust held-out evaluation before production.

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
