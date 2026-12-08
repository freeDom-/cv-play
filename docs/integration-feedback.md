# Integration feedback (2026-12-08)

This increment addresses the findings from Windows testing of PR #3. The Strata
401 originates at the gateway; cv-play now reports the HTTP status, safe endpoint
origin and credential hint without including response bodies or secrets.

## Model configuration and diagnostics

PowerShell (set the key in the process environment separately):
```powershell
cv-play --profile .cv-play/gates model-register --endpoint http://127.0.0.1:47831/v1 --model MODEL_ID
cv-play --profile .cv-play/gates model-check --authorize
cv-play --profile .cv-play/gates train-demo --game gates --authorize
cv-play --profile .cv-play/gates train-demo --game gates --offline
```

A profile stores one non-secret configuration; another profile can select a
different endpoint. Explicit endpoint/model flags override it. The optional
`--key-env` names an environment variable, not its value. Never include a key
in a URL path or model name. `model-show` and `model-clear` inspect/remove the
configuration. Registration does not send screenshots. Existing explicit
train-demo endpoint flags remain an opt-in to synthetic screenshot requests;
stored configurations require --authorize (or --offline). Live/tool commands
retain explicit authorization. model-check sends only two synthetic solid-color images;
the probe is evidence, not proof of general vision support. Some gateways omit
/models, so listing failures other than authentication do not prevent the probe.

Timeout (default CLI 120s), retry count (2), and request deadline (300s) are
configurable. Every physical attempt consumes the request budget. HTTP 408,
429, 500, 502, 503, 504 and connection failures may retry; 401/403 do not.
Numeric and HTTP-date Retry-After are respected within the deadline. The urllib socket timeout
is per blocking operation, not a hard wall-clock interrupt of DNS or a slow
stream; the deadline is checked around attempts and between bounded response chunks. Structured JSON is
opt-in via --structured-json; strict, single fenced and unambiguous single-object
responses are accepted, but every decision/source still requires schema and
allowlist validation. Invalid responses fail closed, not retried automatically.

Training --max-age controls execution freshness. Resettable training/evaluation
may renew the observation only after matching the full digest and geometry.
Live and approved-tool freshness policies remain unchanged.

## Skills and evaluation

V1 single-pixel skills remain readable. V2 skills are bounded conjunctions of
2–16 normalized RGB pixel predicates, all required to match, with a legacy
authorized key tap. No executable expressions, new input privileges or automatic
Python approval. The offline explorer can propose a composite when no individual
probe is unique. This is not semantic object recognition or full game reasoning.

```json
{"schema_version":2,"all":[{"x":0.25,"y":0.25,"rgb":[220,40,40],"tolerance":0},{"x":0.75,"y":0.25,"rgb":[30,30,30],"tolerance":0}],"key":"a"}
```

Use --evaluation-seeds 10001,10002,10003,10004 (1–64 unique seeds) on a fresh
profile to pin a benchmark; training reserves consecutive seed ranges and skips
the pinned evaluation seeds. The default remains four seeds. Existing profiles
cannot establish independent historical seed use; use a fresh profile for custom
benchmarks. Different seed numbers do not imply independent mechanics; these
fixtures remain deterministic. Full state-space/held-out mechanics evaluation
is still needed. Explicit programmatic training seeds remain supported for intentional replay; they advance the persistent cursor. Upgraded legacy profiles with evidence but no cursor start at 1,000,000 to avoid the old CLI's small seed ranges. Historical programmatic seeds remain unknown.

Promotion requires all candidate episodes terminal, no unknown rewards, and no
per-seed score regression. Default tied candidates are retained as before.
--allow-efficient-ties permits strictly fewer steps or skills without per-seed
reward/step regression or increased skill count. This opt-in also removes logically redundant same-action conjunctions without tuning against the benchmark. `versions` lists history and
`rollback VERSION --confirm` appends an audited copy of a historical champion,
rather than deleting or mutating previous versions.

The user's local tic-tac-toe files were not provided; this change adds regression
tests for generic composite recognition rather than reproducing those files.
Native Windows and real Strata validation are still required.

## Review corrections

HTTP counters are optional for non-gateway models. Loopback requests bypass environment proxies; TLS errors fail without retries. Live model deadlines are capped at the existing 35-second freshness limit. Composite matching decodes each observation once per arbitration. A local HTTP server test exercises authentication, the image payload, and JSON mode without external credentials. Provider diagnostics use two distinct synthetic colors. The socket deadline remains cooperative (DNS and one blocking read are not forcibly cancelled).

The training report and promotion audit include the number of unique initial-frame hashes in training and evaluation and their overlap. A mismatched initial frame between paired benchmark arms fails the promotion check. Pixel-identical initial frames cannot establish hidden-state equality; these diagnostics are not an independent holdout guarantee. The composite regression fixture exercises four states in which every single sampled pixel is shared by multiple states, learns from native rewards, promotes and replays a frozen policy without model calls. Structured JSON can be explicitly disabled with `--no-structured-json` when overriding stored settings.

## Compatibility with the action-v2 tool contract

PR #6's exact capability scope, runtime policy, validation and explicit approval are preserved. Registered model settings and gateway diagnostics also apply to action-v2 tool generation. Tool refinement remains key-v1 only. Paired tool benchmarks use pinned profile seeds and verify initial-frame pairing. Composite declarative skills remain key taps; they never inherit action-v2 tool privileges.
