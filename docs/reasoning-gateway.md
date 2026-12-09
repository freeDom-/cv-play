# Reasoning model and structured-output compatibility (F10–F12)

A profile is game-specific; register different settings for each game profile,
or override the registered settings on an authorized command. Old profiles
retain their original structured-output behavior. No secret is stored.

```powershell
cv-play --profile .cv-play/tictactoe model-register `
  --endpoint http://127.0.0.1:47831/v1 `
  --model qwen4-35b-a3b-ud-iq4_xs `
  --reasoning-effort low --reasoning-backend reasoning_effort `
  --structured-json-mode auto --max-tokens 2048 --max-retry-tokens 8192
cv-play --profile .cv-play/tictactoe model-check --authorize
cv-play --profile .cv-play/tictactoe train-demo --game tictactoe --authorize
```

Set the credential in the existing CV_PLAY_API_KEY environment variable, not
in a command or URL. Model-check uses synthetic images. Its effective mode and
completion counters describe this process only, not a persistent provider capability.

- **Structured output:** off (legacy default), auto, required. Legacy
  --structured-json means required and --no-structured-json means off.
  Auto may compare with plain JSON after HTTP 400, 422 or 502. Only a
  successful plain parsed object causes process-local downgrade; 502 alone
  proves nothing. Authentication, TLS, redirects and other errors do not
  trigger downgrade. All results are still schema-checked.
- **Reasoning:** auto (send no provider-specific field), off, low, medium, high.
  Backend auto maps graded effort to reasoning_effort and off to
  chat_template_kwargs.enable_thinking=false. Explicit backends:
  reasoning_effort, reasoning (nested effort), chat_template_kwargs (off/high
  toggle only). Explicit effort off on effort backends sends none; check
  provider support. The gateway does not infer support from model names.
  Use low/off for latency-sensitive decisions, medium/high for turn-based
  reasoning when supported; real-time hybrid has its existing hard freshness
  and very short request limits, and defaults to no added provider fields.
- **Budget:** --max-tokens overrides operation-specific defaults;
  --max-retry-tokens caps adaptive completion increases (default at least 8192,
  max 32768). --no-adaptive-tokens disables increases. A length finish is never
  executed even if the partial JSON happens to parse. Every retry consumes
  one of retries+1 physical attempts and the existing global max-calls budget.
  Intermediate adaptive attempts increase geometrically (minimum 2048), while
  the final available attempt uses the configured ceiling. If auto fallback
  consumes one attempt, the remaining token escalation is still bounded.
  Transport retries, format fallback and token escalation share ONE logical
  completion deadline, not a new deadline per fallback. Model listing has its
  own request deadline; a training iteration/run can contain many completions.
  Blocking socket operations remain cooperative, not hard real-time interrupts.
- **Diagnostics:** sanitized finish_reason, visible content status and numeric
  completion/reasoning tokens (when provider supplies them); normal logs never
  store reasoning_content. Session model_telemetry records counter deltas,
  including on failure; analyze exposes them. Integration validation reports
  effective structured mode and completion counters when available.
- **Decision schemas:** prompts distinguish authorized legacy key taps from
  extended actions; v4 anchors are only advertised for click/drag. Known
  flattened v3, identical duplicate v3 and nested v2/null-key variants normalize
  only under an explicit authorized extended action. Conflicts, extra fields,
  unknown versions and unauthorized actions are rejected. No raw reasoning
  text becomes a decision. Evidence qualification still checks visual cues and
  native rewards. No automatic correction of arbitrary schema failures.

Real Strata testing is still needed. The reported local driver and raw responses
were not supplied; regression fixtures reproduce the documented failure shapes.

Review hardening: format fallback honors Retry-After within the same deadline. A completion must contain exactly one choice; refusal, tool-call and function-call channels cannot become gameplay decisions even if the provider omits finish_reason. Prompts include a complete nested JSON example constructed from authorized capabilities. Training rejects model-only flags when no model is selected.
