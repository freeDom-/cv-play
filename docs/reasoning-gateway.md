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


## Phase 6 operator endpoint qualification

Use the actual configured endpoint and model, with the credential in the existing CV_PLAY_API_KEY environment variable. The standalone probe sends only generated colored images and simple synthetic pointer/menu fixtures; it never sends a desktop capture or executes an action.

```powershell
.\.venv\Scripts\python.exe scripts/qualify_endpoint.py --endpoint http://127.0.0.1:47831/v1 --model YOUR_MODEL --reasoning-effort low --structured-json-mode auto --authorize
```

Repeat separately for the reasoning settings supported by the selected backend. The probe checks advertised model selection, two color responses, two key decisions, a pointer-only target, a visible START menu target and abstention on a blank synthetic screen. Physical requests are capped at 18, each completion has a bounded deadline, and the report contains only checks, counts, latency and sanitized failure codes (no endpoint, model identifier, credentials, raw responses or screenshot bytes). Failure or abstention remains a result, not a reason to bypass a scope guard.

For actual dashboard qualification, separately test discovery/selection, reasoning configuration, capture-only and reviewed catalog/champion with zero model requests, then explicitly authorized model play/menu and Stop. Record first action, timeout/stale/cancellation, and distinguish catalog no-match from job startup failure. Keep native delivery and real-game outcomes separate from endpoint compatibility. CI uses a loopback test provider only; actual provider results require an operator run.
