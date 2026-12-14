# Native control observations

Native Windows games have no trusted game reward or terminal authority. Adaptive exploration can optionally reuse and persist observed tap effects for the same explicitly selected profile, exact action capabilities and normalized capture region. Enable **Reuse and save visual control observations** in the dashboard or pass `visual-explore-live --remember-controls` alongside the normal required authorization. The option defaults off and must be selected for each session.

A completed recording may contribute per-key counts of attempted taps and paired localized visual state changes. A tap needs at least two observations and at least a two-thirds change rate to act as a soft tie-breaker between equally unvisited actions. This does not establish a control mapping or that the change was caused by the action. Animation and unrelated changes may produce false associations. Holds are not included in this initial ledger.

The separate `native_control_observations` table in the profile database stores at most 256 session summaries, one per recording ID, with at most 32 tap observations each. No screenshots, model text, reward or skill records are stored in the ledger. Commit occurs only after the terminal recording succeeds; cancelled, interrupted or failed sessions do not contribute. A capacity or persistence failure is reported in the job result without invalidating the completed recording. The terminal log records eligibility and counts, while the database is the authority for actual persistence. No existing evidence, versions or champion are changed; no automatic deletion occurs.

Use a distinct profile for each game. A region or action-scope change isolates the prior observations. Disabling reuse does not delete prior observations, but they will not be read or updated by that session.

## Inspecting persisted observations

In supervised visual exploration, use **Inspect saved control observations**
for the current profile and optional capture region. This is a read-only
inspection, independent of session input or model authorization. It shows
matching saved sessions, total profile sessions, remaining capacity, per-key
change counts and which keys meet the repeat threshold. It works after a
service restart. A changed crop is a separate scope. No matching session is
not a database failure. The dashboard result distinguishes opt-out, skipped
interrupted/incomplete/no-tap sessions, full capacity and sanitized write
failure categories. Loaded counts are recorded before capture; the database
remains authoritative for actual commits after a completed terminal record.
