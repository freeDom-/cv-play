# Recorded visual objectives

Use completed **engine** recordings from one local game profile. The tool has
no game-state access, model requests or action dispatch. It discovers bounded
region-count cues (appears, disappears, present); a recurring visual event is
not necessarily a goal, reward or terminal state. Existing native-labeled
objective-discover and reward-discover workflows are unchanged.

```sh
cv-play --profile GAME_PROFILE visual-objective-scan --sessions SESSION_ID
cv-play --profile NEW_ARTIFACT_PROFILE visual-objective-fit --recordings GAME_PROFILE --train train.json --development development.json
cv-play --profile NEW_ARTIFACT_PROFILE visual-objective-validate ARTIFACT_ID --recordings GAME_PROFILE --holdout holdout.json
```

Use the scan's session/step list to create separate human annotation manifests:

```json
{"schema_version":1,"game":"my-offline-game","sessions":[{"id":"0123456789abcdef0123456789abcdef","log_sha256":"REPLACE_WITH_SCAN_LOG_SHA256","labels":[{"step":0,"progress":true,"failure":false,"terminal":null}]}]}
```

The example session ID is illustrative; replace it with an actual recording
ID and the exact 64-character log_sha256 returned by scan. This pins the
annotation to the reviewed recording; changed logs require re-annotation.
The game name is operator-declared, not independently verified. Each
annotation describes an action transition. Omit unreviewed steps, or use null
for unknown individual labels. Never treat missing annotation as false.
Progress and failure cannot both be true. Train, development and holdout
must have separate sessions, identical action scope and no shared decoded
frames (including passive observations). Repeated identical visual transitions
are deduplicated for each labeled target, and contradictory labels rejected.
There must be at least four positive and four negative labeled distinct
transitions per split and the existing 90% precision/recall/specificity gate.
Only training determines the candidate; development accepts or rejects it,
and explicit holdout validation first reproduces all original evidence.

Results describe agreement with human annotations, not native reward,
semantic game understanding, calibrated confidence or causal effect. Even a
validated terminal cue cannot stop native input or grant policy promotion.
The source is read-only. Artifacts are separate, content-addressed, bounded
reports, not executable detectors. Keep separate sessions for every split;
identical start screens can make the conservative frame-disjoint gate fail.

Review: read the actual engine session_start/configuration order, reject
out-of-order event timestamps and excess passive samples, pin annotation
manifests to their source log, and defer even holdout manifest loading until
frozen training/development evidence reproduces. No native input added.
