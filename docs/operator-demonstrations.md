# Explicit operator demonstrations

The initial interactive demonstration interface is for registered **offline
key-only reference games**, not physical keyboard monitoring or native desktop
input. Each step prints the path of a temporary PNG. Open or refresh that
file in a local image viewer, then enter an allowed key in the terminal.
The operator can stop by entering a blank line. The screenshot is removed
when the command exits. Slow responses can be refused by the existing
freshness guard. No reward or native success is manufactured.

```sh
cv-play --profile GAME_PROFILE operator-demo-record --game stages --split train --seed 30000 --authorize
```

Reserved seeds: train 30000–30015, development 100030000–100030015, holdout
200030000–200030015. Use separate sessions with distinct seeds and the exact
game/action scope. Collect at least two sessions per split. Create manifests
from each command's returned session ID, log checksum and seed:

```json
{"schema_version":1,"game":"stages","sessions":[{"id":"REPLACE_WITH_SESSION_ID","log_sha256":"REPLACE_WITH_LOG_SHA256","seed":30000}]}
```

```sh
cv-play --profile NEW_ARTIFACT_PROFILE operator-imitation-fit --recordings GAME_PROFILE --train train.json --development development.json
cv-play --profile NEW_ARTIFACT_PROFILE operator-imitation-validate ARTIFACT_ID --recordings GAME_PROFILE --holdout holdout.json
```

Fit bounded visual region prototypes from training only. Unknown or ambiguous
visual inputs abstain. Acceptance requires at least eight distinct labeled
inputs, two action classes, two examples per represented action and two
recording sessions per split, with the same represented action classes in
every split and at least 90% overall accuracy and each represented action's
recall. The collector replays recorded actions from the declared reserved
seed and checks every decoded before/after observation. Exact decoded-frame overlaps across splits are
rejected, including identical starting screens. This may make some registered
reference games unsuitable for validation.

Operator provenance is explicitly recorded by the trusted local interface.
This is not cryptographic proof that a human, rather than a program driving
stdin or a trusted callback, selected every action. It does not claim successful
gameplay: matching operator actions is not native reward, and mistakes remain
part of the demonstration. An accepted, replayed candidate can prioritize an
untested proposal in the exact registered offline game through the trusted
VisualExplorer API. It cannot grant native input authority, bypass the
action broker, promote a policy or supply reward. Independent gameplay
comparison belongs to the next milestone.

Review: replay the full offline trajectory to detect mislabeled seed or action
effects, require matching represented action classes across splits, verify
exclusive operator recording configuration and test that hints prioritize only
untried actions. Demonstrations from nondeterministic renderers may fail replay.
