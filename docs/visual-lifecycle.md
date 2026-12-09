# Visual lifecycle recognition

The lifecycle learner uses the same completed engine recordings and decoded
frame isolation as [visual objectives](visual-objectives.md). It distinguishes
operator-labeled menu, playing, paused and ended screen phases by region
inventories; it abstains for empty, unfamiliar or ambiguous inventories.
Similarity is heuristic, not calibrated confidence or semantic recognition.

Use the objective scan to obtain session IDs, log checksums and step numbers.
Create separate manifests for train, development and holdout, replacing the
illustrative ID and log hash:

```json
{"schema_version":1,"game":"my-offline-game","sessions":[{"id":"0123456789abcdef0123456789abcdef","log_sha256":"REPLACE_WITH_SCAN_LOG_SHA256","labels":[{"step":0,"before":"menu","after":"playing"}]}]}
```

Omit unknown steps or use null on an unknown endpoint. Conflicting annotations
for identical decoded frames fail closed. Fit at most 32 prototypes per phase
from training only, then evaluate precision, recall and specificity with the
existing minimum four positive/four negative label support and 90% gate.

```sh
cv-play --profile NEW_ARTIFACT_PROFILE visual-lifecycle-fit --recordings GAME_PROFILE --train train.json --development development.json
cv-play --profile NEW_ARTIFACT_PROFILE visual-lifecycle-validate ARTIFACT_ID --recordings GAME_PROFILE --holdout holdout.json
```

Candidate menu/start, paused/resume and ended/restart actions are exact recorded
action identities, not generated inputs. Both endpoints must be recognized,
and at least two distinct successful attempts from different recording
sessions per split must agree with the transition to playing, with no known
failures or unknown outcomes for annotated source phases. Repeated decoded
pairs cannot inflate the support; completely unannotated source phases are
not included in this statistic. This is observational agreement,
not proof the action caused the screen transition or a guarantee of safe
restart. No input is dispatched, no native evidence created and no policy
promoted. Some games lack distinguishable region inventories or have identical
screens across splits; these fail or abstain rather than claim validation.

Review: require successful observations in separate sessions, and report unknown
outcomes separately from failures while withholding restart validation. This
is still an operator-annotation agreement test, not a causal intervention.
