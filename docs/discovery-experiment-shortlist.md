# Shortlist discovery evidence gaps

After [inspecting saved mechanics traces](discovery-mechanics.md), rank contexts
that warrant operator review:

```sh
python -m cvplay.discovery_experiment_shortlist --profile "$PROFILE" \
  --sessions "$A" "$B" --control-offsets-ms 100 200 --limit 8
```

Substitute the **actual** settled comparison offsets; recorded event timestamps
are not used to invent a schedule. The command uses the same indexed
profile/game/capture scope and exact before-frame, history, action and encoder
checks as the mechanics report. Read-only results link the source recordings
and steps and reuse the passive-control ledger's minimum counts.

Conflicting observations or attributable reward disagreement come first, then
ambiguous passive comparisons, missing matched recordings, and contexts with
only one source recording. Within the same priority, larger known pairing
shortfalls come first with stable context tie-breaks. Unresolved passive
observations are flagged for review, not treated as missing counts or evidence
that the action caused a change. The shortlist omits contexts without an
observed gap; it cannot measure unobserved action coverage. Distinct recording
counts are not proof of independent capture.

This is a review list, not an experiment queue. It does not choose a new action,
assume a reset can be performed, infer risk or reversibility, request a model,
infer an objective or reward, dispatch input, or promote a policy. Any actual
experiment still needs its own operator-defined budget and authorization.

Unlike `hypothesis-run`, this command
does not enqueue tests or require a resettable environment.
