# Recheck a frozen route against an additional offline cohort

Keep an exact [route candidate](discovery-candidate-route.md), its separate SHA-256
and its discovery scope SHA-256. Select 1–8 additional completed recordings for
the same bound profile, game, capture geometry, capabilities and encoder. Import
and index them as usual. The index command now reports the canonical evidence
digest as `evidence_sha256` for newly and already indexed sessions:

```sh
cv-play --profile "$PROFILE" discovery-import "$SESSION" --game "$GAME"
cv-play --profile "$PROFILE" discovery-state-index "$SESSION"
```

Record the session and the returned evidence digest in a UTF-8 manifest. Keep
the SHA-256 of the exact manifest bytes separately. Example shape (replace
the illustrative pins):

```json
{
  "schema_version": 1,
  "trials": [{
    "session": "0123456789abcdef0123456789abcdef",
    "evidence_sha256": "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
  }]
}
```

```sh
python -m cvplay.discovery_route_regression --profile "$PROFILE" \
  --candidate candidate.json --candidate-sha256 "$CANDIDATE_SHA256" \
  --scope-sha256 "$EXPECTED_SCOPE_SHA256" \
  --cohort cohort.json --cohort-sha256 "$COHORT_SHA256"
```

The command rechecks the exact stored candidate sources and original
compilation trial, then evaluates the operator-selected cohort without adding
it to the graph or changing the route, all in one read-only SQLite snapshot.
The replay does not read raw recordings or send input, call models, write cases,
or update a champion.

- **Matched:** expected before/action/after sequence observed in a recording,
  with at least one route-intermediate image unique to that scoped trial.
- **Recorded mismatch:** a matching recorded action had a different after
  image, with unique visual content in that transition. The report lists how
  many earlier transitions matched.
- **Unknown:** e.g. a different action, wrong starting scene or trace ended
  early. A different recorded action does not test the planned action.
- **Unavailable:** missing/stale/unindexed evidence, scope mismatch, candidate
  sources or original trial used again, or insufficient distinct visual
  content. The route-prefix clock-insensitive comparison suppresses repeated
  frames and excludes material appended after the route; cohort duplicates
  do not count regardless of their listed order. Even legitimate pixel-
  identical repeats may be unavailable.

This report is descriptive, not a pass/fail qualification. Reports with zero
matching or comparable trials are valid. Frozen pins and distinct visual
content do not establish chronological order, capture independence, physical
delivery, game success, runtime safety, or approval. No strategy is promoted.
