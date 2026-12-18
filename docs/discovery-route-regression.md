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

All per-trial comparison status is **unknown** or **unavailable** at the
decoded-pixel level. For some unknown cases, `png_byte_comparison` adds a
separate diagnostic about **encoded PNG byte hashes**:

- **Matched bytes:** the expected recorded before/action/after sequence
  matched, with an intermediate PNG hash absent from the source/original
  traces and the comparable action prefixes of other scoped cohort trials.
- **Recorded byte mismatch:** the expected action was recorded but its
  after PNG hash differed; its recorded transition includes a PNG hash
  distinct from the known traces. `matched_byte_transitions` counts prior
  exact transitions.
- **No byte comparison:** e.g. a different action, wrong starting frame, or
  trace ended early. A different recorded action does not test the planned
  action.
- **Unavailable:** missing/stale/unindexed or invalid evidence, scope
  mismatch, reuse of sources or the original trial, or insufficient distinct
  PNG hashes. Trace comparison ignores clocks, padding with repeated frames
  and material recorded after the route matches or refuses; cohort duplicates do not count
  regardless of their listed order.

Even metadata-only changes or re-encoding identical pixels can create
different PNG hashes. Conversely, legitimate byte-identical repeats can be
unavailable. The report does not verify decoded-pixel equality or use any byte
comparison to qualify improvement. Zero comparable trials is a valid result.
Pins do not establish chronological order, capture independence, physical
delivery, game success, runtime safety, or approval. No strategy is promoted.
