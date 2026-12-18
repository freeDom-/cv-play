# Pin discovery route evidence

For an indexed, supported route, emit a read-only receipt to a local file:

```sh
python -m cvplay.discovery_route_receipts --profile "$PROFILE" --sessions "$A" "$B" \
  --start "$START_SHA:$START_CONTEXT" --goal "$GOAL_SHA:$GOAL_CONTEXT" > route.json
```

The canonical JSON includes its exact discovery scope hash, state encoder,
route endpoints and hop bound, before/action/after steps, and the SHA-256 of
each selected indexed evidence row. It includes all selected rows even when
not all support an edge, because one conflicting outcome can block a route.
Sources and graph are read in the same SQLite snapshot, and reordered input
session IDs produce identical bytes. To pin the receipt, hash the emitted
file. Insufficient support, conflicting outcomes without an alternative,
cross-scope input and stale index receipts do not yield a receipt.

This is descriptive provenance, not a verified native delivery, a strategy
bundle, or approval to play. The existing guarded catalog stores image
predicates and actions; it has no representation for exact history guards,
expected after-state verification, or route provenance. Translating this
receipt into a pixel skill would discard those conditions and is not allowed.
A later route-capable strategy format must verify separate held-out
observations, bind source and runtime scope, and check each expected after
state. The receipt alone cannot establish that a recorded action caused a
result, authorize execution or promote anything.
