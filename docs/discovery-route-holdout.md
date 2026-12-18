# Replay a pinned discovery route against separate indexed evidence

After exporting a [route receipt](discovery-route-receipts.md), keep its SHA-256
separately. Supply the pin and a trial session in the same profile:

```sh
python -m cvplay.discovery_route_holdout --profile "$PROFILE" --receipt route.json \
  --receipt-sha256 "$EXPECTED_SHA256" --trial "$TRIAL_SESSION"
```

This re-derives the exact canonical receipt from current indexed source rows
and checks the trial's own index receipt in the same read-only SQLite snapshot.
The trial must share the exact discovery scope and start, match the pinned
action and contextual outcome at each step, and not reuse a selected source
session or hash. Every replayed transition needs an exact action and endpoint
match in the source traces, and at least one must contain an intermediate image
digest absent from all selected source traces. Changing event clocks, moving,
omitting or repeating already-known frames, or appending material after the
route does not make an otherwise identical replay qualify.

This verifies an offline replay against different indexed evidence **only**.
The profile has no trusted acquisition or training-split ledger. It cannot
establish independent capture, rule out reused media with edited pixels, prove
the trial never influenced unrelated training, or verify native input delivery.
The result explicitly leaves capture independence, delivery and approval false.
It is not a strategy bundle and does not send input, call a model or promote
a policy. Recognizing a genuinely fresh but visually identical trial requires
stronger acquisition provenance; this check conservatively rejects it.
