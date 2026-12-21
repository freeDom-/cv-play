# Freeze and verify a local route candidate

Create the [pinned route receipt](discovery-route-receipts.md) first. Keep
its SHA-256, the expected discovery scope hash, and the distinct indexed
[offline trial](discovery-route-holdout.md) separately.

```sh
python -m cvplay.discovery_candidate_route compile --profile "$PROFILE" \
  --receipt route.json --receipt-sha256 "$ROUTE_SHA256" \
  --scope-sha256 "$EXPECTED_SCOPE_SHA256" --trial "$TRIAL" > candidate.json

python -m cvplay.discovery_candidate_route verify --profile "$PROFILE" \
  --candidate candidate.json --candidate-sha256 "$CANDIDATE_SHA256" \
  --scope-sha256 "$EXPECTED_SCOPE_SHA256"
```

Compile re-derives the exact pinned route and verifies the trial in a single
read-only snapshot of the current bound profile. It refuses missing physical
capture geometry, unsupported native scopes, mismatched pins, or failed or
non-distinct offline replay. The canonical bytes contain the scope and encoder,
ordered exact contextual before-state/action/after-state steps, source
digests, and the replayed trial digest. Hash the output bytes directly to
set the separate candidate pin. Verify checks the pin and rebuilds the exact
bytes; stale, narrowed, changed or fabricated evidence cannot silently match.

The result is a **non-executable candidate**, not the guarded pixel-catalog
bundle or a live authority. A profile identity suitable for native runtime
approval is not supplied by the recording schema. Replayed distinct content
does not establish capture independence, native delivery, game success or
approval. Compile and verify do not capture, call a model, dispatch input,
or change policies.

For a later descriptive check against other sessions, pin a separate
[operator-selected offline cohort](discovery-route-regression.md). The existing
candidate's `verify` command rechecks its original pins only, not recent data.

### Optional raw recording check

Use the existing `verify` command with a trusted, quiescent indexed
`--profile`, and independently select the completed raw sessions directory
with `--raw-recordings-root /path/to/sessions`. That directory contains the
session ID subdirectories (each with `events.jsonl` and PNGs). For example,
the raw recordings can come from a restored archive while the profile points
to a trusted index. No raw directory is inferred from `--profile`; default
`verify` behavior is unchanged.

The command finishes the existing read-only SQLite verification first. It
then walks the independent local raw root using POSIX descriptor-relative,
no-follow opens; there is no raw fallback on unsupported platforms. Only the
pinned source sessions and original replay are read. It checks each
referenced PNG's SHA-256, format and shape, and compares the parsed log's
canonical v1 evidence against the pins. Missing, unsafe, mismatched and
over-budget members fail verification. A success gives the recording count.

This checks current referenced files, not physical co-location with the
index or a point-in-time filesystem snapshot. The ordinary trusted SQLite
profile path is not a descriptor-pinned raw input. The index does not pin
whole `events.jsonl` bytes: whitespace and ignored fields can differ even
when canonical evidence matches. The command does not check unreferenced
files, prove capture independence or visual/game outcomes, grant authority,
or make database commits or file edits. Read-only SQLite may still use its
normal WAL coordination sidecars. Aggregate bounds are 17 sessions, 64 MiB
of parser bytes, 48 Mi decoded pixels, 8,192 events and 4,096 frame
references (including repeats), in addition to the per-recording limits.

To compare exact next steps across several separately verified candidates,
use the [offline frozen route set](discovery-route-set.md). It retains
contextual preconditions and postconditions and abstains on conflict.
