# Persistent visual memory

Visual memory is a bounded local store of descriptive observations from
completed explicit native training recordings in registered offline games.
It verifies the original recording against its profile's existing evidence
and reads the source database without modifying it. Use a separate directory
for the memory store, with one environment and exact action capability scope.

```sh
cv-play --profile NEW_MEMORY visual-memory-ingest --source GAME_PROFILE --session SESSION_ID
cv-play --profile NEW_MEMORY visual-memory-status
cv-play --profile NEW_MEMORY visual-memory-query --frame FRAME.png --representation relational
```

Each transition retains exact frame digests, the existing quantized 8x6
spatial fingerprint, and an object-relative region inventory/geometry digest,
plus recorded action, native reward and terminal status. Queries expose
observed outcomes, distinct contributing trajectories, exact-frame aliases
and modal outcome fraction. Unknown matches return no candidates. Counts
are empirical, not calibrated confidence or semantic identity; sorting by
support is not action selection. The same abstraction may collapse
different states or miss visually changed but semantically equivalent states.

The store rejects evaluation sessions, unknown/proxy rewards, mismatched
scopes, corrupted source frames and changed imported session content.
Identical transition sequences are deduplicated conservatively, even if
their session IDs differ. It stores at most 128 episodes, 4096 transitions
and 8 MiB of logical JSON, with no silent eviction. Import is transactional,
and reads verify canonical checksums. These checks are not signatures or
proof of a human-independent source; the local database and source
recordings are trusted inputs. The store is not a substitute for native
evidence, a policy checkpoint, or a full replay archive. No native input,
reward creation or promotion is provided. Keep original recordings for
future independent replay and learning.

Review: check aggregate stored bytes before loading episode payloads, validate
new entries before opening a write transaction, and bound query outcome
lists to the 16 most frequent observations per action. Total distinct
outcomes and omitted counts remain visible; no action becomes authoritative.
Regression tests cover duplicate trajectories, unknown/proxy exclusion and
unchanged source evidence.
