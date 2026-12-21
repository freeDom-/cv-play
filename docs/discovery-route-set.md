# Freeze several exact route proposals for offline review

Use one to four [pinned discovery route candidates](discovery-candidate-route.md)
for the **same discovery scope and exact contextual goal**. Keep the candidate
digests, scope digest, and goal separately from the input files. This is a
small, offline strategy artifact and one-step selector, not a Play bundle.

```sh
python -m cvplay.discovery_route_set compile --profile "$PROFILE" \
  --scope-sha256 "$SCOPE" --goal "$GOAL" \
  --member first.json "$FIRST_PIN" --member second.json "$SECOND_PIN" > routes.json

python -m cvplay.discovery_route_set propose --route-set routes.json \
  --route-set-sha256 "$ROUTES_PIN" --scope-sha256 "$SCOPE" \
  --goal "$GOAL" --prefix prefix.json
```

Hash the exact compiled bytes to save the route-set pin for later use.
Compilation re-verifies all constituent candidates against the current
indexed profile in one read-only SQLite snapshot. It retains their sorted
pins and exact contextual steps. Repeated member pins are refused. Identical
proposals from different members collapse without voting or counting them as
extra evidence. Limits are four members, 12 steps per member, 32 recording
references (including repeated references and original trials), 1,024
actions across the distinct selected recordings, and 128 KiB for the
compiled artifact.

The prefix is caller-reported offline data: exact `start` and `current`
state keys, and a `steps` array of every preceding transition from that start.
Each step has `before`, the structured `action` actually issued, and
`expected_after` set to the observed contextual state. All state keys have
the existing `PNG-digest:context-digest` form. For a first suggestion:

```json
{"start":"<recorded start key>","steps":[],"current":"<same start key>"}
```

After a matching transition add all three observed fields and update
`current`. The selector **does not** treat the previous proposed state as
received evidence. It matches the declared prefix from a member's exact
start and never resumes from an arbitrary midpoint or stitches paths
together. It returns one proposal with its before and expected-after keys,
or abstains on an unknown start, a mismatch, a distinct competing proposal,
or a contradictory recorded result. A prefix cannot bypass an earlier
ambiguity or contradiction. `matched_goal_state` only means the declared
state matched the exact endpoint, not independently verified game success.

Contradictions are checked in the union of each selected member's pinned
source recordings and original replay recording, including steps those
members did not select for their routes. Different final contextual states
or recorded terminal flags for the same exact before state and action
block that action. The scope is that explicit set of recordings, not a
search of every profile recording or every possible action. If the evidence
changes, recompile from independently verified member artifacts.

`propose` needs no database, member files, model or game. It validates a
bounded (32 KiB) prefix and uses only the pinned artifact. It does not open
screenshots or independently verify real screen state, chronology, action
delivery, capture independence, rewards, or authorization. The route set
and its output remain descriptive and cannot dispatch input or promote
a policy. Neither command changes the profile or its recorded evidence.
