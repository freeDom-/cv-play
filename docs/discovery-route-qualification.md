# Run the pinned-route qualification fixture

```sh
cv-play qualification-discovery-route
```

This bounded command takes no profile, window, model, endpoint, or adapter.
It builds three distinct **scripted recordings** of the registered local
fixture in its own temporary directory. They have two identical button/key
outcomes but different actually rendered intermediate frames. The first two
traces support one route; the third exercises the existing held-out verifier.
The records use the repository's native-shaped evidence format, but the
screens and actions are synthetic. This is not a discovery training result
or a game with a learned control scheme.

A new Python process reopens the file-backed profile, rederives the exact
candidate and scope pins, then runs the frozen route on a fresh instance of
the same in-process fixture using the **existing hybrid scheduler**. No
policy type gate is monkeypatched. The private fixture admits one Enter tap
and one bounded click; actual accepted actions, not inferred hidden game
state, extend the last-two visual history. Start history is empty. The
scheduler recaptures before dispatch and must observe the next fresh exact
postcondition after each accepted action. Unexpected frames, stale inputs,
cancelled dispatch and missing delivery prevent the next action. No fallback
model, native backend, or OS input is used. Evaluation does not write game
evidence or policy records; SQLite may still create ordinary WAL coordination
sidecars for a read-only connection.

On success the JSON reports two fixture deliveries and two verified
postconditions, zero reasoning requests, actual scheduler elapsed time,
and unchanged database and candidate file bytes. The temporary directory
is removed. Nothing grants runtime or catalog authority, promotes a
strategy, verifies a real game's delivery, measures learning efficiency,
or qualifies a native backend. The fixture shares the production scheduler
but deliberately cannot run on an arbitrary environment.
