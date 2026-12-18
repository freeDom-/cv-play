# Paired discovery benchmark and supervised retest pack

This pack measures matched trials, not native input delivery. Start with the
existing [native retest protocol](native-stabilization-retest.md), including the
disposable fixture, exact target preview, explicit authorization, and emergency
stop. No game, model endpoint or window is contacted by the following commands:

```sh
python -m cvplay.discovery_retest template --build EXACT_COMMIT --backend windows > retest.json
python -m cvplay.discovery_retest measure retest.json
```

Use a 40-character lower-case Git commit SHA. Choose `linux-x11` only for an
already operator-qualified X11 environment, or `fixture` for synthetic
measurements. The generated pair IDs represent declared scenarios, not automatic
game identification. Choose goal checks and budgets before running, record
them in your private retest notes, and use the same build, backend, game state,
capture scope, goal and budget across the three arms. Use distinct recording
IDs and never submit the same trace as two trials. Repeat with separately
chosen layouts where available. Do not mix the two games' results.

| Arm | Run |
| --- | --- |
| First | Run from a fresh isolated discovery profile. Save only authorized discovery evidence. |
| Resumed | Restart, restore the same scenario, and rerun with the first arm's persisted evidence. Keep that evidence snapshot unchanged. |
| Scratch | Restore the same scenario and rerun with independent clean memory. Match all settings except reuse. Alternate the order of resumed and scratch if the reset permits. |

For Marble Age #183, choose a reversible local menu destination, log visible
arrival and return separately from HTTP success or click admission, and retain
only sanitized recording references. For Roguelike #184, predeclare the movement
checks, verify visible effects and matching persisted observations after restart,
and separately confirm that opt-out and cancellation do not update persistence.
If durable discovery resume is unavailable in the tested build, leave that arm
`not_run`, not a synthetic success. Neither supervised retest is claimed here.

Fill `actions`, `repeated_probes`, `model_requests`, and `elapsed_ms` from the
trace (elapsed wall time, rounded to milliseconds; physical endpoint attempts,
not just accepted actions). Define a repeated probe before running, for example
testing the same control in a previously verified matching screen context.
Classify each arm as `success` only when the visible goal check passes,
`failure` for a verified failure, and `unknown` when the result isn't known.
For `not_run`, leave both session and cost null. Set realistic matched budgets in
the template before running. For zero-cost runs without recording evidence, leave
the arm unrun or record a verified bounded trace; never invent session IDs.

Measurement reports resumed minus baseline costs, outcome cross-tabs, and
missing-pair counts separately for each case. Repeated-probe reduction is
reported only for paired successes with a positive baseline probe count; it
does not replace the outcome matrix. The tool validates shape, budgets, and
distinct references, not private recordings or visible goals. Native
qualification always remains false; an operator must independently verify the
recordings, observed outcomes, permissions, and stop behavior. Do not publish
raw screenshots, game saves, personal data or secrets.

For a strict read-only comparison from completed Roguelike native Explore
recordings, use [the paired evidence collector](native-paired-evidence.md).
