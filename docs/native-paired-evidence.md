# Collect matched native Explore evidence without sending input

This is a strict, read-only collection path for the native **Roguelike #184**
tap-memory retest. Use the existing [supervised retest protocol](discovery-paired-retest.md)
for capture and explicit authorization. This command never starts a job, opens
a window, presses a control, makes a model request, changes a profile, or qualifies a native game.

1. Pick a visible goal and an exact reproducible starting screen. Run the
   bounded native Explore session on a fresh warm profile with saved control
   observations explicitly enabled. Complete it normally, with repeated
   supported taps that can be stored in its native control ledger.
2. Restart cv-play and reset the game to that same visible state in the **same
   authorized window**. Run Explore on the same warm profile with the same
   settings and fresh authorization. Checkpoints may record progress and
   budgets, but opening one does not prove memory reuse or restore the game.
3. Reset to the same state and repeat with the same settings, including the
   per-session control-observation opt-in, on a separate fresh scratch profile.
   Its initial ledger must be empty. Complete this run normally with at least
   one tap so it writes its own control-observation receipt. Alternate the order of the resumed and
   scratch runs across separately chosen pairs when the game permits.

After all three runs complete, record the goal and your observed outcomes in
a manifest. Example (replace the IDs, build, and any budget or outcome values
with the actual values; `build` must exactly match all recording diagnostics):

```json
{
  "schema_version": 1,
  "source": "operator_capture",
  "id": "move-01",
  "case": "roguelike-184",
  "build": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
  "backend": "windows",
  "goal_id": "move-and-return",
  "operator_restarted": true,
  "budget": {
    "actions": 32,
    "repeated_probes": 32,
    "model_requests": 0,
    "elapsed_ms": 10000
  },
  "trials": {
    "first": {
      "session": "11111111111111111111111111111111",
      "outcome": "failure"
    },
    "resumed": {
      "session": "22222222222222222222222222222222",
      "outcome": "success"
    },
    "scratch": {
      "session": "33333333333333333333333333333333",
      "outcome": "unknown"
    }
  }
}
```

```sh
python -m cvplay.discovery_evidence_benchmark --manifest paired.json \
  --warm-profile /path/to/first-and-resumed-profile \
  --scratch-profile /path/to/scratch-profile
```

Use completed dashboard native Explore recordings (`windows` or an independently
qualified `linux-x11` desktop), and close competing writers while collecting.
Collect before running additional opt-in sessions on either profile. The warm
profile must have only the first and resumed receipts, and the scratch profile
must have only its own receipt. A copied trace in an unrelated empty profile
cannot substitute for that receipt.
The collector validates paired captures and frame hashes, the exact recorded
window identity, starting frame, physical capture rectangle, backend, crop,
capabilities, and Explore settings. It rejects copied or mixed-profile
evidence. It replays the paired frames through the worker's pooled-state
comparison and verifies the recorded visual effects and per-key trial and
change counts against the terminal record and profile receipts. The resumed
recording must load the first trial's committed ledger
summary and actually record supported taps. The first action is checked
against the existing cold or warm policy from the pinned starting frame.
A prior-supported tap or different opening proposal is not physical delivery
or causal evidence of improvement.

The output embeds the standard report and comparison, plus counts of exact
(before-frame, action) probes seen in the first trace that reappear in the
resumed and scratch arms. This frozen reference is the same for both re-runs.
It is separate from the benchmark's within-trial repeats. Action counts,
zero model requests, and worker elapsed milliseconds come from the traces;
outcomes and actual process restart remain operator declarations. Profiles,
raw screenshots, target identifiers, and credentials are not emitted.

This collector does not accept fixture manifests, unrun arms, incomplete
recordings, legacy recordings without paired visual effects or commit receipts,
or model-assisted runs. Use the existing manual pack for partial
results or the separate **Marble Age #183** retest. A structurally consistent
local recording is not proof of game identity, restart, delivery, or success.
