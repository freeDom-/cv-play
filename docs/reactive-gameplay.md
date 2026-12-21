# Real-time reactive gameplay (experimental)

The local scheduler separates observation, deterministic skill selection, exact-frame validation and dispatch on a single environment owner thread. It never queues actions or invokes a remote model. Each tick gets its own fresh observation; if the next capture differs, the proposed action is discarded and the next tick starts from scratch. Observation-age, capability, foreground-window, pointer and stop guards are not relaxed.

`cv-play --profile PROFILE reactive-demo --skills examples/reactive-hurdles.json --seed 0` runs an independent real-time fixture with moving obstacles and three timed jumps. The supplied example is a hand-authored demonstration, not a learned policy. A seed changes control mapping and timing. No game-specific strategy is included in the scheduler. A deterministic-clock test verifies success while visual frames change over time.

On native Windows, `reactive-live --hwnd HANDLE --keys a,b --skills CATALOG.json --authorize` is an explicitly supervised offline-game-only session using the same foreground/input lease and F12 stop mechanisms as existing live gameplay. Use an optional private absolute absent `--stop-file` for cooperative external cancellation. No model or automatic tool approval is enabled. Use only a permitted test window and start with small budgets; native interactive validation remains operator work.

The catalog is a bounded JSON object with schema_version 1 and 1–100 v1–v4 declarative skills. The scheduler reports capture-to-dispatch and decision latency, changed/stale skips, native reward provenance and completion. Default is 10 seconds, 50 ms cadence, 100 ms maximum observation age and 32 actions; all are bounded. Cancellation is latched and polled while waiting; adapter calls cannot be interrupted by this scheduler. A blocking adapter call can exceed the nominal deadline, and a continuously changing frame can prevent all actions. The existing exact-frame guard is retained; no scene similarity overrides it. No training or champion promotion occurs.

The recording includes an initial observation and action results compatible with temporal analysis. If a final dispatch check refuses an already recorded action request, the recording is intentionally marked incomplete by the existing offline analyzers; no action was sent. Capture and OS input are not atomic, so a change between the final check and dispatch remains possible. Simulation-clock latency tests are not measurements of actual Windows capture/input latency.

## Paired clock-driven hurdle holdout

The original example always taps `a` when the red hurdle reaches the jump
window. The alternative [visible-cue catalog](../examples/reactive-hurdles-cue.json)
requires that same hurdle pixel and two visual probes in the rendered A, S or D
cue. Both are hand-authored using the existing declarative schema; neither
reads the seed, key mapping, stage, clock or private fixture fields. Probe
colors were selected on development seeds 0–2. A different font or capture
appearance can change the cue pixels and cause abstention; this is not OCR.

From the repository root in an environment with cv-play and Pillow installed:

```sh
python -B scripts/benchmark_reactive_hurdles.py > reactive-holdout.json
```

The script verifies the two frozen catalog files and runs the existing public
`reactive-demo` command in isolated fresh processes and disposable profiles.
The six public seeds (740000000–740000005; two per key mapping) and both
catalogs were fixed before this run. Both arms use a four-second deadline, a
40 ms tick interval, a 100 ms maximum observation age and an eight-action cap.
Arm order alternates by seed. The unmodified scheduler uses a real monotonic
clock and keeps exact fresh-frame checks. The script audits Python socket
activity, requires zero model and HTTP requests, and checks each recorded
native result against the rendered progress lights. It retains failures, skips,
and any unmatched final request; it cleans up the private fixture recordings.

| Catalog | Rendered goals | Actions | Failed taps | Median elapsed (s) | Median decision mean (ms) | Median capture-to-dispatch mean (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original fixed key | 2/6 | 38 | 32 | 1.872 | 0.530 | 3.546 |
| Visible cue | 6/6 | 18 | 0 | 1.754 | 0.491 | 3.658 |

Measured on one Linux x86-64 AMD EPYC 9V74 worker, Python 3.12.16 and Pillow
12.3.0. All six paired start frames matched; no stale or changed-frame skips
were reported in this run. The two fixed-key wins used the displayed A cue;
the other four runs hit the action cap. Elapsed time includes early stops and
is not directly comparable as a speedup. Timing columns are medians of the
existing per-run means, not percentiles over individual steps. Decision time
does not include capture or dispatch; capture-to-dispatch is observation age
before the in-process simulator action, not OS delivery latency.

The clock can run differently under load or at another cadence, and distinct
seeds can display the same pixels. This is a fixed-fixture comparison of two
hand-authored policies, not evidence of learned data efficiency, an enforced
CI timing gate, or qualification of commercial games or native input.
