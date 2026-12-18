# One paired-control probe in the Windows native worker

The Python native worker accepts an optional `paired_control_probe` in an
already-authorized, supervised Windows Explore run. It is not enabled by the
CLI or dashboard. The run must be tap-only, with an explicit target identity,
an existing `VisualExplorer`, no model or remembered-control writes, and
`max_actions=1`. Standard opt-out behavior is unchanged.

For an already prepared, operator-approved `profile`, `hwnd` and
`window_identity`:

```python
from cvplay.actions import ActionCapabilities
from cvplay.native_hybrid import run_native_hybrid
from cvplay.paired_control_sampling import Schedule
from cvplay.visual_exploration import VisualExplorer
from cvplay.windows_control_probe import WindowsControlProbe

caps = ActionCapabilities(("a",))
report = run_native_hybrid(
    profile, hwnd, caps, (), goal="bounded authorized movement probe",
    authorize=True, expected_identity=window_identity,
    seconds=2, max_actions=1, max_requests=0, max_age_ms=500,
    local_policy=VisualExplorer(caps),
    paired_control_probe=WindowsControlProbe(
        "your-game", Schedule((90, 135)), sham_release_ms=34,
    ),
)
```

The timing numbers are an example, not native calibration. The sampler
withholds the original candidate if it cannot complete the passive sham
while the broker remains idle, reacquire the exact approved view, and
pass the existing freshness, authority and stop checks. It does not choose
or send a second action, reset the game, or extend the session deadline.
The broker checks stop, deadline and observation age again immediately
before admitting fresh OS events. It still releases an already-attempted
press when the session is stopped.
After the already-scheduled tap, it records a pair only if the existing
SendInput broker returns a matching acknowledged release and both windows
pass acquisition and elapsed timing checks. A failed post-action probe
does not fabricate a matched pair or replace the normal action outcome.

The appended `paired_control_probe` event links both exact pre-frames and
timed frame references to the original action and session. Treat it as
tentative until the same session ends with `paired_control_probe: "recorded"`.
A stop or expiry noticed after append but before session finalization emits a
step-linked `paired_control_probe_invalidated` event and reports
`paired_control_probe: "invalidated"`. A missing or unmatched attempt
does not create a pair. Unrelated attempts, scope changes, or context drift
can also leave no usable pair. Frame recording retains the existing profile
quota and only occurs on explicit opt-in.

The sham attests broker idleness under the checked owner-thread and generation
guards, not OS-wide absence of external input. The operator must prevent
other sources from sending input during the run. Even a recorded pair is
explicitly marked `ledger_eligible=false` and does not infer causality, game
delivery or reward, update the control ledger, or promote a strategy.
Only a mock Win32 worker fixture is exercised here; hardware timing, actual
games, durable admission and dashboard integration remain unverified.
