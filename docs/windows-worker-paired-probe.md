# One paired-control probe in the Windows native worker

The Python native worker accepts an optional `paired_control_probe` in an
already-authorized, supervised Windows Explore run. Nothing is enabled by
default, and the dashboard does not expose it. The CLI requires a separate
native profile, one allowlisted key, `--max-actions 1`, `--settle-ms 0`,
and the ordinary fresh `--authorize` option. Holds and remembered-control
writes are refused, and no model is used. `--settle-ms 0` disables the
ordinary extra post-tap wait; the paired sampler still measures both bounded
windows from their respective original observations.

List the exact authorized Windows window with `cv-play windows`, then use
its HWND (replace `123456` below). Use a short supervised session in a stable,
reversible offline scene; do not interact with the target after focusing it.

```powershell
cv-play --profile .cv-play/paired-fixture visual-explore-live --backend windows --hwnd 123456 --keys a --seconds 2 --max-actions 1 --settle-ms 0 --authorize --paired-control-probe pairing-fixture
```

The game ID is a local evidence label, not a way to select or authorize a
window. The CLI uses the fixed diagnostic offsets of 90 and 135 ms with
20 ms tolerance and a 34 ms sham release boundary. A slow or changing
capture may withhold the tap or leave no pair. If the tap already happened,
a failed active capture does not undo it. Standard Explore without the
opt-in is unchanged.

For direct Python use with an operator-approved `profile`, `hwnd` and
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
Only a mock Win32 worker fixture is automated here; hardware timing, actual
games, durable admission and dashboard integration remain unverified.

### Interactive Windows qualification fixture

On a disposable native Windows desktop, first run the existing
[adapter qualification](native-windows-qualification.md). It does not qualify
paired timing. For the CLI test, run this separate, input-receiving-only Tk
window in native Windows Python; it never sends input:

```python
import tkinter as tk

root = tk.Tk()
root.title("cv-play paired probe fixture")
root.geometry("360x240")
root.resizable(False, False)
canvas = tk.Canvas(root, bg="#286498", highlightthickness=0)
canvas.pack(fill="both", expand=True)
canvas.create_rectangle(24, 86, 100, 198, fill="#e8a040", outline="")
tile = canvas.create_rectangle(210, 86, 335, 198, fill="#40c080", outline="")
canvas.create_text(180, 36, text="Authorized tap: A", fill="white")

def released(_event):
    print("A up", flush=True)
    canvas.itemconfigure(tile, fill="#f3c853")

root.bind("<KeyPress-a>", lambda event: print("A down", flush=True))
root.bind("<KeyRelease-a>", released)
root.mainloop()
```

Select the uniquely titled fixture via `cv-play windows` and run the CLI
example above, giving it focus during the countdown. For a matched run, check
exactly one fixture-side A down/up, an unchanged passive window, and a
terminal `recorded` pair linked to the ordinary one-tap result. The active
window should show the tile change once repaint completes; delayed repaint
or rejected sample timing is a result to record, not a reason to retry
automatically. Restart the fixture for each run.

- Run once without `--authorize`: expect the CLI to refuse before capture or
  input.
- For the lost-target check, start an authorized run against the fixture's HWND
  and close that fixture during the focus countdown. Keep the originally
  supplied HWND; do not substitute another valid HWND, which would authorize a
  different target. Expect refusal before capture or input.

Report actual capture timing, any missing pair and each fixture-received
event separately. This does not qualify an independent game.
