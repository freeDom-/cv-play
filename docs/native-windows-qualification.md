# Native Windows qualification (v0.20 priority)

Phase 2 uses one per-monitor DPI-aware client desktop capture for all input scopes. The selected window must remain visible and foreground, fully on the virtual desktop, with no overlapping visible higher-Z-order window rectangles and nine sampled client points owned by that window before and after capture. These checks are conservative and do not prove complete occlusion absence; transparent or cloaked windows may cause refusal. Uniform, near-uniform or very low-contrast frames are flagged; gameplay and model submission stop conservatively, while capture-only preview can show the suspect frame. Static but visually varied content is not classified as blank. The client crop differs from the earlier keyboard-only whole-window capture: revalidate old keyboard catalogs before playback. No WGC backend is claimed; fullscreen/protected surfaces may remain unavailable.

The regular Windows CI matrix validates packaging and mocked input behavior.
It does not establish that real capture, foreground checks or injected input
work on a user's interactive Windows desktop.

## Supervised baseline

Run from the repository root in native Windows Python (not WSL):

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe scripts/qualify_windows.py
.\.venv\Scripts\python.exe scripts/qualify_windows.py --authorize-input
```

Click Start on the disposable fixture, then leave it focused and unobstructed.
The first command performs real client-area capture and checks known fixture
pixels. The second explicitly authorizes bounded keyboard and mouse actions
to that same process-owned window, checking received events and key release.
F12 remains reserved for emergency stop. Do not interact with other windows
during the run. The existing OS-global input focus race is not eliminated.
No game, model, credentials, screenshots on disk or network requests are used.
The JSON report distinguishes capture-only from input-authorized runs. Checked SendInput admission counts are distinct from the fixture's received Tk events. A zero return latches stop and attempts cleanup; it may indicate UIPI or another OS failure, not a reason to bypass protections. Ordinary gameplay never claims verified game delivery from OS admission alone.
A missing interactive desktop is not a successful qualification. Report
Windows version, display scale and monitor arrangement separately.

## Phase 2 interactive acceptance checklist

Phase 1 (#137–142) is merged. Phase 2 capture, input and diagnostics are #143–145.
This fixture extension (#146) is a test instrument, not evidence that the
interactive tests have already passed. See [the roadmap](roadmap.md) for the
release gate.

1. Run capture-only and input-authorized qualification separately on the primary
   monitor. The JSON must show schema 3, capture quality, client geometry,
   keyboard-only capture, DPI and virtual desktop, and all requested checks.
2. Repeat on a secondary monitor (including negative desktop coordinates if
   applicable) and at non-100% Windows scaling. Before clicking Start, move the
   fixture fully inside the chosen monitor and leave room for its small resize
   probe. Do not move it after starting. Do not elevate processes or bypass
   protected/fullscreen surfaces to obtain a pass.
3. The input-authorized run must show received ordered Tk events for taps,
   holds, chords, clicks, wheel and drag; separate checked SendInput counts;
   geometry-change refusal before input; pointer-only click/drag; and stop
   latching. The capture-only run must flag the deliberately uniform fixture
   without issuing any OS input. F12 can also be tested manually during a run:
   interruption is expected, not a passing full qualification.
4. Start the dashboard with native supervision enabled. Create a Windows
   profile with only click/drag and left mouse button, select the disposable
   fixture or an authorized offline game, and use Capture only first. Verify
   the preview, geometry and capture diagnostic. Use a reviewed catalog or
   separately authorize model-assisted play. Confirm the final report includes
   OS admission counts and **does not claim native game delivery verified**.
5. Intentionally focus another window or cover the client during a test. No
   further input should occur; verify a structured failure code and stage in
   the session report and Knowledge & replay. Test dashboard Stop and F12
   separately. Select another game deliberately if desired: profile labels
   are not identity constraints, the selected HWND/PID/TID is.
6. If desired, separately authorize the dashboard synthetic model check and
   then a short model-assisted session with the configured endpoint. Do not
   upload credentials. Capture-only and catalog-only require zero model
   requests. Animated gameplay still uses exact recapture checks. Phase 3 adds an explicitly selected menu-only left-click guard for tiny changes at the outer 5% of the image (at most 0.5% of pixels, with exact interior pixels). This is an experimental visual heuristic, not semantic equivalence. Test exact mode first; never interpret an abstention as confirmed gameplay entry.

Save the JSON reports (for example via PowerShell):

```powershell
.\.venv\Scripts\python.exe scripts/qualify_windows.py > capture-primary.json
.\.venv\Scripts\python.exe scripts/qualify_windows.py --authorize-input > input-primary.json
```

Record whether each run used Windows 100%, 125%, 150% scaling, primary or
secondary monitor, windowed or borderless mode, and any known capture failure.
Share only the resulting sanitized JSON and intended dashboard recordings.

Do not mark actual arbitrary-game input delivery or learning as verified on
the basis of OS acceptance, screenshots, mocked tests, or the Tk fixture.


## Phase 6 measured DPI/monitor matrix

The fixture now creates its own window under per-monitor-v2 thread awareness, measures actual HWND DPI and monitor containment, and rejects a mismatched requested scale or monitor before input. It also checks that a capture-only adapter refuses input and that a stopped pointer adapter attempts zero additional OS events.

For each of 100%, 125%, 150% scaling (96, 120, 144 DPI), and for each primary/secondary monitor, run both capture-only and input-authorized modes. Move the fixture fully onto the chosen display before clicking Start. Example:

```powershell
.\.venv\Scripts\python.exe scripts/qualify_windows.py --expect-dpi 120 --expect-monitor secondary > capture-120-secondary.json
.\.venv\Scripts\python.exe scripts/qualify_windows.py --expect-dpi 120 --expect-monitor secondary --authorize-input > input-120-secondary.json
.\.venv\Scripts\python.exe scripts/check_windows_matrix.py capture-100-primary.json input-100-primary.json capture-120-secondary.json
```

Supply all twelve distinct reports to the checker for a full matrix pass; the last command illustrates an intentionally incomplete invocation. It rejects missing cells, duplicate run IDs, wrong version/build mixtures and incomplete fixture/OS checks. On a single-monitor setup report the secondary cells as outstanding. These are operator reports, not attested proof. Keep dashboard focus-loss, F12 and real-game tests separate. Do not treat synthetic checker tests or a fixture pass as actual game delivery or model qualification.
