# Native Windows qualification (v0.20 priority)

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
The JSON report distinguishes capture-only from input-authorized runs.
A missing interactive desktop is not a successful qualification. Report
Windows version, display scale and monitor arrangement separately.

## Proposed next PRs (Windows-first)

- #136: real interactive fixture and reproducible baseline (this PR).
- #137: native input delivery hardening; checked Win32 return counts, extended
  key mapping, partial-send recovery, stop and lease regression tests.
- #138: capture reliability, explicit geometry and DPI handling across
  monitors, resize, occlusion and capture latency diagnostics.
- #139: animated-game observation freshness and guarded action dispatch;
  preserve target identity, stop conditions and explicit authorization.
- #140: supervised native UI workflow, end-to-end recording and Windows
  qualification matrix (100/125/150% DPI, multiple monitors, focus loss,
  cancellation, real endpoint as a separately authorized experiment).
- #141: v0.20.0 release with exact reviewed CI and honest native evidence.

Do not claim real game mastery, support for protected games or universal
capture from this fixture. Actual Windows hardware runs remain required;
no unattended input or anti-cheat bypass is proposed. Do not promote policies
from visual proxy rewards. Retain the existing seven-job release gate.
