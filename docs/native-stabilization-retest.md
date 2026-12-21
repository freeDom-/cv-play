# Native stabilization retest (v0.24.0)

The operator's December 14 v0.23.0 report confirms installation, version/dashboard startup, capture-only qualification, primary monitor at 100%, and Roguelike movement detection (5/25 checklist items). It does not confirm the other checklist items. Marble Age navigation (#183) and Roguelike persistent observations (#184) still require actual-game retests. Keep these separate from automated fixture evidence.

## 1. Update and establish baseline

Back up the profile workspace, stop the running dashboard, and install the published release in the native Windows Python environment. Check `cvplay.__version__`; restart `cv-play serve --enable-native` with the same workspace. Use only automation-permitted offline games in a reversible state. Keep F12 available. Run `scripts/qualify_windows.py --authorize-input` against its disposable fixture before actual input tests. See [Windows qualification](native-windows-qualification.md) for DPI matrix.

## 2. Marble Age (#183)

Select the exact visible game window. Preview first. Use a mouse-only profile (no keys, click/left; drag only if explicitly required), model-assisted play, menu intent, and separate screenshot authorization. Start with 30 seconds, four model requests, thinking off and exact revalidation. Focus the selected game during the countdown. Record actual screen transitions and compare against native action results; verify at least three consecutive valid model decisions across the test runs. Repeat with low reasoning effort and, if needed, a 20- or 25-second request wait budget for slower local models (allow at least the timeout plus three seconds for the session). A longer request budget may reduce the number of decisions admitted in the same session. Use only clearly visible existing local profile/scenario selections; do not enter purchases, login or destructive menus.

Check stop reason, reasoning actions/requests, physical HTTP attempts, status, completion token metadata, stale reasons and capture/dispatch counters. Distinguish:
- no HTTP request: authorization, effective request budget or capture refusal;
- HTTP failure: status, timeout or transport diagnostic;
- completion failure: invalid JSON, truncation or action validation;
- genuine abstention: no appropriate visible action;
- stale proposal: current frame or geometry changed;
- admitted click without game transition: actual game delivery not established.

Stop once with a request pending; confirm no late input. Never disable fresh recapture or safety checks to force progress.

## 3. Roguelike (#184)

Use the original keyboard-only profile and the same capture scope for all sessions. Authorize only w,a,s,d,space, use supervised visual exploration, 30 seconds, 150 ms settling. Inspect saved control observations before the first run; record matching and total sessions, counts and eligible keys. Opt in separately for each run. Allow a complete bounded session to finish without Stop, focus loss or F12. Check persistence status (committed, skipped, capacity or failed), per-key changed/trial counts, and unknown reward. Inspect again. Restart the dashboard and repeat using the same profile and crop. Expect matching prior session counts and, after repeated qualifying changes, eligible hints and prior-supported taps. Hints are a soft ranking preference, not guaranteed selection. Run once with opt-in disabled; ledger counts must not change. Test cancellation separately; interrupted sessions must not commit. Capture-scope changes intentionally produce distinct ledgers. A key requires at least two trials and at least two thirds changed observations to qualify as a hint.

Use the [offline Explore summary comparison](native-explore-retest-summary.md)
to check prior session count changes across the ordered downloads. Verify
restart, exact profile/crop and actual in-game behavior separately.
If the original completed Explore recordings are available, document visible
movement separately with [exact operator objective labels](discovery-mechanics.md#attach-an-operators-visible-objective-label).
The labels are not part of the sanitized downloads and do not change reward
or qualify the run on their own.

## 4. Automated native testability

On a Linux machine with Xvfb and xauth, install `python -m pip install -e '.[dev,x11]'`. Run only on a disposable X server:

```bash
xvfb-run -a -s '-screen 0 1024x768x24 -nolisten tcp' \
  env -u WAYLAND_DISPLAY XDG_SESSION_TYPE=x11 CVPLAY_X11_TEST=1 \
  python -m pytest -q tests/test_native_x11.py tests/test_app_native_x11.py \
    tests/test_native_menu_x11.py tests/test_native_control_x11.py
```

The scripted HTTP endpoint is not a vision model. The real X server and fixture-side receipt assertions verify OS capture/input and application flow. No user screenshots, credentials or commercial game binaries are required. Do not set the fixture flag on an ordinary desktop.

## 5. Evidence to retain

For native **model play** or **Explore**, use **Download retest summary**
under **Session report** once the session ends, in the same dashboard tab
that started it. The local JSON contains counters and known status codes
only. It omits screenshots, endpoint and model identifiers, window and
profile identifiers, key names, paths, and raw errors. The next started
session replaces this summary, so save each arm you want to compare. A
`null` field means unavailable or unrecognized, not zero. An empty attempt
or completion history means the app supplied a history with no entries. Keep the two
game reports separate and write down what actually happened on the screen;
this export cannot prove delivery, restart, or native qualification.

Record version/build revision, OS, display scale, model settings (not secrets), actual game behavior and the retest summary, when available. Export the relevant profile recording and SQLite ledger after stopping the application. Review screenshots for private content before sharing. Pending tests include focus loss, resize, Stop/F12, crop mapping, reviewed catalog, timeout/cancellation and other DPI/monitor cells. Report untested separately from failed. The remaining cross-platform roadmap is broader X11 window manager qualification, followed by consent-based Wayland support.

## Supervised turn advancement

For a slow local vision model, menu and turn sessions allow up to 90 seconds.
The 25-second wait reserves 27 seconds before each request. Exact matching
remains the default for menu sessions. The optional fixed-dialog mode accepts
a click inside a centered high-contrast rectangular panel only when its pixels
remain unchanged and no more than 3% of the frame changes outside it. This is
a visual heuristic. Verify the destination yourself.

After entering gameplay, use a separate native profile with only left click
enabled. Preview the full game window. In model-assisted play select **Advance
turns only**. Specify normalized left, top, right, bottom bounds enclosing only
the turn button and its changing counter. Measure from the client area's top
left. Width must be 5–30% and height 5–20%. Do not include adjacent controls.
The model sees the entire screenshot and the approved bounds. It can abstain.

Start with one request and keep F12 available. The limit is three requests
and at most three clicks. Each proposed point must be inside the bounds.
A fresh check requires unchanged control pixels and a small surrounding margin
when background motion affects up to 5% of the frame. Focus, window identity,
geometry and capture age checks still apply. An unchanged control after a
click stops the session. A hover effect or animation can change control pixels
without advancing a turn. Verify the turn number independently. This mode
does not allocate resources, select research or measure strategy quality.
