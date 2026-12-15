# Native Linux/X11 — first implementation slice

The shared native session engine can explicitly select environment `linux-x11`.
Windows remains the default and is unchanged. Install the optional X11 extra
with native Linux Python. There is no implicit backend fallback.

This first slice is deliberately intended for deterministic native fixture
testing on an isolated local Xvfb server. It also exposes a Python adapter
for a trusted, single-screen uncomposited local X11 display with directly
mapped root-child windows or a single verified EWMH-managed reparenting frame.
This is not yet a general Linux desktop integration: nested or unverifiable
frames, compositors, remote displays, Wayland/XWayland,
unsupported pixel formats and unverifiable target identity are refused.
The dashboard and CLI now expose explicit Linux target discovery and selection; see below.

## Automated qualification

Install Xvfb and xauth using the distribution package manager, then run:

```bash
python -m pip install -e '.[dev,x11]'
xvfb-run -a -s '-screen 0 1024x768x24 -nolisten tcp' \
  env -u WAYLAND_DISPLAY XDG_SESSION_TYPE=x11 CVPLAY_X11_TEST=1 \
  python -m pytest -q tests/test_native_x11.py
```

Never set the test flag on an ordinary desktop. The fixture explicitly creates
its own game-like window and sets focus on the disposable server, uses real
X11 GetImage and XTEST requests, and checks received key/button events. CI
runs this separately on Ubuntu Python 3.11 and 3.13; the seven-job release
matrix stays intact. The fixture covers crop coordinates, pointer-only
authorization, geometry/focus/occlusion refusal, lease, F12/external stop,
and the shared scheduler. Actual interactive Linux and Windows qualification
remains separate.

## Safety and scope

The adapter pins local PID and process start ticks using X11 properties and
/proc; it subscribes to window structure events. X11 properties are advisory:
this is not isolation from hostile clients on the same display. X11 focus
and global input checks cannot eliminate all races or input-grab interference.
The adapter never activates the target, bypasses compositor permissions, or
uses privileged device access. Use an isolated display for unattended tests.

Only a bounded selected client rectangle is requested with GetImage; normalized
pointer coordinates map back into that region. The initial capture format is
24-bit TrueColor, 32-bit padded little-endian RGB. Blank captures are preview
only; stale geometry and unauthorized actions are refused. XTEST request
processing is not verified game delivery. Releases are attempted on error or
stop; hard process/server crashes are not a guarantee of release. Native
rewards remain unknown; no automatic skill promotion.

Next: real native multi-step
menu fixture with scripted loopback model, and cross-session observation
fixture with service restart and persisted evidence checks. Then qualify
window-manager and compositor integration and interactive Linux games.

## Application workflows

Run `cv-play serve --enable-native` on a supported Linux desktop or the
isolated display. Create a game profile with game ID `linux-x11`, choose
its exact allowed keys/buttons, then list visible windows on Live gameplay.
The backend is fixed by the profile; Windows and Linux identities and data
are never interchangeable. The status API reports available native backends;
the legacy Windows-only `native_enabled` flag remains compatible.

CLI examples (use a separate profile and the actual listed XID):

```bash
cv-play native-targets --backend linux-x11
cv-play --profile LINUX_PROFILE visual-explore-live --backend linux-x11 \\
  --target XID --keys w,a,s,d,space --authorize --seconds 10
cv-play --profile LINUX_PROFILE visual-explore-live --backend linux-x11 \\
  --target XID --keys w,a,s,d,space --authorize --remember-controls
```

`hybrid-live` likewise accepts `--backend linux-x11 --target XID`, with
its existing explicit catalog or model authorization and action limits.
The `--hwnd` alias and Windows default are retained. The older Windows-only
commands remain Windows-only. Application API regression tests exercise real
Xvfb preview and catalog playback, invalid and mismatched target identities,
backend opt-in and unknown reward provenance.

## Experimental reparenting support

Discovery includes bounded `_NET_CLIENT_LIST` entries. A managed client must
be visible, carry the existing local PID/host identity properties, and be a
direct child of a visible root-child frame. Frame and client identity are
pinned for the session; reparenting or unmapping stops it. The entire client
must fit within its rectangular frame. Sibling stacking checks at both levels
and pointer ancestry must agree before capture/input. The adapter does not
activate a window or click decorations. Tests use real reparented X windows
with a synthetic EWMH client list, not an actual window manager. Real desktop
qualification (e.g. Openbox) remains required; compositors and nested frames
still fail closed. These checks do not isolate hostile X11 peers.

## Openbox qualification

The additional Openbox fixture starts an actual non-compositing window manager
on a fresh disposable Xvfb server, discovers the EWMH-managed client, verifies
client/crop coordinates and actual key/button receipt, and refuses input after
focus moves to a second managed window. Run only on an isolated test server:

```bash
# Install Xvfb, xauth and openbox via the distribution package manager.
python -m pip install -e '.[dev,x11]'
xvfb-run -a -s '-screen 0 1024x768x24 -nolisten tcp' \\
  env -u WAYLAND_DISPLAY XDG_SESSION_TYPE=x11 CVPLAY_OPENBOX_TEST=1 \\
  python -m pytest -q tests/test_x11_openbox.py
```

This qualification is specific to the tested Openbox configuration and does
not imply support for arbitrary window managers, compositors, XWayland or
actual game delivery. The production backend never activates a target.


### Managed application workflows

The Openbox qualification also runs the same event-driven model-menu and
control-memory scenarios used on a bare Xvfb server. The game fixture waits
for real window-manager reparenting, verifies its client frame and focus, and
receives normal X11 input events. It uses the authenticated dashboard API
and a scripted loopback HTTP endpoint for three consecutive mouse-only menu
transitions (thinking off/low). The movement scenario checks persistent
observations through a service restart, scope isolation, opt-out and
cancellation. Existing bare-Xvfb regressions still run separately. No vision
model or commercial game is required; passing these scenarios does not prove
that Marble Age or Roguelike will work on an operator's desktop.

## Check server prerequisites

Run `cv-play native-check --backend linux-x11`, or select a Linux profile and
click **Check Linux backend prerequisites** in Live gameplay. The explicit
read-only check uses a subprocess with a five-second timeout to verify the
same X server connection, composition, screen, XTEST and pixel-format
requirements as the adapter, plus F12 mapping. No target is selected, no
pixels are captured and no input is injected. Status polling remains cheap;
its backend flag is a candidate-environment hint, not a successful probe.
A passed check is neither actual capture/input qualification nor authorization.
The real adapter must revalidate all prerequisites and target safety checks.


## Interactive Linux qualification

After installing the optional X11 extra, run from the repository root:

```bash
python scripts/qualify_x11.py > capture-x11.json
python scripts/qualify_x11.py --authorize-input > input-x11.json
```

For an actual non-compositing window manager (for example Openbox), add
`--expect-managed` to each invocation to require a verified managed client.
Click Start in the disposable fixture, then leave it focused and unobstructed.
The first command refuses all input; the second explicitly authorizes only
the fixture's bounded key and mouse actions. F12 remains reserved for emergency
stop. The program does not focus or activate a window. Do not use a normal
desktop for the automated test's simulated Start click.

The JSON records version, available build revision, server prerequisite
result, managed/direct classification, capture/crop geometry, known fixture
pixels, exact key/button receipt, cursor and receipt coordinates, release and
stop checks. It contains no screenshot image, credentials, game profile or
model request. OS admission, fixture receipt and real game delivery are
separate. A passed capture-only report does not qualify input. Interactive
focus-loss, occlusion, display layout and game-specific tests remain separate;
the script does not claim full multi-monitor or DPI qualification. Reports
are operator-supplied evidence, not cryptographic attestations.


Validate a capture/input report pair with:

```bash
python scripts/check_x11_reports.py capture-x11.json input-x11.json
```

The checker rejects incomplete checks, inconsistent scope flags, duplicate run
IDs, failed or mismatched admission counts, mixed version/revision/management
groups, and oversized reports. A complete pair means both report scopes
passed; it does not prove that the same desktop or game was used.


### Desktop geometry evidence

Schema 2 fixture reports include the actual X11 root pixel rectangle and,
when available, the bounded logical regions reported by Xinerama. The report
identifies which of those regions wholly contain the client. A missing
region list is unknown, not an invented monitor; a client spanning regions
is not automatically disallowed by this diagnostic. The checker accepts
older schema 1 reports separately and will not combine them with schema 2
or with a different reported root/region layout. It does not attest physical
monitor identity, DPI/scaling, transformations or the same desktop.

The production adapter rechecks root dimensions during capture and before
dispatch, rejecting stale observations after a root size change. This does
not detect every same-size topology change. The automated fixtures exercise
actual edge placement, cropped input and offscreen refusal at 1024x768 and
1280x800; the changed-root guard also has a deterministic injected reply
test. These are isolated single-root Xvfb tests, not physical multi-monitor
qualification. Repeat capture/input reports on each real display arrangement
and retain the operator's display and scaling settings separately.
