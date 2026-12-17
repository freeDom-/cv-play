# Native Wayland feasibility (v0.26.0 design)

This is a research work package, not a registered native backend. Existing
Windows and X11 profiles, authorization and input guards stay unchanged.
Wayland must not fall back to XWayland, XTEST, privileged uinput or compositor
control shortcuts to bypass consent.

## Read-only capability probe

Run from the intended desktop user session:

```bash
cv-play wayland-check
```

The optional GLib `gdbus` command is required. The diagnostic requires a
Wayland environment hint and a single Unix session bus address; it uses
five fixed property reads with a shared five-second subprocess wait budget.
The desktop portal service may be activated by these reads. It neither
creates a session nor opens a permission dialog, stream, or input channel.

The report records ScreenCast and RemoteDesktop versions and their source,
cursor and device bitmasks, with per-property status. Missing or malformed
properties stay unknown; positive advertisements are only capability hints.
No portal response is treated as a grant. All readiness, capture, input,
identity and authorization flags remain false. Raw bus errors and addresses
are not exported. A partial response is useful evidence, not a backend
failure or success verdict.

## Protocol basis

Official XDG Desktop Portal API references:

- [ScreenCast](https://flatpak.github.io/xdg-desktop-portal/docs/doc-org.freedesktop.portal.ScreenCast.html)
- [RemoteDesktop](https://flatpak.github.io/xdg-desktop-portal/docs/doc-org.freedesktop.portal.RemoteDesktop.html)
- [Session](https://flatpak.github.io/xdg-desktop-portal/docs/doc-org.freedesktop.portal.Session.html)

ScreenCast supports consent-based source selection and a PipeWire remote.
For a combined capture/control session, the RemoteDesktop session is used
for device selection, ScreenCast source selection and session start.
RemoteDesktop v2 includes an EIS connection method; this is a version
candidate, not evidence that a connection or device is available. The
protocol also has D-Bus input methods, but cv-play must not silently switch
transports after an EIS connection. Portal versions, advertised capability
bits, actual grants and working stream/device lifecycles are separate.

## Proposed incremental work

1. Build an injectable asynchronous request/session lifecycle with explicit
   start authorization, bounded cancellation, one owner connection, request
   correlation, response validation, close/revocation cleanup and no persisted
   restore token. First use a fake portal on a private session bus.
2. Add capture-only PipeWire negotiation in a disposable compositor session.
   Request one window source only; reject monitor fallback, multiple sources,
   malformed stream metadata and unsupported formats. Track stream identity,
   frame age, dimensions and source loss. Separate screenshot sharing consent
   for the external model from desktop capture consent.
3. Investigate compositor-specific evidence for the selected window, input
   focus/target identity, coordinate mapping, keyboard/pointer device scope
   and topology changes. A portal grant can have desktop-wide input authority
   and does not by itself establish window-restricted dispatch. Without a
   reliable restriction and validation mechanism, keep input disabled.
4. Only after target/stop semantics are qualified, implement separately
   authorized EIS input against a disposable fixture, bounded actions,
   release cleanup, revocation and stop, and exact fixture receipt. Do not
   claim global F12 interception is available on Wayland; qualify an explicit
   compositor-supported emergency stop or an equivalent safe stop mechanism.
5. Exercise the existing deterministic menu and control-memory workflows,
   then interactive desktop qualification on each supported compositor.
   No general Wayland or real commercial-game claim follows from fake tests.

## Acceptance boundaries

No production profile/environment registration until a reviewed backend
satisfies its actual capture and input contract. Capture-only feasibility
can be qualified separately. Revocation, closed sessions, missing identity,
stale frames, changed mappings, unsupported grants and unavailable stops
must fail closed; an admitted event is not verified game delivery.
Actual compositor testing, PipeWire negotiation, focus isolation, EIS and
physical display/DPI qualification remain outstanding.


## Injected capture handshake contract

The experimental `cvplay.wayland_session.negotiate` routine is an internal,
metadata-only test harness. It has no production D-Bus adapter or CLI entry
point. It requires explicit authorization and ScreenCast v3 or newer so
the returned source type can be checked; v6 additionally requires a valid
PipeWire serial. It requests one window, disallows persistence, rejects
monitor/multiple-source fallback, and closes the session even on success.
It does not return handles, node IDs, serial values or restore tokens.

The transport must use a dedicated connection, subscribe before making
requests, authenticate the portal sender/interface and latch session closure
or owner loss. The harness independently compares the predicted request path
with both returned paths and validates the expected session path. Stop and
revocation take priority over simultaneous successful replies. Request/session
close and disconnect run on failure as well as success. Cleanup failure
invalidates the report and leaves the active-session state unknown.

Tests use an injected in-process asynchronous fake, not a private D-Bus
service. Cancellation and timeout bounds assume cooperative transport
awaitables; a future real transport must provide independently bounded
teardown and verify the actual signal-subscription and owner-loss semantics.
The next slice is a private-bus fake portal and real transport qualification.
No capture, input, game-target verification or native backend registration
is provided by this handshake.


## Private-bus transport qualification

The experimental low-level transport accepts a caller-owned dedicated
connected dbus-next bus. There is deliberately no desktop connection factory
or CLI entry point. It pins the portal's unique bus owner, subscribes before
requests, verifies method reply and signal identity, rejects unexpected wire
signatures and latches owner changes or Session.Closed. Only the three
ScreenCast metadata methods and predicted-handle Close calls are supported.
No PipeWire remote or input channel is opened.

Run the transport suite only on a fresh isolated D-Bus session:

```bash
python -m pip install -e '.[dev,wayland-test]'
dbus-run-session -- env CVPLAY_PRIVATE_BUS_TEST=1 python -m pytest -q tests/test_wayland_private_bus.py
```

The fake portal claims the test bus name without replacing an owner and
uses actual D-Bus wire messages, including responses sent before method
returns, a separate forged-signal sender, wrong stream property types,
session closure, owner loss and cancellation. This qualifies protocol
transport behavior against the fake only, not a real compositor, permission
dialog or PipeWire stream. No native Wayland profile is enabled.


## Explicit operator consent check

After private-bus qualification, the next experimental command exposes a
single-window metadata handshake to an operator on a local Wayland desktop.
Install the optional dependency, start from the actual desktop user session,
and use:

```bash
python -m pip install -e '.[wayland-test]'
cv-play wayland-check
cv-play wayland-session-check --authorize --seconds 30
```

The first command is read-only and can activate the desktop portal service.
The second requires explicit authorization and an already-running portal.
Choose a disposable test window in the compositor's permission dialog; do
not select a sensitive window. The application does not open a PipeWire
remote, access frames, grant model access, persist permission or inject input.
It closes the session immediately after validating metadata. The handshake
requires ScreenCast v3+ and advertised window support, verified on the same
pinned bus connection. V6 also requires a PipeWire serial.

The 1–60 second handshake budget excludes bounded connection/capability
checks and cleanup. A refused check exits nonzero; Ctrl-C attempts cleanup
but reports the session state unknown if no closure evidence is available.
A negotiated response confirms the metadata handshake only, not actual
capture, target identity, input permission or safe gameplay. The report
contains no session handles or stream identifiers. Private-bus tests cover
the operator entry point with a fake service; actual compositor consent
remains a separate manual qualification task.


## PipeWire remote descriptor feasibility

The next internal experiment requests OpenPipeWireRemote only after a
successful, validated single-window Start response. It uses a dedicated
FD-negotiating D-Bus connection and a one-shot reply handler, verifying the
pinned owner, reply serial, handle signature, descriptor index and a single
connected Unix stream socket. The handler sets close-on-exec and closes
every received descriptor immediately, including malformed and late replies
during cancellation cleanup. The probe never reads or writes stream bytes,
creates a PipeWire client, or exposes an FD or node identifier to callers.
An unsuccessful handshake or unconfirmed cleanup cannot report successful
descriptor verification.

The existing operator command is unchanged: remote checking is available
only to the experimental injected transport, not from the CLI or dashboard.
The private-bus fake uses socket pairs, not a PipeWire server. Tests cover
valid transfer, missing descriptor, wrong descriptor type, extra descriptors,
invalid handle index and a late descriptor while closing a cancelled
session; peer EOF verifies closure of transferred copies. These are
protocol and ownership checks, not proof of actual portal remote access.
The next slice must use a disposable PipeWire server, establish the
authorized stream identity (prefer the v6 serial over a reusable node ID),
and negotiate bounded frame formats. Actual compositor consent, PipeWire
frame acquisition, target identity, input isolation and stop remain open.


## Native PipeWire registry identity feasibility

The next native helper is an independent, one-shot registry experiment,
not yet wired to the portal's descriptor handler. It accepts an inherited,
already-connected socket and an expected positive node ID and 64-bit object
serial. It uses pw_context_connect_fd (which takes socket ownership) rather
than connecting by remote name. After an initial registry sync, the exact
node must be readable, have the matching serial and a video-source media
class; duplicate, missing, mismatched and removed identities are refused.
No stream is created by the identity probe and no frames are read. A parent
process supplies a wall-clock timeout and reaps a stalled child.

The Linux-only CI test compiles the helper with libpipewire-0.3 and starts a
separate PipeWire daemon in a private runtime directory and a fresh D-Bus
session. A test-only producer registers a raw RGBx video source but does
not send frames. The test discovers its ID and serial through the isolated
daemon's pw-dump output, supplies a connected socket to the helper, exercises
identity mismatch and source removal, and verifies a silent socket cannot
trigger a fallback connection. The native source and helper are not part of
the default Python package or a production command.

See the official [PipeWire core API](https://docs.pipewire.org/group__pw__core.html),
[registry API](https://docs.pipewire.org/group__pw__registry.html), and
[stream API](https://docs.pipewire.org/group__pw__stream.html). The registry
snapshot verifies identity only at its sync boundary; it is not continuous
source identity, portal permission, target-window identity, or a verified
frame. The next step is bounded descriptor handoff to a capture worker,
explicit video format negotiation and frame acquisition, with source loss
and revocation invalidation. Actual compositor and game capture remain
unqualified.


## First synthetic frame feasibility

The isolated native helper's experimental `--frame` mode extends the
registry identity probe on the same core connection. It accepts one fixed
320x240 RGBx format and does not auto-connect. The test discovers the
exact producer and consumer ports on its disposable daemon and explicitly
links them. The helper requires a link from the expected source, refuses
source or link removal and unexpected links, bounds mapped data and chunk
offset/size/stride, ignores empty buffers, and computes a checksum over
the RGB bytes of one frame. It rechecks queued registry events with a core
sync before returning the checksum. The parent bounds execution time.

The test source's opt-in frames mode emits a deterministic pixel pattern;
the expected checksum is computed independently in Python. A second test
removes the source before capture and expects refusal without output. The
existing two registry tests remain. No actual desktop, portal descriptor
handoff, live frame persistence, model endpoint or input is involved.
The fixed format and isolated manually linked graph are experimental
limitations, not a general-purpose capture backend. The checksum is a
fixture assertion, not a freshness or security attestation. Future work
must qualify the portal handoff, buffer formats, continuous identity,
revocation, frame timestamps and the actual compositor.


## Isolated portal-to-frame-worker handoff

The experimental FrameProbeTransport extends the descriptor-only transport
with a narrowly scoped internal frame-check option. It requires a v6
ScreenCast grant for a single window and a valid node ID and serial.
The validated FD is duplicated synchronously while the original is owned
by the D-Bus handler. The worker inherits only that duplicate; the parent
closes its copy immediately after process creation. Late/rejected replies
continue to be consumed and closed. The worker reuses the already-qualified
registry and fixed-format frame checksum helper on the same connection.

The worker executable and environment are supplied by the trusted isolated
test harness, not by portal metadata. The child emits only a short checksum
record, no pixels or other stream information. The handshake deadline,
cancellation and portal revocation stop the child, kill/reap if necessary,
close descriptors and close the portal session. Failure to confirm cleanup
invalidates success evidence. This is a cooperative experimental bound,
not a real-time hard-stop guarantee.

A new private-bus fake portal transfers an actual socket connected to the
disposable PipeWire daemon. Tests explicitly link the synthetic source to
the native consumer and verify the full RGB checksum; cancellation and
Session.Closed while waiting for frames must reap the worker and discard
evidence. A wrong serial must fail. These tests are isolated synthetic
capture, not actual desktop portal consent, and do not enable production
capture, model access, input or Wayland profiles. No helper is exposed by
the operator metadata command. Next: qualify an isolated Wayland compositor,
portal-selected source, supported video formats and actual source loss.


## Headless compositor lifecycle qualification

The next fixture runs a real Weston headless compositor with its software
renderer, private runtime and home directories, no inherited display
descriptor or desktop bus address, and no user configuration. A separate
native Weston shared-memory demo client must acknowledge its XDG surface
configuration, attach a buffer, commit a surface and receive the matching
surface frame callback. A registry sync callback alone does not count.
The fixture then shuts down its compositor and requires the client to exit.
Only fixture-created process groups are cleaned up.

Both Ubuntu CI configurations run the opt-in test:

```bash
CVPLAY_WESTON_TEST=1 python -m pytest -q tests/test_wayland_weston.py
```

Install Weston first. The headless backend is intended for testing; see
[Weston documentation](https://wayland.pages.freedesktop.org/weston/toc/running-weston.html).
This qualifies the compositor/client lifecycle only, not a portal grant,
window identity, captured pixels, a PipeWire stream from a compositor,
physical display behavior, or input. It deliberately does not enable
privileged screencopy or use a compositor capture shortcut.

After this fixture is green, choose a compositor and actual ScreenCast
portal backend supporting single-window consent; verify capability and
denial before attempting an explicitly selected window stream. Do not
substitute monitor capture or claim that a headless Weston fixture alone
provides a suitable portal backend.


## Interactive portal denial and window metadata qualification

Use a disposable actual GNOME Wayland desktop (Mutter and the GNOME portal
backend) as the first interactive candidate; KDE Plasma may be qualified
separately. This is a proposed test environment, not a supported backend
claim. Check installed portal versions and the actual desktop's capability
advertisement; v3+ is required for window source metadata and v6+ requires
serial evidence. The headless Weston fixture does not establish portal
availability. See the [public ScreenCast API](https://flatpak.github.io/xdg-desktop-portal/docs/doc-org.freedesktop.portal.ScreenCast.html).

From an interactive terminal on the intended desktop, open a disposable
non-sensitive native window, then run:

```bash
python -m pip install -e '.[wayland-test]'
python -m cvplay.wayland_qualification --authorize --seconds 60
```

The first explicit prompt initiates a session whose real portal dialog the
operator must deny or cancel. Only a portal response code 1 and confirmed
cleanup permit the second prompt, which initiates a fresh session. Select
only the disposable window. Require one window metadata grant and confirmed
closure. Do not select a monitor, use automatic consent, or bypass a portal
picker. Both sessions use the existing pinned metadata-only handshake; no
FD, frame, model or input channel is opened. The report exports only stage
outcomes and static scope flags. The operator must separately document the
actual desktop, backend/version and dialog behavior; the report cannot
independently identify the compositor, selected window or human decision.
A passing report is metadata-only qualification, not pixel or target proof.

Unit tests exercise the sequencing and conservative evidence checks; the
private D-Bus fake adds a response-code-1 cleanup case. Neither constitutes
actual GNOME or KDE consent evidence.


## Isolated second packed-pixel format qualification

The experimental native helper accepts an explicit `--frame-bgrx` mode
in addition to the existing `--frame` RGBx mode. Each mode advertises and
validates only its chosen format; no implicit negotiation fallback is added.
Both require the same exact node/serial, expected link, mapped single-plane
320x240 buffer and tightly packed positive stride. The helper computes the
checksum in canonical RGB channel order, ignoring the fourth byte.
An independently generated BGRx source fixture and the existing Python RGB
digest oracle test channel normalization on the isolated daemon.
The portal worker still requests RGBx only. No desktop capture, variable
stride, DMA-BUF, input, or production profile is enabled. Actual compositor
consent and pixel acquisition remain unqualified; padded-stride and further
format/size validation can proceed in the isolated fixture in parallel.


## Isolated padded-row qualification

The fixture-only `--frame-padded` mode requests RGBx 320x240 with an exact
1344-byte positive stride (1280 visible bytes plus 64 padding bytes). The
producer fills padding with a nonzero sentinel. The canonical checksum
walks visible pixels row by row and excludes padding and the fourth
channel. The same independently computed RGB oracle must match the tightly
packed modes. A deliberately truncated padded chunk must fail without
checksum evidence. The helper validates the exact negotiated stride,
chunk length, mapped bounds and existing stream identity before reading.
No arbitrary stride, negative stride, dynamic dimensions or production
capture is introduced; the portal worker remains tightly packed RGBx.


## Isolated nonzero chunk offset qualification

The fixture-only `--frame-offset` mode requests tightly packed RGBx
320x240 with an additional 64-byte mapped prefix. It requires the exact
64-byte chunk offset, full frame length, positive expected stride and
remaining mapped capacity before reading. The producer fills the prefix
with a nonzero sentinel; the visible-pixel digest must match the existing
independent Python oracle. Separate fault cases advertise an unexpected
offset or a negative stride without writing outside the allocation. Each
must refuse without checksum output, while the producer remains alive.
The existing modes and portal worker keep their previous contract. No
arbitrary-offset negotiation, desktop capture or input is introduced.


## Bounded three-frame acquisition

The fixture-only `--frames-three` mode collects exactly three RGBx
320x240 checksums on the same core and stream, with a fixed three-entry
array and the existing per-buffer bounds, identity and link checks. No
partial checksums are emitted: the final core sync must complete and no
invalidation may occur before the batch succeeds. The parent still
bounds wall-clock runtime. The original modes and portal worker return
one checksum as before. A changing synthetic source cycles through 16
known pixel patterns; the independent Python oracle checks that exactly
three distinct valid patterns arrive. Skipped producer phases are allowed.
A second fixture emits at most two valid chunks before permanently
truncating subsequent chunks; the entire batch must refuse without output.
This tests bounded acquisition, not frame age, reliable producer sequence,
continuous desktop identity, portal capture or input. Mid-batch source/link
loss and timestamp/freshness qualification remain separate work.


## Mid-batch source and link invalidation

The isolated native test build enables `CVPLAY_TEST_MIDBATCH`, adding
`--frames-three-hold`. The worker accepts one valid buffer, returns it,
then emits a fixed acknowledgement to stderr (no digest or pixels).
It holds further frame admission while the real PipeWire event loop
continues running. Tests wait for that acknowledgement before removing
the exact producer or unlinking the exact ports; the worker must exit
with refusal and empty stdout within the parent deadline, rather than
being killed by the timeout. The link-only case keeps the producer alive.
A separate normal-build test verifies the rendezvous option is rejected
without the compile-time flag. The barrier deliberately cannot complete
a successful batch; normal three-frame and single-frame modes retain
existing behavior. These cases prove mid-batch fail-closed behavior on
source/link loss, not which individual PipeWire invalidation callback
arrived first. Freshness, live compositor capture and input remain separate.


## Isolated timestamp and freshness qualification

The explicit `--frames-fresh` mode negotiates SPA Header metadata and
requires three valid RGBx frames under a shared local CLOCK_MONOTONIC
contract. Each nonempty frame must have a positive nonfuture PTS no more
than two seconds old, zero header flags and strictly increasing sequence
and PTS values. Gaps are allowed; identical pixel contents alone do not
constitute a stale observation. The oldest admitted PTS is checked again
after the final core sync and after teardown before publishing the batch.
The parent still bounds runtime. A synthetic producer supplies monotonic
headers or injects stale, future, repeated sequence, repeated PTS and
corrupt-header cases. Each invalid case must reject the entire batch with
no stdout. The independent Python oracle validates changing pixels for
the positive case. Existing modes and portal worker are unchanged.
This is a fixture clock contract, not evidence that compositor timestamps
use the same timebase or truthfully represent capture time. No production
capture/input is enabled. Actual compositor clock and target qualification
remain operator-dependent.
