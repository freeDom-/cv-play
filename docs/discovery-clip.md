# Replay an ordered external screenshot or keyframe clip

Export the frames you want to inspect as static PNGs. Put them next to a
manifest and list them in presentation order, not filename order. Frames must
already have the selected discovery index's image dimensions. The tool does not
resize images, extract audio, fetch files, or open general-purpose containers
(such as MP4 or WebM).

```json
{
  "schema_version": 1,
  "source": "video_keyframes",
  "samples": [
    {"file": "start.png", "offset_ms": 0},
    {"file": "menu.png", "offset_ms": 250}
  ]
}
```

Use `"source": "screenshots"` for ordered screenshots. Offsets are optional,
but if supplied they must all be integer milliseconds, strictly increasing
from zero. They are your reported relative offsets, not verified capture or
media timestamps. Without offsets, only the reported order is used.

```sh
python -m cvplay.discovery_clip --profile path/to/existing-profile --session INDEXED_SESSION clip.json
```

The existing indexed session selects the candidate search scope; it doesn't
authenticate the clip's game, window, or capture provenance. All lookups see
one read-only SQLite snapshot. Each frame gets the same context-free exact or
perceptual candidate search as a single-frame query; the report also describes
local color-region changes between adjacent frames. `frame_changed` compares
encoded PNG bytes, so metadata or compression alone can make it true.
`decoded_rgb_changed` compares the full decoded RGB samples at the same
dimensions, not an approximate fingerprint. It is `null` if either PNG uses
more than 8 bits per sample, is translucent, declares PNG transparency, or
has ambiguous framing (including more than 4096 chunks). These limits avoid
losing higher-precision samples or guessing a backdrop and do not change
candidate lookup. This comparison does not apply display color profiles or
infer movement; `moved` remains a local-region heuristic. Repeated frames
remain separate samples. A file sequence can omit frames or contain copies
of the endpoints.
The report describes only the supplied samples in supplied order; a frame
count or increasing offsets cannot attest original order, capture cadence or
what happened between them. The tool never resolves ambiguous candidates by fabricating
action history, aligns no actions, and writes nothing to the discovery or
control ledgers. A candidate is not a verified state, reward, cause, or
permission to dispatch input.

Clip replay requires an OS with safe directory-relative, no-follow file opens
(Linux is supported). The command refuses to read files on platforms without
those primitives, including Windows; ordinary discovery-state queries are
unaffected. Use the actual directory path without any symlinked components.
For example, on macOS a path under a symlinked `/tmp` must use its real location
such as `/private/tmp` instead. Parent traversals (`..`) are also refused.
The manifest and PNGs must be regular files in the same pinned directory.
Limits:
64 frames, 16 KiB manifest, 8 MiB per frame, 32 MiB total encoded frame data and
48 Mi decoded pixels. A failed sample rejects the entire report.

### Decode one short local animated PNG

Instead of a manifest of already-extracted keyframes, pass one animated PNG
with `--apng`:

```sh
python -m cvplay.discovery_clip --profile path/to/existing-profile --session INDEXED_SESSION --apng clip.apng
```

This initial decoder accepts 2–64 frames with an 8-bit, noninterlaced RGB or
RGBA canvas and no separate poster image, palette or compressed metadata.
The composited canvas must stay opaque and match the discovery image size.
RGBA input requires SOURCE blend mode: for alpha-blended animations using
OVER, export the composed frames as static PNGs instead. RGB input cannot
use BACKGROUND disposal, which would require transparent pixels, and neither
color mode accepts PREVIOUS disposal on the first frame. The command decodes
one pass in presentation order, including cropped frames and disposal. Every
frame's zlib stream must contain exactly its scanlines and terminate cleanly.
The 16 MiB container limit, 4,096 chunk limit, and the same
decoded pixel and derived PNG limits as the manifest path apply. It reads a single
pinned regular file using the same POSIX path rules. If the clip is unsupported
or too long, export selected static PNGs and use the manifest instead.

The report labels the source `animated_png` and clock `order_only`. It ignores
frame delays and loops, so it cannot make a capture-rate or action-timing
claim. The container hash identifies the supplied bytes only; per-frame
hashes identify **derived static RGB PNGs**, not original capture artifacts.
Re-encoding can turn a byte-exact static PNG match into a perceptual match.
Candidate lookup and motion reports still use one read-only index snapshot.
Nothing is imported, learned or authorized for play.

### Replay a numbered export from a local video

For a prerecorded MP4 or WebM, extract static PNGs with a trusted, updated
decoder outside cv-play. For example, with FFmpeg you already installed, put
the first 32 pictures from the selected video stream into a new empty directory
that you own:

```sh
clip_frames=$(mktemp -d ./clip-png.XXXXXX) &&
ffmpeg -nostdin -n -xerror -i ./local-clip.mp4 -map 0:V:0 -an -sn -dn \
  -frames:v 32 -fps_mode passthrough -start_number 1 "$clip_frames/frame-%03d.png" &&
python -m cvplay.discovery_clip --profile path/to/existing-profile --session INDEXED_SESSION \
  --numbered-frames "$clip_frames"
```

Only replay a completed export. The directory must contain **only** 1–64
regular static PNGs, named exactly `frame-001.png`, `frame-002.png`, and so on,
without gaps. Do not put the source video, a manifest or other files in it.
The existing per-file, total byte and decoded pixel limits still apply. The
decoder output must match the scoped discovery image dimensions; cv-play does
not resize, crop or correct exported frames. An independently sampled or
compressed video can miss transitions or match only perceptually.

cv-play does not launch the decoder and does not open the video. For
untrusted media, use a separately trusted isolated decoder and give cv-play
only the resulting PNG directory. Numbered replay reads files relative to the
same pinned directory it enumerates, refuses symlinks, parent traversal and
non-regular members, and writes nothing. It also requires directory-descriptor
scanning; Windows cannot run this or the existing clip mode. The report uses
`numbered_png` with `order_only`. Names are sample order, not original video
frame numbers, codec keyframes, frame durations or verified timestamps. Use the existing
manifest path if you need to supply relative offsets or explicitly select
frames from different times.


### Live sampling fixture and clock limits

The isolated Xvfb integration test drives the ordinary authorized, capture-only
Live Preview against one disposable window. The fixture moves the same visible
marker away and back through synchronized draws, not inputs. It waits for the
actual capture at each position. The local three-sample comparison sees both
directions of motion; looking only at the identical first and last screenshots
misses the excursion. The fixture records no delivered key or click. Only the
test samples the unthrottled observations in memory; the normal preview JPEG,
initial recording PNG and session log are unchanged. This is not a new preview
option, live video recorder, or a real-game result.

In this X11 backend, the sample clock is the local monotonic host clock immediately
before the XGetImage request. It orders observations but does not timestamp video
presentation or prove when the movement started. Session-log elapsed values
mark event creation, not the moment pixels were sampled or an input reached a
game. Neither this fixture nor the file-based replay establishes action timing
or causation.

### Local host timing for recorded native exploration

For an already authorized `visual-explore-live` session, add
`--record-host-call-timing` to opt in on Windows or Linux X11, then use
`cv-play --profile PATH temporal-analyze SESSION`. The timing appears only for
completed recorded actions with a fresh exact revalidation, unchanged capture
geometry and coherent, in-budget call intervals. This is separate from preview,
paired control probes, model sessions, and external PNG/APNG replay. It adds no
captures, inputs, files, pixels or network calls and does not change approvals.

The six endpoints are quantized microseconds relative to this scheduler start
(not a wall clock or a timebase shared between recordings). They bracket the
existing pre-dispatch recapture call, the outer dispatch call (including its
backend checks and cleanup), and the associated post-observe call. Use them to
distinguish host-side work and settling/writes from the old JSONL append
`elapsed` fields, not to estimate game-response latency. The bounds do not
attest any clock, OS event time, game delivery, screen presentation or cause of
a visible change. Equal endpoints can reflect clock resolution. The reader
needs an explicit eligible completion: the watchdog status before ordinary
cleanup and external stop state at finalization must not indicate interruption.
Incomplete or interrupted sessions do not expose brackets; older and
non-opt-in recordings have no host-call timing. The normal indexed discovery evidence and
its existing pins are unchanged.

### Optional comparison against selected historical recordings

For a two-frame clip, select one to four indexed recordings from the same
profile/game/capture/capability scope, with the evidence SHA-256 printed
when each recording was indexed. Choose the independently trusted raw
sessions directory explicitly, as for pinned raw route verification.

```sh
python -m cvplay.discovery_clip --profile "$PROFILE" --session "$INDEXED_SESSION" \
  --history-reference "$SOURCE_SESSION:$EVIDENCE_SHA256" \
  --raw-recordings-root "$TRUSTED_SESSIONS_DIRECTORY" clip.json
```

The same options accept exactly two numbered PNGs or a two-frame APNG. The
two supplied observations must have different, unambiguously decoded opaque
RGB pixels. In the same read-only SQLite snapshot as ordinary replay, the
optional comparison verifies each bounded canonical receipt and the profile
binding before opening raw files, then reparses each bound raw recording
through descriptor-pinned opens. It compares all adjacent
frame references, not a subsequence and not a perceptual approximation.
The full decoded RGB bytes must match each supplied frame in order; an APNG
can therefore match despite different PNG compression. Color profiles are
not applied. A conflicting indexed identity in the selected occurrences
keeps the result ambiguous. Unsupported raw observations, changed pins,
different scopes, missing indexed identities and exceeded budgets refuse the
optional replay rather than dropping a reference or returning partial results.

This yields only historical indexed candidates conditional on the selected
recordings. Other recordings, unseen histories, and visually indistinguishable
contexts may exist. It does not infer a key, align an action, establish original
order or capture freshness, prove a recorder or raw-directory origin, verify
unobserved frames, or authorize input. Identical supplied pairs are refused.
An identical copy, omitted observations, or reordering that happens to match a
different valid sequence cannot be detected from those pixels alone. Raw
verification uses the same aggregate limits as pinned raw route verification:
64 MiB bytes, 48 Mi pixels, 8,192 events and 4,096 frame references. The result
limit is 64 distinct indexed identities. There are no writes or changes to
ordinary per-frame candidate output.

### Measure what the ordered frames add over the final screenshot

Add `--compare-screenshot-baseline` to the same pinned-history command.
It accepts 2–8 ordered frames from any of the three clip input modes. Frames
must be unambiguously opaque RGB and at least two must differ in decoded
pixels. The first and last can be identical. This can reveal a transient
change an endpoint-only screenshot misses, like the away-and-back marker
in the capture-only fixture described above. The test for this option
uses separately constructed owned recordings, not a live preview export.

Both arms examine the **same** selected pinned and reverified recordings
within the **same** snapshot and read budgets, without matching across
recording boundaries:

- The ordered arm, `historical_candidates`, returns the indexed identity
  at the end of each exact full contiguous decoded-RGB window.
- Its `screenshot_baseline` returns the indexed identities with exact
  decoded-RGB equality to the final supplied screenshot alone, regardless
  of preceding frames. This is not the ordinary profile-wide perceptual
  candidate lookup.

Both deduplicate by indexed PNG digest and action-context key. The ordered
candidate set is a subset of the endpoint set: it can reduce ambiguity,
leave it unresolved, or eliminate all matches. In the owned regression,
an A→B→A clip yields one ordered identity versus three endpoint identities
(origin plus two action contexts); another selected reference that shows
the same A→B→A under a different context makes the ordered result ambiguous.
The 64-identity limit applies to either arm; if either exceeds it or has
an unverifiable match, the whole comparison is refused.

The result is conditional on the supplied frames and references. In the
recordings, adjacency means consecutive indexed frame references, not
consecutive frames from a capture device. Offsets and optional recorded
host-call brackets do not participate. For eligible native Explore
recordings, review those brackets separately with `temporal-analyze`;
they cannot align the supplied clip or establish actual delivery.
No action, effect, freshness, game result, reward, or permission to play
is established by the comparison. Omit the new flag to keep the existing
two-different-frame historical report unchanged.
