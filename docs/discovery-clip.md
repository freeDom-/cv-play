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
local color-region changes between adjacent frames. Repeated frames remain
separate samples. The tool never resolves ambiguous candidates by fabricating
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
