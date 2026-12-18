# Replay an ordered external screenshot or keyframe clip

Export the frames you want to inspect as static PNGs. Put them next to a
manifest and list them in presentation order, not filename order. Frames must
already have the selected discovery index's image dimensions. The tool does not
resize images, open video containers, extract audio, or fetch files.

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
