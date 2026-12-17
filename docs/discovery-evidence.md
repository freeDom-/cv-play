# Import native discovery evidence

After a bounded native Explore or Learn session completes on Windows or X11,
use its reported session ID and an explicit, stable local game identifier:

```sh
cv-play --profile path/to/existing-profile discovery-import SESSION --game marble-age
```

The importer verifies the existing native profile binding, recorded capability
contract, action pairs, successful recording boundary, geometry and PNG content
hashes. It stores one versioned record in the existing profile database, without
copying images or modifying the recording, control ledger, skills, or champion.
Interrupted or incomplete sessions, preview/play/evaluation traces, corrupted
frames and changes of frame or client size within a session are refused. A
normal bounded session need not finish the game. Existing profiles require no
setup beyond an eligible recording; a repeated import does not add support.

The common observation representation uses a content hash, role and elapsed
recording time for each frame. An initial screenshot, before/after screenshots,
and any recorded passive PNG keyframes are kept in order; a repeated image
keeps its time and position in the window. These are recording-event timestamps,
not hardware capture times. This command does not decode video containers,
capture more frames, send model requests, dispatch input, infer reward, or
promote a strategy. A matching existing control-ledger row can be referenced
but is not a second independent trial.

Limits per import: 256 actions, up to four passive samples per action, 8,192
events, 16 MiB event log and 128 MiB of unique encoded frame data, plus a cap of 128 Mi decoded pixels. The profile
index keeps at most 256 records and 32 MiB of metadata without automatic eviction.
Keep the original recordings: the import stores references, not a standalone
archive. Runtime retrieval and operator retests are separate milestones.
