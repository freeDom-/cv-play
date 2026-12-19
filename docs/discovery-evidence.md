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

## Find indexed visual states

```sh
cv-play --profile path/to/existing-profile discovery-state-index SESSION
cv-play --profile path/to/existing-profile discovery-state-query SESSION frame.png
```

The index revalidates the original recording and binds its entries to the
imported game, capture geometry, capabilities and encoder version. Use an
already indexed session to select the scope for a query. An exact image match
has priority. Otherwise four perceptual hash bands select bounded candidates;
coarse RGB layout verifies the retrieved candidates. When multiple candidates
fit or a candidate bucket exceeds the work budget, no match is returned.
Identical screenshots with different recent visual/action histories are
ambiguous unless the caller supplies the corresponding context via
`--context`. Contexts encode up to two previous observations and actions; they
are not proof of game state. Entries are descriptive only and never authorize
input. The index stops at 100,000 entries instead of silently evicting data.

`python scripts/benchmark_discovery_states.py` measures reproducible SQL-only
lookups at 1k, 10k and 100k synthetic entries, with persistent and fresh SQLite
connections. Fresh connections can still benefit from OS caches. Python
allocation peaks exclude SQLite native memory; disk size and build time are
reported separately. This does not measure screen recognition accuracy, capture
or dispatch latency, or production capacity.

One local synthetic baseline (Linux, AMD EPYC 9V45, Python 3.12.16,
SQLite 3.55.0; 128 exact and 128 near queries per size):

| Entries | Warm exact p95 | Warm near p95 | Fresh connection near p95 | Index size | Python lookup peak |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1,000 | 0.017 ms | 0.039 ms | 0.118 ms | 1.13 MiB | 23.1 KiB |
| 10,000 | 0.009 ms | 0.079 ms | 0.128 ms | 10.95 MiB | 23.2 KiB |
| 100,000 | 0.011 ms | 0.089 ms | 0.233 ms | 109.41 MiB | 28.2 KiB |

Random synthetic signatures do not model visually repetitive menus. The
candidate budget is tested separately with deliberately colliding signatures.

### Optional file-backed benchmark

From an installed Linux checkout, run:

```sh
python scripts/benchmark_discovery_lookup_files.py --entries 1000 10000 100000 \
  --scratch /path/to/disposable-disk
```

This optional benchmark creates and cleans up its own temporary directory. It
runs the real recording serializer, importer, state index and query entry
points on rendered 160×90 fixture screens, not directly seeded index rows.
Plan for roughly 600 MiB of working disk and a few minutes at 100k on the
reference host; default sizes are 1k and 10k. The population has a time budget,
so a slower host can report fewer accepted rows. It is not a CI timing gate
and does not read an operator profile, capture the desktop, send inputs,
validate game states, or measure cross-machine latency.

The workload verifies exact hits, one deliberately distinct perceptual hit,
a known image in a different scope returning unknown, identical PNGs with two
histories returning ambiguous (with the explicit context selecting the stored
entry), and a repetitive menu's near query declining to match. It reports
per-case p95 rather than conflating results or calling the menu fallback a
recognition success. A reference run's near menu returned `candidate_budget`
at all sizes. Inspect the processor, selectors and individual statuses in the
JSON; resource observations are not acceptance thresholds.

Example on Linux, Xeon Platinum 8573C, Python 3.12.16, SQLite 3.55.0,
Pillow 12.3.0 (maximum of the separate cases' p95, milliseconds):

| Physical entries | PNG decode + pinned SQL snapshot | Public warm-file API, short / long selector | Fresh CLI incl. startup, files possibly cached | Verified-cold file API | SQLite file |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1,000 | 0.44 | 1.48 / 2.99 | 325.51 | not measured | 1.73 MiB |
| 10,000 | 0.50 | 1.17 / 5.54 | 485.14 | 29.64 | 16.93 MiB |
| 100,000 | 0.54 | 1.33 / 3.00 | 285.37 | 42.41 | 169.14 MiB |

Warm results used 80 samples per case and selector. Snapshot timing prevalidates
the scope once; the public API reopens SQLite and revalidates the 570-byte
short selector or an approximately 221 kB long selector (172 kB at 1k) on
each query, then decodes supplied PNG bytes. Fresh CLI includes the interpreter,
argument parsing and file read. The fresh sample counts were 20 at 1k and 8
at 10k and 100k; with 8 samples the reported p95 is the maximum. These noisy
shared-host observations do not show that 100k is faster than 10k.

The cold column is a separate Linux reference probe, not the script's fresh
CLI mode: it used per-file `POSIX_FADV_DONTNEED` limited to the disposable
fixture DB and query PNG, verified zero resident file pages with `mincore`
before each call, and measured the PNG file read plus public query (without
process startup). No WAL contents were present. There were 10 trials per
case and selector for four representative cases at each size. It does not
verify the underlying storage/controller caches. At 10k and 100k, current
process RSS high-water marks were about 24–25 MiB for in-process queries;
eight separately sampled fresh CLI processes reached about 33.4 MiB.

One foreign-scope state was included at each size. At 100k, 83 real imports
used 16.45 MiB of canonical evidence; the largest import was about 216 KiB.
The importer limits are 256 imports, 32 MiB total canonical evidence and
1 MiB per import. These are separate from the 100k derived-state cap and
the database's on-disk size. The synthetic profile's files occupied
581 MiB of allocated space including recordings, and the builder reached
about 186 MiB RSS. A 100,001st state was rejected on a copy without changing
existing index rows or receipts. This does not establish that larger, higher
resolution, longer or real-game profiles will fit: frame decode and per-
recording bounds, candidate collisions and the evidence budget still apply.

## Suggest a route across observed screens

```sh
cv-play --profile path/to/existing-profile discovery-route \
  --sessions SESSION_A SESSION_B \
  --start START_SHA256:START_CONTEXT --goal GOAL_SHA256:GOAL_CONTEXT
```

Take the digest and context from the state query. The route builds a bounded,
read-only graph from up to 16 explicitly selected indexed sessions in one
scope. An edge needs matching before/action/outcome observations from at
least two distinct imports. A conflicting outcome excludes the action from
the route, and unchanged screens never become progress. The shortest
supported route is a candidate, not confirmation of success or permission to
send input. Each proposed step identifies the expected next state and the
supporting session IDs. New screens, conflicting modal paths and exhausted
budgets return no route. Re-running after a restart uses the same stored
evidence. Live guarded execution and active discovery of unseen menus are
not enabled by this command.
