# Durable discovery checkpoints

`cvplay.discovery_checkpoints.DiscoveryCheckpoints(Profile(root))` is the
profile-local persistence interface for discovery-job summaries. The existing
dashboard `JobQueue` stays in memory and controls only active workers. A saved
`open` checkpoint may have no live worker, and reading any checkpoint never
starts one.

- Create a checkpoint with an explicit training, evaluation, or model-free
  play mode, an exact SHA-256 scope identifier, and immutable ceilings for
  actions, model calls, wall milliseconds, and retries.
- Reserve a bounded allowance **before** starting work. Reservations are
  conservative: interrupted work is not refunded, and reopening the profile
  cannot reset spent/committed allowances. The orchestrator still must enforce
  actual action counts and deadlines during execution.
- Checkpoint discovered/verified/unknown screen and control counts and bounded
  session IDs for evidence that the caller has independently verified.
  Discovered/verified counts are cumulative; unknown counts describe the
  current frontier. Repeated evidence references do not duplicate entries.
- Use the expected revision on each write. On a conflict, read the current
  checkpoint and reconcile; never blindly repeat a side effect.
- A paused or interrupted checkpoint can be inspected with matching mode and
  scope. Neither the checkpoint nor any stored ID restores authority to take
  screenshots, send input, or call a model. Obtain fresh authorization and
  revalidate the target through the existing broker before starting a new
  worker. A terminal checkpoint is not resumable.

The SQLite table is created on first write and capped at 256 jobs with 128
evidence references per job and no silent eviction. It stores metadata only,
not recordings, native handles, consent tokens, API keys, or network endpoints.
### Live Play: supervised exploration

Select a native profile and **Supervised visual exploration**. In the
**Discovery checkpoint** selector choose **Start a bounded checkpoint** and a
limit of 1–8 sessions. Then press the existing **Start authorized exploration**
button. Each press starts a single bounded session and reserves up to 32 actions
and the selected exploration duration; a stopped or failed session still
consumes its reservation. Stop is no longer accepted once native work has
returned and the checkpoint is being finalized. The checkpoint ID appears in
the status and job report. After a restart, find it under **Resume a checkpoint**, inspect it, and
start again with the same profile, exact window identity, duration, crop,
and exploration settings. There is no automatic capture, action, replay, game
reset, or restore of permissions on load or service restart. The separate
control-observation opt-in is not restored by a checkpoint.

Only completed native exploration reports with paired actions add recording
references. Final progress, evidence, and terminal status are saved atomically.
The observed-state and control counts are the maximum from a single
completed session, not a cross-session deduplication or proof of a discovered
menu or control. Checkpoints do not restore policy or game state or infer that
the current physical geometry is unchanged. The native runner independently
enforces capture and input checks on every session.

The existing authenticated local API accepts an optional
`discovery_checkpoint` on `POST /api/v1/live/start` for native `explore` only:
`{"slices": 3}` starts one session on a new checkpoint, and
`{"job": "<id>", "revision": 2}` starts one session on an existing checkpoint.
Both require the ordinary fresh `authorize: true` and window validation.
List saved checkpoints for the profile via
`GET /api/v1/profiles/<profile-id>/discovery-checkpoints` and inspect a snapshot
via the same path with `/<id>` appended. A stale revision
returns 409. This is not a job lease, a dispatcher, or native qualification.

### Isolated X11 acceptance fixture

With `xvfb`, `xauth` and `python -m pip install -e '.[dev,x11]'`, run the
existing disposable movement window through the production Live Play API:

```sh
xvfb-run -a -s '-screen 0 1024x768x24 -nolisten tcp' \
  env -u WAYLAND_DISPLAY XDG_SESSION_TYPE=x11 CVPLAY_X11_TEST=1 \
  python -m pytest -q -s tests/test_native_control_x11.py::test_discovery_checkpoint_paired_movement_fixture
```

The test runs the same three arms twice: once by reopening the Application
and JobQueue in one process, and once by cleanly exiting and relaunching
cv-play's CLI dashboard in a different OS process. In both, the X11 fixture
window stays alive, the old dashboard token is rejected, and resume requires
fresh input authorization, matching capture scope, and a current checkpoint
revision. Inspecting saved state or sending a denied resume does not start a
worker. A separate profile supplies the scratch arm.

Each run uses the same window and reset fixture state, stops at four actions,
and imports and indexes the three distinct recordings. Fixture-side event and
position checks are separate from trace lineage. The printed fixture report
labels the restart mode and measures actions, exact frame/key repeats, repeats
of first-arm probes, model requests and wall time. Identical costs are valid in
this one-control scenario. These checks do not simulate an abrupt crash or a
game restart, qualify an independent game, or show that resume generally saves
probes. Do not submit the report to the operator-only Roguelike collector.
