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
No dashboard, HTTP, or live worker is wired to it yet. The future job adapter
owns start/stop handling and scope construction, reserves budgets before work,
and saves progress only after recording evidence checks. This interface is not
a job lease, a dispatcher, or native qualification.
