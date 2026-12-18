# Paired contextual-control sampling

`cvplay.paired_control_sampling` is an opt-in, observation-only producer for
a future supervised scheduler integration. It does not configure a game or
tool, send any input, write recordings or commit trials to the ledger. An
existing authorized scheduler can supply its capture callback and a trusted
snapshot of the broker's idle/stopped state and monotonic input generation.

The caller supplies a verified scope: native backend, local game identifier,
opaque profile and target identities, monotonic configuration revision,
screen geometry, normalized crop, encoder and existing action capabilities.
Use the actual native (pre-resize) crop dimensions from `scope.capture_size`.
The scope revision must invalidate on target, focus, authorization or capture
configuration changes; never reuse an old revision when restoring settings.
Use an already validated exact visual history, not a guessed alias.

For a **passive** window, take a fresh anchor with an idle broker and explicitly
call `passive` with an explicit sham release offset and without any dispatch.
For an **active** window, take a new fresh
anchor before dispatch and only call `active` after the existing broker
returns one verified action release. That receipt must identify the same
scope, exactly the next input generation, authorized action, and actual start
and release times in the same monotonic clock domain as `Observation.captured_at`.
Advance the generation on every dispatch attempt, note idle only after
release, and latch stop; observing unchanged pixels does not prove that no
input was attempted. The sampler does not observe out-of-band operator input,
so a supervised producer must prevent uncontrolled input during the window.

Both windows use absolute elapsed offsets from their own pre-observation
acquisition start, not from release. The passive window waits, polling stop
and scope guards, through a sham release interval comparable to the measured
active release offset (for example
`1000*(active.boundary_at-active.anchor.capture_started_at)`). Both must leave
at least 25 ms to settle before the first sample. A long hold therefore cannot
place the active arm systematically later in a game's animation than the
passive arm.

Native `Observation.captured_at` may be assigned before the grab completes.
The sampler retains actual capture timestamps and the acquisition callback
brackets for the anchor and samples, and requires the entire sample bracket
to fit its slot. Pair matching accounts for both pre-frame and sample timing
uncertainty and also requires matching release-relative acquisition brackets,
so opposite timing shifts cannot compose two tolerances. Timing misses, stale
samples, an input-generation change, a scope
or revision change, lost authorization or stop abort the window instead of
substituting or returning partial evidence. The sampler collects at most eight
observations and retains at most 32 MiB (including the anchor) per window. It
polls the broker while waiting, but cannot interrupt a blocking capture; the
capture backend remains responsible for target, focus and shutdown guards.

`match_windows` compares a separately captured, non-overlapping active and
passive window on the same sampler, exact frame/history and schedule. It does
not infer causality, reward, repeat support or dispatch authority. As a next
step, wire only a fresh opt-in scheduler session to the trusted broker's
release and input-generation receipts, serialize the completed pair through the
existing recording provenance and import path, and pass distinct complete traces
to the contextual ledger. Never turn v1 post-action samples into passive
controls and never commit a cancelled or interrupted trial. The tests use a
deterministic clock and the real observation/action types; live games and native
timing are not qualified here.
