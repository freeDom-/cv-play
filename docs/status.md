# Development status — after PR #1

Baseline: PR #1 merged into `main` at `a0e4e084832563c794a8cb8bc6162185ae9d4d87`; its push CI succeeded. The baseline regression suite has 21 tests. The project is still an experimental CLI vertical slice, not a universal game-playing system.

## Next milestone: controlled discovery

- Persistent, declarative experiments: explicit visual precondition, allowed key, prediction, seed range and trial count; repeated single-action trials use resettable environments. Identical specifications are deduplicated. Each committed trial is a checkpoint, with a session recording and supported/contradicted/inconclusive verdict.
- Proposal generation from native candidate skills; experiments are separate from training evidence and never promote a champion. Visual change is not proof of game progress or causality. No model or generated code executes during a trial.
- Atomic trial claims, manual recovery of abandoned claims and profile/environment binding. Recovery may rerun an uncommitted trial; it requires confirmation that the old worker has stopped. A recording from an interrupted trial can remain on disk.
- A second independent reference fixture, GatePuzzle, has four hidden controls and a visual cue away from the image center. The same generic grid-based exploration policy handles both fixtures. Local evaluation: stages 3/3, gates 4/4; all four gate starting states also passed frozen-policy playback with zero model calls. This is limited synthetic generalization, not commercial-game validation.
- Local regression suite after PR review: 35 passed. Initial PR #2 CI passed; review changes require a fresh CI run. Native Windows and real endpoint behavior remain unverified.

## PR #2 review fixes

- Cover all four gate starting states in the promotion benchmark; share reserved seeds between training and experiments. These are synthetic fixtures, not independent unseen-game validation.
- Deliver direct native action-outcome feedback to the offline policy, including final actions, instead of matching historical frame hashes.
- Avoid assigning unused profiles for rejected commands, resolve default-profile path aliases, reject unauthorized queued keys, and bound experiment JSON reads.
- Exercise simultaneous trial claims using separate database connections.

## Remaining priorities

1. P1: native Windows capture/input validation, mouse and controller primitives, reliable cancellation and streaming.
2. P4: OS-enforced sandbox with independently tested isolation, capability-scoped tool registry and generated Python lifecycle. No unrestricted code execution is enabled.
3. P3: model-driven hypothesis scheduling, validated visual reward discovery, curricula, live experiment support only with safe reset or supervised state preparation.
4. P6: full training-job checkpoints, profile rollback, stronger held-out benchmarks and global artifact quotas.
5. P2/P5/P11: endpoint capability negotiation, hierarchical gameplay, local web UI and monitoring.
6. P7–P10: simulation, learning algorithms, real-time execution, transfer learning and isolated workers.
