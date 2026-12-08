# Development status — after PR #2

Baseline: PR #2 merged into `main` at `ea807c000af38041b47175d6a8a21d5a63946a58`; push CI succeeded. All 35 baseline tests passed locally. The two synthetic environments support persistent discovery, declarative skills, champion evaluation, controlled trial recovery, and direct native action-outcome feedback. The project is still an experimental CLI, not a universal gaming agent.

## M3 — executable intelligence (first increment)

- Stage Python source manually or through a configured multimodal model; immutable content-addressed tool versions are inspectable.
- Independently authored screenshot fixtures, persisted validation reports, explicit approval of the latest successful validation for an exact local image, revocation, and integrity checks.
- Experimental Linux/WSL Docker isolation with no native fallback, restricted container resources and capabilities, bounded screenshot input/output, explicit cleanup and verified action proposals. The trusted host daemon and image remain part of the trust boundary.
- Approved screenshot-to-key tools can be invoked offline or selected in a reference-game episode through the existing action broker; tool calls are recorded separately from LLM calls. No live Windows execution or automatic tool promotion.
- Local regression suite: 46 passed, 2 real Docker tests skipped because Docker is unavailable locally. Linux CI adds real isolation and approved-tool playback checks. This is not a completed security audit or commercial-game validation.

## Remaining priorities

1. Finish M3: validate real Docker CI, stronger isolation and cleanup, extend keyboard/mouse actions, independent native Windows validation.
2. P3/P4: model-driven experiment scheduling, automated tool repair, composable skills, visual reward discovery, curricula, and safe live experiments.
3. P6: full training-job checkpoints, profile rollback, stronger held-out benchmarks and global artifact quotas.
4. P2/P5/P11: endpoint capability negotiation, hierarchical gameplay, local web UI and monitoring.
5. P7–P10: simulation, learning algorithms, real-time execution, transfer learning and isolated workers.
