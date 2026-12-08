# Development status — after PR #3

Baseline: PR #3 merged into `main` at `4d929d8eeaea2d4d05040e4ad6d9d10b39b0afae`. The original PR #3 CI passed all five jobs including Docker isolation. The merged push CI was in progress at the initial check. Baseline local suite: 53 passed, two Docker tests skipped (no local daemon).

## Milestones

- M1 and M2 merged: persistent visual learning, controlled experiments, two synthetic reference environments, declarative champion evaluation, recording and recovery of experiment trials.
- M3 in progress: staged generated Python, immutable tool registry, explicit fixture approval, local Docker isolation, approval generations and policy pinning. This increment adds bounded development-only repair, nonoverlapping holdout validation, persistent workflow audit and paired reference benchmarks against a frozen declarative champion. Neither the repair workflow nor benchmarks approve or promote a tool.
- M4–M6 planned: automated learning management, practical gameplay/UI and advanced learning.

## This increment

- The model sees only development feedback, source and one failing development screenshot at a time; the final holdout is used once per workflow. Development outcomes cannot authorize execution. Repeated source, budget exhaustion and unclassified execution errors stop refinement; classified candidate errors are repairable after clean container exit and cleanup.
- Reference benchmarks require pinned approvals and complete native action rewards, with four paired seed runs, score, terminal counts and session references. No learning writes, model requests or promotion.
- Original PR #4 CI passed all five jobs, including the three real Docker integration tests. After review: 67 local tests passed, three real Docker tests skipped without a daemon. The revised Docker integration test starts from an actual syntax error and uses a deterministic mocked repair endpoint; updated CI remains to be verified. No paid API is required.

## PR #4 review fixes

- Classify repairable candidate errors only after successful container exit and confirmed cleanup. Pin v3 runtime policy, invalidate older approvals, preserve history, and test fail-closed cleanup.
- Alternate benchmark arm order; report per-seed deltas and a conservative reference gate separately from the existing score-only improvement metric. No automatic promotion.
- Reject audit events and state changes after workflow completion; persist the goal for reproducibility. Five additional local regression tests cover these changes.

## Remaining priorities

1. M3: richer versioned keyboard/mouse actions, interactive Windows validation, stronger isolation and external cleanup. Richer diagnostics, composable tools and automated promotion remain open. No live generated Python tools.
2. M4: model-driven experiments, automatic reward discovery and validation, curricula, durable resumable training jobs, rollback and global artifact quotas.
3. M5: endpoint capability negotiation, UI, hierarchical planning and independent real-game benchmarks.
4. M6: validated simulation, RL, imitation/self-play, transfer learning, reactive inference and isolated workers.

Both fixtures are small and deterministic. Different image hashes or seeds do not demonstrate statistically independent game behavior. The application remains an experimental CLI, not a universal game-playing system.
