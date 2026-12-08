# Unified autonomous training (experimental)

Start a fresh local profile:

```bash
cv-play --profile .cv-play/auto-anchors training-create --game anchors --iterations 3 --episodes 2 --autonomous
cv-play --profile .cv-play/auto-anchors training-run JOB_ID --game anchors --limit 3
```

The opt-in job uses persistent visual exploration, candidate skill evidence, bounded hypothesis discovery and controlled trials, the existing independent paired native-reward promotion gate, and post-session weakness analysis. After an iteration without promotion it increases the controlled-trial budget and runs bounded multi-action mechanics discovery, refining the previous scope when available. It also prioritizes controlled trials after incomplete or unchanged sessions, retains refinement lineage across promotions and skips exhausted scopes. The skill catalog is frozen before diagnostics. It records experimental statuses and the next priority in the existing iteration checkpoint. No external model, live input or automatic Python tool approval is enabled. Experimental results remain diagnostic, not native skill qualification or direct candidate generation; the explorer is still responsible for candidate skills.

Each job is limited to 20 iterations, 16 training episodes per iteration, 64 steps per episode, four newly scheduled hypotheses, four/eight controlled trials and (after stagnation) four length-two mechanics hypotheses on two training seeds. Evaluation seeds are pinned. The existing job pause/cancel and explicit interrupted-claim recovery operate at iteration boundaries. A failure during an iteration can leave training evidence, experiments or a promotion already persisted; recovery is not transactional across all components or exact mid-episode continuation. Use a single worker and avoid other profile writes while running a job.

The regression suite exercises a fresh anchor profile, verified improvement and durable restart. It does not establish generalized strategic learning, autonomous real-game training or neural-policy improvement.
