# Accelerated DQN research path

The first training path uses the existing registered neural-chain reference
fixture and verified spawned offline rollout workers. Each group collects
with one frozen policy on the owner process; inference is batched in FP32.
Per-episode exploration RNGs do not depend on worker arrival order. The
owner verifies native recordings before importing them into a bounded replay
buffer and updates the policy between groups. This is not a general vectorized
commercial-game adapter, distributed trainer or native desktop scheduler.

```sh
cv-play --profile NEW_PROFILE accelerated-dqn-train --episodes 16 --workers 2 --batch-size 2 --device cpu
cv-play --profile NEW_GPU_PROFILE accelerated-dqn-train --episodes 16 --workers 2 --batch-size 2 --device cuda --precision fp16
```

CUDA is explicitly admitted through the existing resource estimator;
unavailable devices or requested BF16 support fail without fallback.
FP32 master parameters and targets are retained. FP16 uses CUDA autocast and
dynamic loss scaling; overflow-skipped optimizer steps are counted separately
and do not advance target synchronization. BF16 uses autocast without scaling.
Inference and Bellman loss arithmetic remain FP32. Resource checks are
estimates rather than hard OS/GPU quotas. Timing depends on hardware and
process spawn overhead; no speedup is guaranteed.

Training produces a numeric neural-v1 checkpoint, per-group native returns,
batch metrics and attempted/successful optimizer-step counts. Existing
checkpoint consumers can inspect/evaluate it, but this training command
does not access development or holdout seeds, automatically promote a policy,
or support exact mixed-precision optimizer recovery. CUDA-specific regression
tests run only where actual compatible hardware is present. CPU CI must not
be represented as measured CUDA validation.

Review: missing gradients are errors, never silently counted as FP16
overflow; only actually nonfinite scaled gradients may skip an optimizer
step. Release the frozen collection copy before updating and checksum the
verified imported transition identities. A fully exploratory serial/batched
regression checks arrival-order-independent sampling. General exact replay
across devices, batch scheduling and precision modes is not claimed.
