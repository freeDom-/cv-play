# Strategic exploration and longer native credit

Four matched DQN arms compare uniform versus frontier-directed epsilon
exploration and one-step versus five-step native return windows. A frontier
explorer prefers unvisited state/actions, then bounded routes through
observed nonterminal visual transitions with at least two observations
from at least two recorded episodes and at least 75% empirical modal frequency. Search is bounded to three
edges and 64 visited nodes; coarse visual aliases can be wrong. Exploration
never produces reward, nor changes the greedy frozen evaluation policy.

All arms share network initialization, episode seeds, maximum action limits,
optimizer counts, and independent action/sample RNG budgets. Actual
trajectories and replay lengths may differ; native window steps and coverage
are reported separately. Native terminals suppress bootstrap, step-limit
truncations do not, and windows never cross recording boundaries.

```sh
cv-play --profile NEW_PROFILE strategic-learning-train --game gates --episodes 8 --steps 24 --updates 2
cv-play --profile NEW_PROFILE strategic-learning-evaluate ARTIFACT_ID --authorize
```

All training and development evidence reconstructs before holdout. Compare
all four frozen arms with the initial and random controls, not a
holdout-selected winner. This is a bounded empirical search on known
registered offline fixtures, not a proof of strategic understanding or
native game mastery.

Review: include per-outcome contributing-episode counts in graph digests,
prefer less locally repeated routes on ties, record trajectory digests, and
verify the total sampled-window budget. A repeated loop in one episode
cannot establish route support. Existing guided and uniform exploration
choices retain the original behavior.
