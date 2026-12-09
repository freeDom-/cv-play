# Fresh bounded learning search

The fixed development-only grid compares credit-v1, TD and empirical planning
with step sizes .1/.3, and optionally the original actor/DQN, equal-capacity
temporal control, temporal DQN and PPO with selected learning-rate variants.
Each configuration has the same maximum episodes/actions and fresh public
seed sets: four seeds per split per repetition, one or two repetitions.
Compute differs across algorithms; report actual training and development
actions and neural optimizer steps. There is no holdout-based tuning.

```sh
cv-play --profile NEW_PROFILE learning-search-train --games board platformer management racing rpg strategy --episodes 4 --steps 24 --neural
cv-play --profile NEW_PROFILE learning-search-evaluate ARTIFACT_ID
cv-play --profile NEW_EXTERNAL_PROFILE learning-search-train --games external-frozen-lake external-taxi external-mountain-car --episodes 8 --steps 64 --external --authorize-external --neural
cv-play --profile NEW_EXTERNAL_PROFILE learning-search-evaluate ARTIFACT_ID --authorize-external
```

External mode requires the pinned external extra; neural mode also needs
the neural extra. Search runs on CPU and requires a separate artifact
directory. All candidate evidence, exact policy digests and development
comparisons must reproduce before any holdout access. The public reference
suite retains the existing positive-terminal/native-return gate and initial
frame overlap checks across all inspected candidates. Actual external games
select by development native mean return and terminal rate; report holdout
returns and overlap without assigning the reference qualification metric.
Negative returns can be normal; do not aggregate scores across games.
Shared initial frames, public seed selection and limited budgets prevent
strong generalization claims. This is bounded grid search, not adaptive
Bayesian optimization, recurrent learning or actual desktop qualification.
The 2 MiB artifact limit and per-candidate replay byte limits fail closed.

Review: verify paired training initial frames as well as paired evaluation
baselines. Incomplete native collection/evaluation evidence disqualifies a
configuration from selection instead of rewarding abstention. Report the
actual absence of holdout if no complete supported candidate exists. Include
reconstruction cost separately from the original search and heldout actions,
and report both development and holdout initial-frame overlap. Pin CPU
platform/machine and retain all rejected or negative candidate results.
