# Paired external-game comparison

This independent educational-game benchmark runs the pinned Gymnasium/pygame
adapters, not the synthetic six-genre suite. The policies observe rendered
RGB frames and authorized key actions; native outcomes supply reward.
Numerical environment state and game-specific rules are not exposed.

```bash
python -m pip install -e ".[external]"
cv-play --profile external-ablation external-compare-train --game external-frozen-lake --episodes 8 --steps 32 --authorize
cv-play --profile external-ablation external-compare-evaluate ARTIFACT_ID --authorize
```

Use a new artifact directory for each experiment. Supported games are
FrozenLake, Taxi and MountainCar. Both learned arms use first-visit discounted
native returns from completed episodes only. They differ solely in their
visual state key: exact PNG digest versus the existing quantized visual
fingerprint. A seeded random policy supplies a separate evaluation baseline.
Training and evaluation budgets and seeds are matched across arms, although
terminal episodes can end early. Training/development is reconstructed and
compared with the frozen artifact before holdout runs. All arms are declared
in advance; there is no holdout-based winner selection.

Report per-game return, native terminal rate, positive-return terminal rate,
steps, state-action coverage and completed training episodes. A time-budget
end is not a native terminal. A positive-return terminal is not a universal
success metric (MountainCar has negative per-step rewards). Do not combine
returns across games or infer learning success from completion of CI.
Initial-frame overlap is reported, not suppressed: FrozenLake has an
identical start across many seeds. This diagnostic is not full-trajectory
data independence. The experiments use public educational environments, not
unseen commercial games, native desktop hardware or operator demonstration
training. No policy is promoted or transferred to live control.

Review hardening: incomplete nonterminal training budgets are rejected, frozen value tables are checked for mutation during evaluation, and training reports distinguish observed exact state-action identities from represented identities. Coarse aliases are descriptive, not proof of semantic equivalence.
