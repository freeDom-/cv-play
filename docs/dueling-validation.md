# Multi-seed dueling validation

The predeclared plain, Double and dueling DQN arms share recorded native
experience, one-step windows, minibatch indices, optimizer steps and seed
per repetition. Plain and Double begin at exactly equal weights. Dueling
uses a different head and parameter count; the Double comparator isolates
the incremental dueling architecture/initialization effect, not equal FLOPs.
Untrained and seeded random controls remain visible. Distinct public
collection/development/holdout seed ranges are reserved across repetitions.

```sh
cv-play --profile NEW_PROFILE dueling-validation-train --games stages platformer --episodes 8 --steps 16 --updates 32 --seeds 7 8 9
cv-play --profile NEW_PROFILE dueling-validation-evaluate ARTIFACT_ID --authorize
```

All games and repetitions reconstruct before holdout. Report every seed,
paired reward differences versus plain, Double and random, positive terminal
counts, sample budgets, parameter counts and initial-frame overlaps.
Standard errors describe variation across repetitions, not independent
episodes or statistically established generalization. No holdout selection,
automatic promotion or new action/reward authority. The experiment is CPU
only, bounded by the existing reference replay/artifact limits.

Review: verify identical initial encoder parameters across all neural arms,
record initial and final policy digests, and retain paired positive-terminal
count differences alongside reward differences. Different dueling head
initialization remains part of the treatment.
