# Palette representation comparison

A global RGB-channel ordering canonicalizes a 24x24 model input by channel
brightness and a lexicographic spatial tie-break. Entire channels are reordered:
spatial structure is preserved. The same canonicalization applies during
learning and frozen inference. This is invariant to global RGB permutations,
not arbitrary recoloring, changing lighting, or semantic object identities.
Channel rank can change discontinuously between observations.

Compare canonical input, transposition augmentation and ordinary input with
identical initial weights, native replay, sample indices and optimizer counts.
Only model inputs change. The heldout cyclic permutation is not an individual
training augmentation. The seeded random action/outcome trace must remain
unchanged across renderers; canonical greedy action/outcome traces must also
match for the global cycle. Return and terminal success remain separate
measurements: invariant failure is still failure.

```sh
cv-play --profile NEW_PROFILE palette-learning-train --game stages --episodes 8 --steps 16 --updates 32 --seeds 7 8 9
cv-play --profile NEW_PROFILE palette-learning-evaluate ARTIFACT_ID --authorize
```

All training and development repetitions reconstruct before holdout.
The experiment reports every seed, renderer and observed native outcome.
Representation mode is pinned in the experiment artifact, not a legacy
neural checkpoint format. No native input, automatic promotion or arbitrary
palette generalization claim.

Review: channel brightness ordering accumulates in float64, with a spatial
lexicographic tie-break. Canonicalized training pairs are counted separately
from RGB permutation augmentations. Direct frozen-logit tests cover all six
permutations and check unchanged weights and inputs.
