# Causal context prototype

The separate mixed-action context combines the quantized region-color multiset,
a dominant coarse sampled background color and the latest positive action
family in the current episode. Uniform screens remain distinguishable without
requiring a small foreground anchor. The context is canonical, bounded, and
reconstructed from observations; it excludes coordinates and game labels.
Nonpositive outcomes leave the history feature unchanged. The feature is
session-local and advances only on a verified finite native outcome; it is
not proof of semantic causality. Coarse colors and history may still alias or
fragment states. Future persistence must reconstruct it from each recorded
transition, not trust a submitted context. No new dispatch or ledger changes.
