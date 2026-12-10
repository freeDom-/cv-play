# Foreground-relative visual representation

An opt-in CPU experiment compares the existing convolutional DQN on raw
RGB, global channel canonicalization, and three foreground-relative
maps: contrast to a border-median background estimate, local color
edges, and Manhattan distance to the contrast-weighted foreground
centroid. The maps preserve spatial relationships and exact global RGB
channel permutations, not arbitrary recoloring or semantic object
identity. A border can contain foreground, multiple objects can share
one centroid, and color may be an essential cue. Native PNGs, rewards,
action keys and evidence remain unchanged.

All learned arms start with identical numeric weights and receive the
same verified random native replay and sampled minibatches. Separate untrained
controls for every representation distinguish input-dependent initial behavior
from learning. Training-only
diagnostics count distinct encoded states, raw PNG aliases, additional aliases between distinct resized RGB tensors, distinct
state-actions and conflicting observed reward/terminal or successor
outcomes. Conflicts can also reflect partial observability, stochastic
dynamics, or resizing; they are not hidden-state labels. Frozen evaluation
reconstructs every repetition before authorized holdout, checks native
random trace agreement and exact palette-cycle invariance, and reports
initial-frame overlap. No selection, promotion or transfer claim.

```python
from cvplay.relative_learning import train,evaluate,summary
result=train("new-relative-profile",game="stages",seeds=(7,8))
print(summary(evaluate("new-relative-profile",result["artifact"],authorize=True)))
```
