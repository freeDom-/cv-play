# Visual robustness experiment

An opt-in CPU experiment compares the existing visual DQN architecture with
and without input augmentation on identical verified native training rows,
initial weights, sampled minibatches and update counts. The six fixed
training views are identity, brightness reduction/increase, a two-pixel
translation, a modest shrink with padding, and red/green channel swap.
Both endpoints of a sampled transition use the same view. Original
recordings remain unchanged; no transformed observation is stored as
native evidence. Color transformations can remove or reverse a genuine
game cue: invariance is a hypothesis, not a semantic guarantee.

The artifact pins runtime, scope, training trajectory digests, frozen
weight digests and identity development results. Explicit holdout
authorization reconstructs the complete experiment before evaluating the
original, palette-cycle and inset renderers on fresh public seeds. Random
action/native outcome traces must agree across renderers. Report raw
returns, positive terminals, action counts, complete greedy native action/outcome trace agreement with
the identity renderer, and frame overlap separately. Trace agreement is
not a calibrated measure of semantic consistency.
No selection, promotion, cross-game claim, GPU speed or hard resource
quota. Training on shared random replay isolates input augmentation;
it does not compare active collectors. Same-runtime CPU reconstruction
is required. Source data is reconstructed, not retained as a checkpoint.

```python
from cvplay.visual_robustness import train, evaluate
trained = train("new-robustness-profile", game="stages")
report = evaluate("new-robustness-profile", trained["artifact"], authorize=True)
print({v:r["summary"] for v,r in report["results"].items()})
```

Requires the optional neural dependency. Public seed separation does not
establish independent mechanics. Holdout renderers differ from the exact
training transformations but are related visual perturbations.
