# Multi-source visual encoder

Two registered source games contribute exactly eight examples per optimizer
step each. The shared convolutional encoder learns reward-blind contrastive,
action-conditioned low-resolution next-frame prediction and inverse-action
objectives. Auxiliary heads are game-local and discarded; no cross-game
interpretation of key labels. The reserved target is never instantiated
or used to select a source configuration. Only numeric encoder parameters
and a versioned digest can be transferred. Raw RGB and foreground-relative
inputs are explicit choices; default raw RGB is not selected by holdout.

Verified source training and source development recordings have disjoint
seed ranges. Development probes compare frozen pretrained and initial
embedding variance, augmentation and temporal cosine similarity, and
distinct resized-input similarity on bounded source-only inputs. These are
representation diagnostics, not native playing strength. Distinct resized inputs need not represent unrelated semantic states. Reconstruction
validates all source evidence and the numeric encoder before reuse.

```python
from cvplay.multisource_encoder import train,rebuild,summary
report=train("new-source-bank",sources=("stages","gates"),target="platformer")
stored,encoder=rebuild("new-source-bank",report["artifact"])
print(summary(report))
```

CPU-only. Source pretraining consumes extra experience and compute;
equal source sample counts do not imply equal source diversity. Target
fine-tuning and frozen versus scratch controls are a separate milestone.
