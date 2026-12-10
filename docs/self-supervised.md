# Self-supervised visual representation

The opt-in CPU experiment pretrains the existing RGB convolutional encoder
from verified random-policy recordings using only observation pairs and
recorded action labels: duplicate-masked contrastive learning, next-frame
low-resolution pixel prediction conditioned on the action, and inverse
action prediction. Rewards are not passed to the pretrainer. Every source frame is decoded before any optimizer step. The auxiliary
heads are discarded. The encoder checkpoint contains bounded numeric
parameters, schema, architecture and content digest; no pickle.

The pretrained and scratch DQN arms begin with the same Q head and receive
the same independently collected downstream native transitions, minibatches
and optimizer budget. Both fine-tune the encoder. Initial and random
controls are also evaluated. The pretraining arm has additional experience
and compute; this is a downstream sample-efficiency comparison, not a
total-compute-matched result. Training and evaluation are seed-disjoint,
but repeated visuals can overlap; overlap is reported. Frozen initial and
random control trajectories must agree across all downstream checkpoints. The whole
training/development artifact reconstructs before any authorized holdout.
No promotion, semantic identity, live input or transfer claim.

```python
from cvplay.self_supervised import train, evaluate
trained = train("new-encoder-profile")
report = evaluate("new-encoder-profile", trained["artifact"], authorize=True)
print([stage["holdout"]["summary"] for stage in report["stages"]])
```

The contrastive objective masks identical encoded source observations,
not all semantically equivalent states. Temporal prediction can favor
irrelevant pixels; action prediction can be ambiguous. No assumption of
better playing strength is made.
