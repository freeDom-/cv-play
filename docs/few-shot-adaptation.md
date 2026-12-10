# Few-shot adaptation

Adapt a reconstructed multi-source visual encoder to its reserved registered
target game. Four DQN learners use the same verified target-native random
replay and exactly the same sampled minibatch indices. Every target head
starts from identical weights. Compare scratch training, a frozen source
encoder, a fine-tuned source encoder, and a frozen random encoder. Two
untrained controls (random and transferred encoder with new head) and the
seeded random policy expose initialization effects.

```python
from cvplay.multisource_encoder import train as pretrain
from cvplay.few_shot_adaptation import train, evaluate, summary

bank = pretrain("source-bank", target="platformer")
run = train("adaptation", "source-bank", bank["artifact"])
report = evaluate("adaptation", run["artifact"], "source-bank", authorize=True)
print(summary(report))
```

Source evidence reconstructs before target collection. Target training uses
fresh public seeds; development evaluation is read-only. All source and
target training/development reconstructs before authorized holdout. Each
learner has identical target experience and update counts, but trainable
parameter counts and source pretraining costs differ and are reported.
Curves measure optimizer updates on fixed target replay, not increasing
target experience. Neither the source action vocabulary nor auxiliary heads
are transferred. Pairwise native reward deltas can be negative. No
automatic selection, promotion, live input or claim of unseen-game mastery.
