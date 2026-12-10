# Managed research dashboard and CLI

The existing local Training page exposes the extended CPU research runner.
Create a run, select an advanced DQN candidate against plain DQN, choose
episode checkpoints, action/update budgets and independent repetitions.
Train one or all remaining repetitions, monitor current progress, cancel
cooperatively or explicitly recover the incomplete repetition. A separate
holdout action requires confirmation and is not cancellable or retried.

The dashboard permits up to 256 episodes, 128 actions, eight updates,
five repetitions and twenty evaluation episodes. Larger budgets are
available through the CLI:

```sh
cv-play --profile .cv-play/research research-create --game stages --algorithm double --checkpoints 16 64 256 --steps 64 --repetitions 5
cv-play --profile .cv-play/research research-advance --all
cv-play --profile .cv-play/research research-advance --holdout
cv-play --profile .cv-play/research research-status > research.json
```

The optional CPU memory estimate can be set for training/holdout. The
dashboard displays a native-return checkpoint chart across completed
repetitions, per-repetition native summaries, sample/collection
costs, aggregate paired differences and compatible completed-run
comparisons. Export JSON contains the configuration and compact summaries;
the CLI status command exports detailed per-seed reports. The service
remains loopback-only, uses the existing bearer/host/origin checks and
single job queue, and does not import torch on base installation.
No GPU configuration or arbitrary model execution is introduced.
