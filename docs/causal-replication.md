# Independent causal-context replication

The v0.18.0 Stages action-history result is re-examined using the exact
factorial architecture and native DQN update procedure from #126.
No representation is selected using holdout results. Each repetition
uses identical minibatch indices and initial parameters for all four
learned arms; the untrained controls are representation-specific.

Fresh model seeds 31–33 and disjoint environment bands (260000,
100260000, 200260000 plus repetition offsets) are distinct from the
original comparison. All training and development repetitions must
reconstruct before any holdout begins. Reports contain native per-seed
outcomes, paired differences versus the single-frame baseline and versus
each representation's own initial policy, descriptive repetition ranges,
initial-frame overlap, and measured collection/evaluation/optimizer costs.
Seed separation does not guarantee distinct rendered frames. No automatic
promotion or qualification. At most 48,000 aggregate native actions,
including reconstruction and all frozen evaluations.
