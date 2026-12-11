# Combined successful imitation and native reinforcement

The hybrid experiment compares DQN, all-experience cloning, success-only
cloning, and DQN plus a fixed auxiliary successful-action cross-entropy
term (weight 0.25). All learners use identical causal action-history
architecture and starting parameters. The hybrid receives exactly the
same primary native minibatches as DQN and auxiliary labels from the
exact same sampled successful trajectories as success-only cloning.

The hybrid performs one optimizer step per primary batch. Extra
supervised forward/backward work is not compute-matched and is explicitly
counted as auxiliary sampled examples. With no successful data the
hybrid is exactly DQN; the success-only clone is unchanged. No failed
or truncated experience is relabeled, and the original native Bellman
targets are not modified. Cross-entropy treats Q scores as logits, which
may change calibration; the experiment does not assert calibrated values.
The fixed auxiliary weight is not selected using holdout outcomes.

Fresh environment seed bands, explicit authorization, exact reconstruction
and frozen initial/random controls are mandatory. Native paired reward and
positive-terminal differences, overlap, parameter/sample/update counts
and label accuracy are reported. No automatic selection or promotion.
