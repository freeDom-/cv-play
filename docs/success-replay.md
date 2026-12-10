# Success-aware native trajectory replay

This experiment compares uniform native windows with a 50% mixture of uniform
windows and windows from distinct positive-terminal trajectories. Both arms
train from the same verified target-native training recordings and start with
identical weights, using the same optimizer-step and sampled-window budgets.
The successful component chooses a content-distinct successful trajectory
uniformly and then a window uniformly. The uniform component retains support
for every recorded window, including repeated recordings.

A positive trajectory ends at a native terminal and has positive total native
return. The sampler does not create rewards or labels, cross episode boundaries,
or relabel truncation as success. The native three-step Bellman targets are
identical in both arms. With no successful trajectories, sampling and learned
controls must be exactly equal. The sampling mixture deliberately changes the
training distribution without importance correction; this is not an unbiased
uniform-replay estimator.

Reports record expected and observed positive-window fractions, sampled native
steps, training diagnostics, exact sampling transcripts (digests), frozen policy
digests, separate development/holdout outcomes and paired reward differences.
Optimizer checkpoints are 1, half-budget and full-budget. Holdout requires
explicit authorization and complete reconstruction of training and development.
Nothing is promoted. Positive return is not proof of game mastery; sample
counts, actual native window lengths and repeated trajectory content matter.
