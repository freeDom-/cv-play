# Causal frame and action context

A factorial DQN comparison tests four representations using the exact same
network architecture, initialization, native replay and minibatch indices.

| Arm | Visual input | Action context |
|---|---|---|
| single | current RGB repeated three times | zeros |
| frames | three chronological RGB frames | zeros |
| actions | current RGB repeated three times | last two completed actions |
| frames-actions | three chronological RGB frames | last two completed actions |

At episode reset the stack is padded with the initial observation and action
slots are zero. Only completed preceding actions are exposed; the next
Bellman state appends the current action and resulting observation. Runtime
checks compare the previous requested action and observed result to the
recorded history. No future observations, rewards, elapsed step counts,
game state or source-game action semantics enter the network input.
Fresh episode wrappers are mandatory.

All arms share parameter counts and update budgets, including
representation-specific untrained controls and a seeded random baseline.
The experiment reports native development/holdout reward, positive
terminals, paired reward differences, replay and sampled transition
counts, and overlap. Training and development are reconstructed before
explicitly authorized holdout. This is bounded CPU research; it does not
assume that finite observation history resolves all hidden state.
