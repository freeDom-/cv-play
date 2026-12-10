# Longer-budget adaptive native exploration

Three online DQN arms compare uniform exploratory action selection, supported
frontier selection with the same scheduled epsilon, and frontier selection
with an adaptive epsilon floor. Every arm receives the same initial weights,
episode seeds, action ceilings, replay horizon, optimizer updates per episode
and random draw counts for selecting replay indices and episode actor seeds.
Actual actions, replay contents and native window lengths can differ after
native termination and distinct collection decisions; these costs are reported.

The adaptive arm observes only the previous four completed training episode
success flags. Success means a positive native total return at a native
terminal. After four episodes the epsilon floor is 0.1 + 0.65 times the
failure fraction. The scheduled epsilon remains a lower bound. No development
or holdout feedback enters exploration, and no reward is fabricated.

Budgets: 8–48 episodes, 4–64 steps, 1–4 updates per episode, at most
2,048 actions and 64 MiB retained logical replay per arm. Checkpoints at
four episodes, half the budget and the full budget. Each stage has frozen
initial and random controls; native positive terminals, costs, coverage,
epsilon histories and paired holdout differences are recorded. Explicit
authorization and exact reconstruction are required before holdout.
No promotion or qualification claim.
