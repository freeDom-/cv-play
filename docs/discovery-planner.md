# Replay a guarded menu route

Use two or more indexed training recordings and a separate indexed trial in the
same discovery scope. Select the goal's exact `SHA256:context` from the state
query.

```sh
python -m cvplay.discovery_planner --profile PROFILE \
  --training SESSION_A SESSION_B --trial HELD_OUT_SESSION \
  --goal GOAL_SHA256:GOAL_CONTEXT
```

The runner computes a descriptive route without looking at the trial outcomes.
For each step it requires an exact contextual before state, the expected
delivered action, and a fresh exact after state. It refuses to suggest another
step before verifying the previous one. An unexpected modal, moved widget,
mismatched action or stale observation stops the route; no retry or fallback
action is attempted. A trace that ends early reports how many transitions it
verified.

This command replays evidence offline. It does not send game input, infer
success or rewards, use a model, or authorize native dispatch. No persistent
checkpoints or active exploration of unknown screens are provided.
