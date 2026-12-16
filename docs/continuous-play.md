# Continuous supervised offline gameplay

The existing Live gameplay page now offers continuous offline exploration
or play with an explicitly supplied declarative catalog. Registered offline
adapters only; native Windows input is intentionally still a single bounded
session. No inferred restart action is executed.

```sh
cv-play --profile GAME_PROFILE continuous-offline --game stages --authorize --seconds 30 --episodes 4 --actions 64
```

All episodes share one authorized deadline (up to 120 seconds), total action
budget (up to 256), and episode limit (up to 8). The existing owner-thread
broker controls every action, with per-episode limits of 30 seconds and 32
actions, exact freshness checks and cooperative cancellation. A fresh
registered environment is created for each episode only after a completed
native terminal with known reward. A nonterminal, ambiguous, stale,
interrupted or cancelled episode is not permission to reset. Each episode
has a separate recording; incomplete dispatch logs are not treated as
successful evidence. The fixed public reset seeds are diagnostic, not
independent qualification data. Continuous mode does not update a learner,
import replay or promote policies automatically.

The dashboard starts the same bounded local session and offers preview and
stop buttons; the mode-specific start action authorizes the bounded session. There is no
browser-supplied arbitrary input or remote model request.
Deadlines are cooperative, not hard realtime OS limits.

Review: automatic reset additionally requires every recorded action request
and native outcome to have a contiguous step index, finite known reward,
and matching aggregate reward, with a terminal only at the last action.
An aggregate return alone cannot authorize a reset. Added cancellation and
unknown-final-reward regression tests, and verified dashboard mode switching
uses the existing UI classes.
