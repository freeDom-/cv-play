# Native experience diagnostics

Inspect explicitly selected completed, checksum-verified native training
sessions without importing a neural runtime or changing the profile:

```bash
cv-play --profile /path/to/game experience-diagnostics --sessions SESSION_ID SESSION_ID_2
```

Reports include native reward signs, actual terminal versus step-budget
truncation, positive total-return terminal trajectories, duplicate
trajectory content, action coverage and transition counts/bytes. A successful
episode's actions are associations, not proven credit or action labels.

Compare conflicts in observed reward/terminal and successor outcomes at
three resolutions: exact recorded PNG, 24×24 bilinear RGB (the existing
neural input), and that RGB plus up to two previous observation/action
pairs. Context is reset per episode and contains no future outcomes.
The grouping uses the current candidate action. A reduced conflict count
can result simply from fewer repeated groups; compare cross-trajectory
support as well. Conflicts may reflect stochasticity, hidden game state,
or observation aliasing; neither conflict nor its absence proves causality.

The command requires local verified training recordings of one scope,
rejects proxy/unknown rewards, has a 128-session, 4,096-transition and
64 MiB logical replay bound, and does not execute actions, add evidence,
select a policy, or grant promotion authority. Raw recording identities
are checksums, not authentication.
