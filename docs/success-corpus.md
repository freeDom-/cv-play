# Successful native trajectory corpus

Inspect distinct successful trajectories from explicitly selected, verified
native training recordings in one offline reference profile:

```bash
cv-play --profile /path/to/game success-corpus --sessions SESSION_ID SESSION_ID_2
```

The corpus retains original frame bytes, chronological actions, native
rewards and terminal flags. Exact recorded trajectory content is deduplicated
independently of session UUID (not semantic or pixel-equivalent deduplication).
Positive examples come only from episodes ending at a native terminal with
positive total native return. A positive truncated return is not a success.
Actions are observed behavior, not optimal-action labels.

The report compares majority-label agreement ceilings and ambiguous groups
for resized RGB, three-frame stacks, preceding actions, and combined frame/action context. Padding matches the causal neural input.
Only preceding transitions enter contexts; the current action is a label,
never part of the current context. An empty successful subset is explicit.
A higher empirical ceiling may simply reflect smaller groups; it is not
proof of learning or generalization. Bounds: 128 sessions, 4,096 transitions,
64 MiB logical replay. No neural dependency, input dispatch, new evidence,
or promotion. The source remains read-only.
