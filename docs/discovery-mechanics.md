# Inspect contextual discovery hypotheses

Import and index complete native training recordings first. To compare their
recorded action outcomes without running a game, use:

```sh
python -m cvplay.discovery_mechanics --profile "$PROFILE" --sessions "$A" "$B"
```

The report accepts up to 16 selected recordings and 256 total actions. Selected
index receipts and the profile binding must match. A comparison cannot span
different games, environments, capabilities, screenshot sizes, capture regions
or physical capture dimensions; missing physical dimensions are refused. Each
hypothesis uses the exact before-frame digest, indexed history, and action.
Alternatives report the immediate result, last observation and recorded terminal
flag, with per-session and step provenance. Unknown rewards stay null. Import
schema v1 defaults missing numeric reward labels to `native`. The indexed
format lost the distinction between that default and an explicit native label,
so both are reported as `unattributed` while `indexed_reward_class` preserves
the stored classification. Explicit `visual_proxy` stays attributed: the
importer never uses it as a default. Only attributable reward values can be
reported as conflicting within a source. The report does not modify existing
recordings or index receipts. An observed change first seen in a passive sample is an
observation-order fact, not a measured physical delay or proof of causation.
No visible objective is inferred.

If the profile has a contextual-controls ledger with the identical scope,
encoder and starting context and you know its recorded settled sampling
schedule, add `--control-offsets-ms 100 200` (substitute the actual offsets).
Its passive comparison appears separately; the command does not infer a
settled schedule by rounding event timestamps or count the ledger as extra
support for the imported transition. Unavailable or incompatible comparisons
provide no support. The report never calls a model, creates tables, captures
screens, sends input, awards rewards or promotes evidence to a policy.
