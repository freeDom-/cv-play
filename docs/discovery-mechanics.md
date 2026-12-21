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

## Attach an operator's visible objective label

First choose an observable success criterion (for example, "the avatar is
visibly one tile to the right of its starting square"). After a complete
native **Explore or Learn** session, [import and index it](discovery-evidence.md).
Then request exact result and passive-observation targets:

```sh
python -m cvplay.discovery_mechanics --profile "$PROFILE" --sessions "$A" \
  --objective-label-targets > targets.json
```

Look at the original local recording. For a target's `state` value, the
portion before the colon names the PNG digest; the part after the colon
binds its recorded action history. Observation 1 is the immediate result;
2–5 are the saved passive frames from the **same action**, if present. Two
identical-looking frames may have different histories or belong to different
observations. Only label the exact frame occurrence you reviewed.

Create a separate local `labels.json` with this shape. Copy
`operator_objective_targets.scope_sha256` and the selected full target
from `operator_objective_targets.targets`; the placeholders below are
illustrative.

```json
{
  "schema_version": 1,
  "scope_sha256": "<copy scope_sha256>",
  "labels": [
    {
      "target": {
        "session": "<copy session>",
        "evidence_sha256": "<copy evidence_sha256>",
        "step": 0,
        "observation": 1,
        "role": "result",
        "state": "<copy frame:context state>"
      },
      "objective": "move-visible",
      "status": "reached"
    }
  ]
}
```

Use a short objective code (up to 48 lowercase ASCII letters, digits,
hyphens or underscores; start with a letter or digit). Status is `reached`,
`not_reached`, or `unknown`. Omit unreviewed observations; the report
does not turn a missing annotation into either a negative or an explicit
unknown. Keep up to 256 labels and at most one label for each
objective/observation, in a local UTF-8 manifest no larger than 128 KiB.

```sh
python -m cvplay.discovery_mechanics --profile "$PROFILE" --sessions "$A" \
  --objective-labels labels.json
```

The optional `operator_objectives` section holds the supplied labels in the
report only. It binds them to the selected, currently indexed evidence and
scope, not to the current bytes of a separately moved or edited raw recording.
The command neither reopens the raw footage nor verifies the judgment or
who made it. It does not change observation counts, terminal flags, reward
values, or reward labels; unknown reward remains unknown. No causal finding,
game delivery, policy promotion, or input authorization follows from a
label. The default report is unchanged without either option.

This can record visible observations for the [Roguelike Explore
retest](native-stabilization-retest.md#3-roguelike-184) when its original
recordings are available. It cannot consume the sanitized retest downloads
or the Marble Age **Model Play** recordings: they are not eligible indexed
Explore/Learn evidence. Keep annotations and recordings local if they
contain private details.
