# Check a native recording for mixed-control evidence

After running `discovery-import` on a completed native Explore/Learn session,
check whether the exact imported source can support contextual control trials:

```sh
python -m cvplay.contextual_control_ingest --profile PATH --session ORIGINAL_SESSION
```

This command revalidates the recording and its frame digests against the saved
discovery import, verifies the profile's native backend, and reports what the
v1 event stream actually contains. It opens the profile database read-only;
it never writes the control ledger, captures frames, sends input, or infers
reward. If import found a duplicate, use the original source session.

Native hybrid v1 records before/after action pairs. If a v1 trace contains
`temporal_sample` entries after an action, they add post-action coverage but
are not an independently matched no-action window. Neither the action result
nor those samples prove a settled sampling schedule: event append timestamps
are not capture timestamps relative to verified action release. v1 also does
not attest the encoder identity. Therefore current v1 sources yield zero
eligible contextual trials, even with multiple post-action frames. This is a
diagnostic gate, not evidence that a control does or does not work.

A producer for the mixed-control ledger still needs per-run opt-in and in-band
evidence of an exact scoped frame/history anchor, verified physical capture
geometry and encoder, and bounded post-settle schedules tied to action release.
Collect a separate, explicitly action-free window with the same scope,
history and schedule; an omitted action or disabled control is not that
window. Record any cancellation, capture failure or target change and do not
commit interrupted batches. Keep replay/receipt integrity and deduplication
before the ledger write, and retain the ledger's minimum distinct active and
baseline sources. No input permissions follow from any observation.
