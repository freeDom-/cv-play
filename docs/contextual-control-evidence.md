# Contextual mixed-control evidence

The training-side `ContextualControlMemory` component adds a separate,
versioned ledger to the existing profile database. It records descriptive
comparisons for already authorized action shapes, including key taps, holds,
mouse clicks and drags. It does not replace the legacy tap ledger.

A trusted producer supplies a complete batch of `ControlTrial` objects and
the canonical 64-character content identity of its verified recording. An
action of `None` is an explicit no-action control, not a missing or rejected
action. Producers must supply the actual pre-action frame and resolved history,
with post-settle sample offsets and frame digests. A missing sample is marked
`None`. This ledger does not verify recordings, capture frames, or generate
no-action controls itself.

Comparisons stay within one game, native environment, capabilities, capture
region, pre-resize physical capture dimensions, encoder version, exact starting
frame, history, and sample schedule. A trusted producer must supply the actual
pixel dimensions of the captured area and encoder version; a resized PNG's
dimensions are not a substitute. Reads and writes recheck the profile binding
in their own transaction without binding an unused profile. At least two
distinct recordings per condition are needed. Repeated trials from one
recording, or idempotent imports of the same recording, do not raise that count.
An observed difference requires matching settled active results and passive
samples that remain at the starting frame. Missing samples, passive changes,
and inconsistent active observations suppress a result. An unchanged action
can be reported as negative descriptive evidence.

The component does not infer a reward, validate causality, promote a policy,
or permit dispatch. Live scheduling, the recording producer adapter, and
dashboard exposure are follow-up work. The exact-frame matching deliberately
abstains rather than merging aliases. Profile capacity is 256 recordings at
up to 32 trials each; a lookup abstains above 128 matching trials and never
evicts evidence.
