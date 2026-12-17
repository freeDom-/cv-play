# Windows broker receipts for paired control sampling

An existing, explicitly authorized Windows session can bind a receipt source
once, after a verified capture. This owner-thread component tracks releases
already sent by the Windows broker. It has no dispatch method, does not alter
the configured capabilities, and is not enabled by current CLI or dashboard
flows. Binding runs under a reentry guard before invoking the profile scope
callback. Failed, cancelled, or reentrant binding attaches no receipt source
and allows no input through that binding attempt.

A future supervised scheduler should:

1. On the existing native owner thread, call
   `env.bind_control_receipts(game=..., profile=..., revision=...,
   current_profile_scope=..., opt_in=True)`. The callback returns the current
   opaque profile identity and authority revision; update the revision when
   authority changes. The broker supplies the verified target, geometry, crop,
   encoder and capabilities.
2. Instantiate `PairedSampler(env.observe, receipts.gate, opt_in=True)` in
   that same session. Take a verified pre-trial anchor, dispatch only via the
   existing authorized scheduler, and obtain `receipts.take_release_receipt()`
   after the attempt. A receipt is single-use and covers only the latest
   normally completed attempt. No receipt means no active window.
3. Separately restore an eligible matching context and collect the explicit
   no-action sham through the same broker gate. The scheduler must exclude
   uncontrolled operator input, and keep the original stop and deadline
   behavior. Do not start a later sample or idle interval from failed evidence.
4. Only after a complete matched pair can a later recording path persist it.
   This slice never writes a recording or control ledger.

The generation increments on every owner-thread attempt in a bound session.
The broker checks each event against the authorized action's exact expected
event sequence, and only its checked SendInput call can acknowledge the
matching in-flight ticket. The release time is measured just after Win32
accepts the last key-up or mouse-up event. On failure, already attempted
controls may still be released by the existing cleanup path, but those
events do not produce a receipt. A mismatched or wrong-thread acknowledgement,
failed scope lookup, reentrant dispatch, interrupted action, or observed
invalid scope latches the receipt source stopped and discards pending proof.
Exact foreground target and geometry, relevant held input, current scope and
stop are checked before an idle snapshot or receipt can be used. Pointer-only
move and scroll have no supported release receipt. X11 is not wired and must
not manufacture one.

A SendInput acknowledgement is not proof the game received or interpreted
an event. The sampled idle state proves no in-flight broker attempt in the
tracked session, not absence of all physical actions or unrelated external
input. The tests exercise the production broker boundary with a mocked
Win32 transport; no native game or real-hardware timing has been qualified.
