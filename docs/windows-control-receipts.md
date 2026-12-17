# Windows broker receipts for paired control sampling

An existing, explicitly authorized Windows session can bind a receipt source
once, after a verified capture. This owner-thread component tracks releases
already sent by the Windows broker. It has no dispatch method, does not alter
the configured capabilities, and is not enabled by current CLI or dashboard
flows.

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
The release timestamp is measured just after Win32 `SendInput` accepts the
last key-up or mouse-up event. Tracked press/release state, exact foreground
target and geometry, relevant held input, current scope and stop are checked
before an idle snapshot or receipt can be used. Failed dispatch, interrupted
cleanup and observed invalid scopes latch the receipt source stopped.
Pointer-only move and scroll have no supported release receipt. X11 is
not wired and must not manufacture one.

A SendInput acknowledgement is not proof the game received or interpreted
an event. The sampled idle state proves no in-flight broker attempt in the
tracked session, not absence of all physical actions or unrelated external
input. The tests exercise the production broker boundary with a mocked
Win32 transport; no native game or real-hardware timing has been qualified.
