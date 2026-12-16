# Supervised visual exploration

Choose **Supervised visual exploration** in the existing Live gameplay page.
The dashboard's mode-specific start action authorizes each bounded session; the profile's
immutable input scope is unchanged. Offline reference games can use their
registered action kinds.
Native Windows exploration is limited to explicit key taps, with exact
window identity, F12, browser cancellation and the existing owner-thread
watchdog and freshness checks. Never run on an online game or a sensitive
application; use a reversible local game.

```sh
cv-play --profile WINDOWS_PROFILE visual-explore-live --hwnd HWND --keys a,s,d --authorize --seconds 10 --max-actions 12
```

The scheduler tries unvisited authorized actions per quantized visual state,
breaks ties by global visitation count, and stops on exhaustion, stagnation,
repeated cycles, cancellation, native terminal or bounded time/action limits.
Changes in pixels are recorded as descriptive effects, never proxy or native
reward. It does not use a remote model, emit a skill, write training evidence,
promote a policy or automatically restart the game. Results can be inspected
using visual-objective-scan on completed nonempty recordings. Freshness
checks are conservative and may refuse animated screens. Timing is cooperative,
not a hard realtime deadline; abrupt OS/process failure remains unqualified.
Actual Windows input requires an operator-run hardware test.

Review: a policy is single-use even if cancellation occurs before its first
action. Key-only enumeration bypasses unnecessary region detection. Native
window identity is strictly validated; regressions exercise changed-frame
refusal and cancellation after recording a proposal but before dispatch.
Phase/restart and objective candidates remain offline evidence only, not
inputs to the native explorer. Automatic phase-directed recovery is deferred.
