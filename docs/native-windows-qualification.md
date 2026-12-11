# Native Windows qualification (v0.20 priority)

Phase 2 uses one per-monitor DPI-aware client desktop capture for all input scopes. The selected window must remain visible and foreground, fully on the virtual desktop, with no overlapping visible higher-Z-order window rectangles and nine sampled client points owned by that window before and after capture. These checks are conservative and do not prove complete occlusion absence; transparent or cloaked windows may cause refusal. Uniform, near-uniform or very low-contrast frames are flagged; gameplay and model submission stop conservatively, while capture-only preview can show the suspect frame. Static but visually varied content is not classified as blank. The client crop differs from the earlier keyboard-only whole-window capture: revalidate old keyboard catalogs before playback. No WGC backend is claimed; fullscreen/protected surfaces may remain unavailable.

The regular Windows CI matrix validates packaging and mocked input behavior.
It does not establish that real capture, foreground checks or injected input
work on a user's interactive Windows desktop.

## Supervised baseline

Run from the repository root in native Windows Python (not WSL):

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe scripts/qualify_windows.py
.\.venv\Scripts\python.exe scripts/qualify_windows.py --authorize-input
```

Click Start on the disposable fixture, then leave it focused and unobstructed.
The first command performs real client-area capture and checks known fixture
pixels. The second explicitly authorizes bounded keyboard and mouse actions
to that same process-owned window, checking received events and key release.
F12 remains reserved for emergency stop. Do not interact with other windows
during the run. The existing OS-global input focus race is not eliminated.
No game, model, credentials, screenshots on disk or network requests are used.
The JSON report distinguishes capture-only from input-authorized runs. Checked SendInput admission counts are distinct from the fixture's received Tk events. A zero return latches stop and attempts cleanup; it may indicate UIPI or another OS failure, not a reason to bypass protections. Ordinary gameplay never claims verified game delivery from OS admission alone.
A missing interactive desktop is not a successful qualification. Report
Windows version, display scale and monitor arrangement separately.

## Live Play usability and native Windows qualification (#136–143, v0.20.0 target)

This supersedes the earlier learning-first and Windows-only sequencing. Prioritize user-reported Live Play problems before expanding neural algorithms. Use existing dashboard styles and API conventions. The current dashboard's Play mode is frozen catalog only: `app_live.py` starts with zero model requests, and library model metadata is not used by it. Preserve this local-only behavior; add a separate explicitly authorized model-assisted mode rather than silently sending screenshots.

| PR | Scope | Acceptance |
|---|---|---|
| #136 | Native Windows qualification fixture | Supervised known window capture, ordered key/mouse delivery, cursor checks, explicit input permission, JSON evidence |
| #137 | Fix reviewed catalog startup | Reproduce Start session with a validated catalog and with existing champion; visible validation/empty-catalog/no-match errors, explicit countdown, job ID/progress, double-submit prevention; no model dependency or requests; browser and API regressions |
| #138 | Mouse-only Live Play | Empty/omitted keys accepted for pointer-enabled `live`, `hybrid-live`, `reactive-live` and dashboard profile/play; reject truly empty capabilities and keyboard-only actions without keys; F12 stop stays reserved; pointer-only catalog and model-assisted tests |
| #139 | Model discovery and selection | Explicit Refresh models against configured /models endpoint, bounded authenticated GET with no screenshots, sanitized IDs, selectable dropdown plus manual ID fallback, error/stale response handling; no credential disclosure, redirects across origins or automatic outbound calls |
| #140 | Thinking control and model-assisted Live Play | Auto/off/low/medium/high via existing reasoning configuration, preserve CLI settings and old profiles, optional backend selector; explicit separate network/image authorization and model-assisted mode, bounded requests, timeout, token and stop handling; freeze settings per session |
| #141 | Remove dashboard profile | Clear confirmation naming profile; prefer recoverable archive/removal with safe UUID-scoped storage, reject active/claimed jobs and unsafe paths, consistent list/selection refresh; no arbitrary recursive deletion or external profile changes |
| #142 | Integrated native reliability and end-to-end testing | Real interactive fixture and dashboard smoke; checked input delivery, cancellation, focus and geometry guards, DPI/multi-monitor capture, animated-frame policy only with safe freshness checks; separately authorized real endpoint testing |
| #143 | Release v0.20.0 | Reviewed green PR/push CI and exact publication; document actual Windows and endpoint results and remaining unverified behavior |

### Known investigation points

- Catalog startup: `app_live.py` rejects missing or empty catalog/champion before scheduling. `app.js` resets catalog and authorization during refresh/profile changes; distinguish these cases and unmatched/abstaining playback from a failed start. Actual user's failure is not reproduced yet.
- Pointer-only scopes are already accepted by `ActionCapabilities` and managed profiles. The CLI still requires `--keys` on native entry points. Native random visual exploration is intentionally key-only until an explicit safe pointer exploration design exists.
- Existing `OpenAIModel` implements reasoning fields, and CLI supports effort/backend. `app_profiles.py` exposes only endpoint/model; saving UI settings must preserve unrelated CLI options. Discovery must share bounded HTTP/credential safeguards and remain opt-in.
- No managed profile removal currently exists. Require an authenticated POST, active job exclusion, safe archival semantics and tests against traversal/symlinks and interrupted operations.

All changes require dedicated review and seven green CI jobs. Interactive Windows runs must be reported separately from mocked Windows CI. No unattended input, hidden authorization expansion, game protection bypass or policy promotion from visual proxy rewards.
