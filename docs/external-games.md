# Supervised external environment integration

Install the optional pinned Gymnasium extra in a trusted local virtual environment:

```bash
python -m pip install -e ".[external]"
cv-play --profile .cv-play/external-lake external-train --game external-frozen-lake --episodes 100 --authorize
cv-play --profile .cv-play/external-lake external-evaluate --game external-frozen-lake --split holdout --authorize
```

On a headless Linux machine set `SDL_VIDEODRIVER=dummy` and `SDL_AUDIODRIVER=dummy` if needed. No desktop input, network model, arbitrary environment ID, third-party plugin loading or generated code is enabled. Explicit authorization is required. Separate profiles pin provider and renderer versions, Python/platform, environment configuration, rendering dimensions, horizon and action mapping. Reset creates a new provider instance to avoid cached renderer state; use a clean virtual environment without mixed pygame/pygame-ce installations. The adapter discards structured observations and info; only a rendered RGB screenshot, authorized keys and native rewards/termination enter the generic learner. Truncation does not count as a terminal trajectory.

The allowlist consists of Farama Gymnasium's independently implemented FrozenLake-v1 (turn-based grid navigation; deterministic 4x4), Taxi-v3 (discrete resource/transport task) and MountainCar-v0 (discrete physics-control task). The latter two have smoke tests, not demonstrated learned mastery. These are external educational games/control benchmarks, not commercial desktop games or a full RTS/platformer integration. See the [Gymnasium documentation](https://gymnasium.farama.org/) for provider details.

The CI integration job installs the actual pinned dependency, checks rendering and authorized action dispatch for all three adapters, and trains from an empty FrozenLake profile before evaluating frozen values against the same generic policy with no learned values. Training and evaluation seeds are separate; the deterministic fixed map is shared, so this measures learned behavior on the same mechanics, not unseen-map generalization. Reports include per-seed native returns, positive cumulative terminal rate, terminal rate and model requests. Each evaluation persists an immutable audit report (up to 100 per profile), including the frozen revision and per-seed results; view it with `cv-play --profile PROFILE external-report REPORT_ID`. Scratch evaluation screenshots are not retained, while training recordings remain in the profile. No automatic champion replacement occurs. A successful CI benchmark is evidence of this specific integration only.

For actual Windows games use the separately documented supervised `windows-check`, `live` or `reactive-live` workflow on an automation-permitted offline game with reversible state. Native desktop integration, actual local/remote vision-model quality, real-time desktop performance and independent validation on commercial turn-based/platformer/RTS games require operator testing; they are not established by this PR.

### Supplemental real X11 bridge

The Linux test matrix also runs `tests/test_native_frozenlake_x11.py` on a
private Xvfb server. The same pinned provider draws its own FrozenLake
render into a disposable Pygame window. The production X11 backend
captures those pixels and delivers an explicit, scripted six-tap route.
Only ordinary SDL key-press events advance the provider; the test checks
the paired releases, verifies each newly rendered provider image against
the native screenshot, and independently checks the provider terminal
goal and reward. Capture-only admission is checked first and sends no
input. The native backend's transport result alone remains unable to
verify game delivery.

This supplements the headless third-party learning tests and the built-in
native GUI fixtures. It does not evaluate learning, establish native
Windows support, or substitute for the operator's Marble Age or Roguelike
retests. Do not select this test on a personal desktop.

The same isolated step also evaluates an explicitly supplied frozen pixel
catalog through `run_native_hybrid`. A scripted demonstration labels six
guards from native captures. The catalog is frozen before evaluation and
contains no action counter or provider state oracle. Both the demonstration
and the setup of later starts use ordinary delivered SDL keys. The normal
start executes six taps; a separately prepared right-facing start at the
demonstrated state 10 has a different initial PNG and executes only `s,d`
instead of beginning with `d`. An unrepresented state sends no input. The
fixture checks delivered press/release pairs and compares the recorded native
frames with the rendered game outcomes. The session itself reports unknown
native reward and terminal status, and never invokes the reasoner.

This checks conditional catalog playback on a fixed scenario, not discovery
of the solution, generalization to another map, or verified native route
approval. The prepared start differs in acquisition and sprite orientation,
not in mechanics. The existing direct-backend bridge remains a separate
scripted check.
