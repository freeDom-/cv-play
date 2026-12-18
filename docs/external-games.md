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

### Offline learned catalog qualification

With the existing pinned external extra installed, run:

```bash
SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy cv-play qualification-learned-catalog
```

The command requires SDL's dummy video and audio drivers and refuses an
explicit existing window. This disposable check uses the real FrozenLake
adapter and credit learner for
100 episodes of at most 40 actions each. It cross-checks the recorded native
simulator outcomes, raw PNGs and first-visit discounted returns. It labels
only unambiguous training images with a positive action value supported by
at least two visits, then derives bounded exact pixel predicates from training
RGB alone. No game-state oracle, scripted solution or evaluation frame sets the
rules. The catalog and its private exact-PNG vocabulary are frozen before
playback. The ordinary hybrid scheduler runs the catalog with a zero model
budget on the in-process provider.

The report pairs eight reserved evaluation seeds with the existing cold and
frozen credit policies, counts rendered start overlap, and separately reports
an alternate start, an empty-catalog check, and a one-pixel unknown-image
negative. The alternate start has four explicitly scripted setup actions,
not counted as learned playback. In the fixed 4×4 scenario the reserved seeds
have the same starting pixels as training; the alternate start can also be a
previously observed image. This is measured retention of learned actions on
known appearances, not a held-out map or evidence of visual generalization.
The simulator supplies the terminal goal and return; its recorded terminal
image must also match known positive training evidence.

Sparse pixel predicates on their own may match an unfamiliar image. This
fixture has an additional exact training-PNG guard before any simulator input
and tests it by changing a pixel. The synthetic change tests rejection, not
recognition across appearance changes. No such guard is added to native
play, and this offline catalog is not usable as a native qualification.
The command accepts no target profile, installs no provider, and retains no
artifact or raw frames. It does not activate a strategy, promote a champion,
or qualify Marble Age, Roguelike, Windows, or operator devices.

### Offline appearance holdout (research fixture)

```sh
SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy python -m pytest -q -s \
  tests/test_external_games.py::test_frozen_lake_augmented_appearance_holdout
```

This test learns from the existing frozen-credit fixture’s 100 episodes and
verified PNG/action/native-outcome evidence. Its 24×24 normalized RGB
prototype bank uses seven predetermined training views: identity, two gamma
curves, two mild color casts, and a two-pixel shift in each direction.
The reject distance and margin are selected on those training views only
by leaving an entire training appearance out at a time (the underlying
scenes are shared). The bank freezes before opening any holdout.

Eight paired later seeds cover two starts on the **same FrozenLake map**.
The transformed starts and every subsequent observed frame must differ from
all original **and augmented** training examples in both PNG bytes and
decoded pixels. The three novel presets are a color/gamma/checker film,
a stronger vignetted dusk, and a palette-cycled inset. Count success only
when the real provider returns a positive terminal reward and the recorded
final PNG matches a transformed positive training goal. Pair the learned
bank with frozen exact credit, empty-value cold credit, and the unchanged
exact-frame catalog guard. Report goals, actions, and nonempty episodes
separately so refusing to act cannot count as success.

The bank reached 8/8 goals in 32 actions on the film preset; exact and cold
credit reached 0/8, and the exact-frame guard withheld all eight. The bank
also withheld all eight on each of the two harder presets. These are two
logical starts and a limited renderer perturbation, not unseen maps,
independent game scenarios, native desktop play or a promotion decision.
No remote model, API, socket, native backend, or user profile is used;
only pytest scratch contains temporary recordings. The benchmark logs elapsed time,
local decision p95 and byte counts without imposing wall-time thresholds
or changing existing CI jobs or release gates.
