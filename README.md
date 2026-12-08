# cv-play

Visual-first game learning and playing framework. This is the initial experimental vertical slice (0.1.0), not a universal game-playing solution yet.

## Quick start

Python 3.11+ is required. Windows native Python is required for actual Windows game capture and input; the reference environment runs on Linux, Windows and WSL.

```sh
python -m venv .venv
# Linux / WSL: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
python -m pytest -q
cv-play train-demo
cv-play play-demo
cv-play knowledge
```

The offline reference policy receives screenshots and action outcomes only; it is not an LLM. It explores a small visual game, proposes pixel-based tools, gathers evidence and promotes an improved agent on separate evaluation episodes. Gameplay then uses the stored champion without a model. The reference environment is intentionally small, and benchmark seeds cover only three initial states; results are not evidence of cross-game generalization.

Use a real multimodal model for the same experiment:

```sh
cv-play --profile .cv-play/llm-demo train-demo --endpoint http://127.0.0.1:8080/v1 --model YOUR_MODEL --max-calls 200
```

Set `CV_PLAY_API_KEY` in your environment if authentication is required. The endpoint must support OpenAI-compatible chat completions and image data URLs. Results depend on the model; promotion is not guaranteed. The application does not send game screenshots anywhere except the explicitly selected endpoint; the local demo does not need network access.

## Experimental Windows gameplay

Only use an offline game or an environment where automation is permitted. Start in a reversible, safe game state. Run from native Windows Python, not WSL. List windows:

```powershell
cv-play windows
```

Replace `123456` with the actual game window handle, supply an appropriate goal and explicitly restrict allowed keys. Do not authorize sensitive operations or game screens containing credentials.

```powershell
cv-play --profile .cv-play/my-game live --hwnd 123456 --keys a,s,d,w,up,down,left,right --goal "Explore basic movement" --endpoint http://127.0.0.1:8080/v1 --model YOUR_MODEL --steps 10 --learn --authorize
```

Focus the game in the five-second startup interval. Press F12 to latch a stop request (hold briefly to ensure polling detects it), or use Ctrl+C in the terminal. The agent stops when foreground focus is lost, the observation changes before an action, or limits are reached. It only sends discrete keyboard taps, not mouse or controller input. Focus checks cannot eliminate the OS-level race between checking focus and global keyboard input. Keep the environment supervised. An independent polling thread latches F12 even during a model request; it does not cancel the HTTP request. A named Windows session-local lease excludes other cv-play input sessions. Neither mechanism eliminates the global keyboard focus race. Native capture and input are **not verified on Windows** in this initial delivery. Do not run unattended.

Live sessions record hypotheses; by default their rewards remain unknown. An optional `--objective objective.json` defines an experimental user-configured visual proxy for progress and terminal detection. For example:

```json
{"progress":[{"x":0.5,"y":0.5,"rgb":[40,180,60],"tolerance":5}],"terminal":{"x":0.5,"y":0.5,"rgb":[40,80,220],"tolerance":5}}
```

Coordinates are normalized within the captured frame. Each matching progress cue contributes one point; reward is the change in total points after an action. A matching terminal cue stops the session, including if present initially. Choose cues from observed screenshots; these example colors are illustrative only. Proxy rewards are labeled in logs, post-session analysis and knowledge and cannot qualify skills for automatic promotion. `cv-play knowledge` includes grouped hypothesis outcome counts and native candidate skills. No live skills are automatically promoted. Current exact-frame checks are deliberately conservative and will stop on continuously animated games. No anti-cheat bypass or process-memory access is implemented.

## Logs and analysis

Each profile has `knowledge.sqlite3` and `sessions/<session-id>/` containing PNG frames (deduplicated per session) and `events.jsonl`. Inspect a recorded session:

```sh
cv-play analyze SESSION_ID
```

Use the same `--profile` as the original session. Logs may contain sensitive screen content; store them locally and do not publish them without reviewing them. Per-session recording size is capped, but there is no global retention policy yet. Existing evidence databases are migrated automatically to add reward provenance. Monitor disk usage across repeated runs.

## Architecture and status

See [architecture](docs/architecture.md), [security](docs/security.md), and [roadmap](docs/roadmap.md). The CLI is the first interface. The full web UI, arbitrary generated Python sandbox, reward discovery, real-time play, neural training and cross-game transfer remain planned. See the roadmap for precise limitations.
