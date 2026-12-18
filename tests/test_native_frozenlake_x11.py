"""Actually drive Gymnasium FrozenLake through X11, on a private Xvfb only."""
from contextlib import closing, contextmanager
from io import BytesIO
import os
import socket
import sys
import time

import pytest

pytestmark = pytest.mark.skipif(
    sys.platform != "linux" or os.environ.get("CVPLAY_GYM_X11_TEST") != "1",
    reason="requires explicitly selected disposable Xvfb and pinned external games",
)

# Fixed, non-slippery 4x4 FrozenLake; this known solution is not a learner.
ACTIONS = (("d", 1), ("d", 2), ("s", 6), ("s", 10), ("s", 14), ("d", 15))
KEYS = ("d", "s")


def test_frozen_lake_visible_goal_via_real_x11_keyboard(monkeypatch):
    import gymnasium as gym
    from PIL import Image
    import pygame
    from Xlib import X, Xatom, display
    from cvplay import x11
    from cvplay.core import Action
    from cvplay.external_games import provider_scope

    assert "SDL_WINDOWID" not in os.environ  # Do not let SDL reuse an existing window.
    monkeypatch.setenv("SDL_VIDEODRIVER", "x11")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    provider_scope()  # Check the same pinned provider as the headless benchmark.
    environment = gym.make("FrozenLake-v1", render_mode="rgb_array",
                           map_name="4x4", is_slippery=False)
    try:
        pygame.display.init()
        assert pygame.display.get_driver() == "x11"
        state, _ = environment.reset(seed=123)
        assert state == 0
        first = environment.render()
        height, width, channels = first.shape
        assert channels == 3 and 32 <= height <= 512 and 32 <= width <= 512
        surface = pygame.display.set_mode((width, height))
        pygame.display.set_caption("cv-play FrozenLake on disposable Xvfb")
        window_id = pygame.display.get_wm_info()["window"]
        with closing(display.Display()) as conn:
            window = conn.create_resource_object("window", window_id)
            # This window was just created by this SDL process. Publish the
            # same explicit PID property as the built-in Xvfb fixtures.
            pid_atom = conn.intern_atom("_NET_WM_PID")
            own = window.get_property(pid_atom, Xatom.CARDINAL, 0, 1)
            assert own is None or list(own.value) == [os.getpid()]
            window.change_property(pid_atom, Xatom.CARDINAL, 32, [os.getpid()])
            window.set_wm_client_machine(socket.gethostname())
            window.configure(x=32, y=32)
            window.set_input_focus(X.RevertToParent, X.CurrentTime)
            conn.sync()
        identity = x11.window_identity(window_id)
        assert identity[0] == os.getpid()

        def paint(rgb):
            pixels = rgb.tobytes()
            surface.blit(pygame.image.frombytes(pixels, (width, height), "RGB"), (0, 0))
            pygame.display.flip()
            return pixels

        def observe_painted(game, pixels):
            # SDL and XGetImage use separate X connections. Wait for the
            # actual pixels, not a sleep used to advance FrozenLake.
            deadline = time.monotonic() + 2
            while time.monotonic() < deadline:
                obs = game.observe()
                with Image.open(BytesIO(obs.png)) as frame:
                    assert frame.mode == "RGB" and frame.size == (width, height)
                    if frame.tobytes() == pixels:
                        return obs
                pygame.event.pump()
            pytest.fail("The expected provider-rendered pixels were not visible")

        expected = paint(first)
        keyboard = (pygame.KEYDOWN, pygame.KEYUP)
        with closing(x11.X11Game(window_id, KEYS, expected_identity=identity,
                                 capture_only=True)) as preview:
            initial = observe_painted(preview, expected)
            with pytest.raises(RuntimeError, match="Capture-only"):
                preview.act(Action("d"))
            assert preview.dispatch_diagnostics()["attempted_events"] == 0
        assert pygame.event.get(keyboard) == []

        # LEFT/DOWN/RIGHT/UP are FrozenLake's 0/1/2/3 public actions.
        directions = {pygame.K_d: 2, pygame.K_s: 1}
        keycodes = {"d": pygame.K_d, "s": pygame.K_s}
        steps = []

        def receive_tap(expected_key):
            # This event handler is the only call site for env.step().
            sampled = None
            deadline = time.monotonic() + 2
            while time.monotonic() < deadline:
                event = pygame.event.wait(max(1, int((deadline - time.monotonic()) * 1000)))
                if event.type not in keyboard:
                    continue
                assert event.key == expected_key and event.key in directions
                if event.type == pygame.KEYDOWN:
                    assert sampled is None, "Duplicate key press"
                    sampled = environment.step(directions[event.key])
                else:
                    assert sampled is not None, "Release before press"
                    return sampled
            pytest.fail("The expected native key press and release did not reach SDL")

        with closing(x11.X11Game(window_id, KEYS, expected_identity=identity)) as game:
            before = observe_painted(game, expected)
            assert before.geometry == initial.geometry and before.digest == initial.digest
            for key, expected_state in ACTIONS:
                assert pygame.event.get(keyboard) == []
                # Native admission requires a fresh observation. The script
                # is fixed; no provider state or reward enters this path.
                before = observe_painted(game, expected)
                outcome = game.act(Action(key))
                diag = game.dispatch_diagnostics()
                assert outcome.reward is None and not outcome.terminal
                assert diag["completed"] and diag["accepted_events"] == diag["attempted_events"] == 2
                assert not diag["game_delivery_verified"]
                state, reward, terminated, truncated, _ = receive_tap(keycodes[key])
                steps.append(state)
                assert state == expected_state and not truncated
                assert bool(terminated) == (expected_state == 15)
                assert reward == (1.0 if expected_state == 15 else 0.0)
                expected = paint(environment.render())
                after = observe_painted(game, expected)
                assert after.geometry == initial.geometry and after.digest != before.digest
            assert after.digest != initial.digest
        assert steps == [1, 2, 6, 10, 14, 15]
        assert pygame.event.get(keyboard) == []
        print("FROZEN_LAKE_NATIVE_X11 scripted_taps=6 sdl_press_release_pairs=6 visible_provider_frames=7 goal=1")
    finally:
        try:
            environment.close()
        finally:
            pygame.quit()

def _build_demo_catalog(frames, caps):
    """Turn a declared demonstration into fixed guards, never see eval frames."""
    import numpy as np
    from PIL import Image
    from cvplay.core import Action, Skill
    from cvplay.strategy_bundle import StrategyScope, compile_bundle, load_bundle

    demo_states = (0, 1, 2, 6, 10, 14, 15)
    assert len(frames) == len(demo_states)
    before = {}
    for state, png in zip(demo_states, frames):
        with Image.open(BytesIO(png)) as image:
            assert image.mode == "RGB"
            before[state] = np.asarray(image).copy()
    h, w, channels = before[0].shape
    assert h == w and channels == 3 and h % 4 == 0
    cell = h // 4

    def crop(rgb, state):
        row, col = divmod(state, 4)
        return rgb[row * cell:(row + 1) * cell, col * cell:(col + 1) * cell]

    # Different known ordinary ice cells in the demonstration contain the
    # right- and down-facing sprites. Use colors found in both orientations,
    # not a pixel selected from the held-out acquisition. The initial start
    # tile is a different background and uses its own recorded predicate.
    shared = (crop(before[2], 2) == crop(before[14], 14)).all(axis=2)
    skills = []
    for state, (key, _) in zip(demo_states, ACTIONS):
        target = crop(before[state], state)
        other = np.stack([crop(img, state) for s, img in before.items() if s != state])
        separating = np.abs(other.astype(int) - target.astype(int)).max(axis=3).min(axis=0)
        if state != 0:
            separating *= shared
        assert separating.max() > 0
        y, x = map(int, np.unravel_index(separating.argmax(), separating.shape))
        row, col = divmod(state, 4)
        skills.append(Skill((col * cell + x) / (w - 1), (row * cell + y) / (h - 1),
                            tuple(map(int, target[y, x])), 0, Action(key)))
    scope = StrategyScope("frozenlake", "isolated-test", "linux-x11", (w, h), caps)
    bundle = compile_bundle(scope, skills)
    return load_bundle(bundle.data, expected_digest=bundle.digest, expected_scope=scope)


@contextmanager
def _catalog_live_window(monkeypatch):
    """Keep SDL on this owner thread while the normal scheduler owns its X11 connection."""
    import gymnasium as gym
    import pygame
    from Xlib import X, Xatom, display
    from cvplay import x11
    from cvplay.external_games import provider_scope

    assert "SDL_WINDOWID" not in os.environ
    monkeypatch.setenv("SDL_VIDEODRIVER", "x11")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    provider_scope()
    env = gym.make("FrozenLake-v1", render_mode="rgb_array",
                   map_name="4x4", is_slippery=False)
    try:
        pygame.display.init()
        assert pygame.display.get_driver() == "x11"
        assert env.reset(seed=123)[0] == 0
        h, w, channels = env.render().shape
        assert channels == 3 and 32 <= h <= 512 and 32 <= w <= 512
        surface = pygame.display.set_mode((w, h))
        pygame.display.set_caption("cv-play FrozenLake catalog on disposable Xvfb")
        xid = pygame.display.get_wm_info()["window"]
        with closing(display.Display()) as conn:
            window = conn.create_resource_object("window", xid)
            atom = conn.intern_atom("_NET_WM_PID")
            old = window.get_property(atom, Xatom.CARDINAL, 0, 1)
            assert old is None or list(old.value) == [os.getpid()]
            window.change_property(atom, Xatom.CARDINAL, 32, [os.getpid()])
            window.set_wm_client_machine(socket.gethostname())
            window.configure(x=32, y=32)
            window.set_input_focus(X.RevertToParent, X.CurrentTime)
            conn.sync()
        identity = x11.window_identity(xid)
        assert identity[0] == os.getpid()
        yield env, pygame, surface, xid, identity
    finally:
        try:
            env.close()
        finally:
            pygame.quit()


def test_frozen_catalog_uses_fresh_pixels_through_real_x11(tmp_path, monkeypatch):
    import json
    from concurrent.futures import ThreadPoolExecutor
    import threading
    from PIL import Image
    from cvplay import x11
    from cvplay.actions import ActionCapabilities
    from cvplay.core import Action
    from cvplay.native_hybrid import run_native_hybrid
    from cvplay.storage import Profile

    caps = ActionCapabilities(KEYS)
    with _catalog_live_window(monkeypatch) as (env, pygame, surface, xid, identity):
        directions = {pygame.K_d: ("d", 2), pygame.K_s: ("s", 1)}
        keyboard = (pygame.KEYDOWN, pygame.KEYUP)
        pending = None
        delivered = []
        w, h = surface.get_size()
        expected = b""

        def paint():
            nonlocal expected
            expected = env.render().tobytes()
            surface.blit(pygame.image.frombytes(expected, (w, h), "RGB"), (0, 0))
            pygame.display.flip()
            return expected

        def consume(event):
            """The only advancement site, for demo, setup, and playback alike."""
            nonlocal pending
            if event.type not in keyboard:
                return
            assert event.key in directions
            key, direction = directions[event.key]
            if event.type == pygame.KEYDOWN:
                assert pending is None, "Unexpected or repeated key press"
                state, reward, terminated, truncated, _ = env.step(direction)
                assert not truncated
                pending = key, state, reward, bool(terminated), paint()
            else:
                assert pending is not None and pending[0] == key, "Unpaired release"
                delivered.append(pending)
                pending = None

        def observed(game):
            deadline = time.monotonic() + 2
            while time.monotonic() < deadline:
                obs = game.observe()
                with Image.open(BytesIO(obs.png)) as im:
                    assert im.mode == "RGB" and im.size == (w, h)
                    if im.tobytes() == expected:
                        return obs
                pygame.event.pump()
            pytest.fail("The current provider-rendered pixels were not visible")

        def prepare(seed, prefix):
            assert pending is None and pygame.event.get(keyboard) == []
            delivered.clear()
            assert env.reset(seed=seed)[0] == 0
            paint()
            with closing(x11.X11Game(xid, KEYS, expected_identity=identity)) as game:
                frames = [observed(game)]
                for key, state in prefix:
                    assert pygame.event.get(keyboard) == []
                    assert game.act(Action(key)).reward is None
                    assert game.dispatch_diagnostics()["accepted_events"] == 2
                    deadline = time.monotonic() + 2
                    count = len(frames)
                    while len(delivered) < count and time.monotonic() < deadline:
                        consume(pygame.event.wait(25))
                    assert len(delivered) == count
                    assert delivered[-1][:4] == (key, state, int(state == 15), state == 15)
                    frames.append(observed(game))
                assert pending is None and pygame.event.get(keyboard) == []
                return frames

        # Scripted demonstration. Freeze all labelled visual guards before any
        # of the three fresh evaluation starts are rendered.
        trained = prepare(123, ACTIONS)
        frozen = _build_demo_catalog([obs.png for obs in trained], caps)
        frozen_bytes = bytes(frozen.data)

        def evaluate(name, seed, prefix, expected_actions, *, same_as=None, distinct_from=None):
            start = prepare(seed, prefix)[-1]
            established_steps = len(delivered)
            assert established_steps == len(prefix)
            if same_as is not None:
                assert start.digest == same_as.digest
            if distinct_from is not None:
                assert start.digest != distinct_from.digest
            original_pixels = expected
            profile = Profile(tmp_path / name)
            stop = threading.Event()
            with ThreadPoolExecutor(max_workers=1) as pool:
                work = pool.submit(
                    run_native_hybrid, profile, xid, caps, frozen.skills,
                    goal="Reach the FrozenLake goal", authorize=True,
                    model=None, authorize_model=False, max_requests=0,
                    seconds=3, max_actions=8, interval_ms=65, settle_ms=180,
                    expected_identity=identity, environment="linux-x11", stop_event=stop,
                )
                try:
                    deadline = time.monotonic() + 8
                    while not work.done() and time.monotonic() < deadline:
                        consume(pygame.event.wait(25))
                    assert work.done(), "Native catalog worker did not stop in its bound"
                    for event in pygame.event.get(keyboard):
                        consume(event)
                    result = work.result()
                finally:
                    stop.set()
            observed_steps = delivered[established_steps:]
            assert pending is None and pygame.event.get(keyboard) == []
            assert [step[:4] for step in observed_steps] == [
                (key, state, int(state == 15), state == 15)
                for key, state in expected_actions]
            assert result["actions"] == result["local_actions"] == len(expected_actions)
            assert result["reasoning_actions"] == result["reasoning_requests"] == result["http_requests"] == 0
            assert not result["network_authorized"] and not result["native_delivery_verified"]
            assert result["reward"] is None and not result["terminal"] and not result["promotion"]
            assert result["stop"] == "deadline"  # No native terminal inference.
            if expected_actions:
                transport = result["native_dispatch"]
                assert transport["attempted_events"] == transport["accepted_events"] == 2 * len(expected_actions)
                assert not transport["game_delivery_verified"]
            else:
                assert "native_dispatch" not in result
            assert frozen.data == frozen_bytes
            directory = profile.root / "sessions" / result["session"]
            events = [json.loads(line) for line in (directory / "events.jsonl").read_text(
                encoding="utf-8").splitlines()]
            initial = next(row for row in events if row["event"] == "initial_observation")
            with Image.open(directory / initial["frame"]) as actual:
                assert actual.convert("RGB").tobytes() == original_pixels
            requests = [row for row in events if row["event"] == "action_request"]
            results = [row for row in events if row["event"] == "action_result"]
            assert [row["key"] for row in requests] == [key for key, _ in expected_actions]
            assert all(row["source"] == "skill" for row in requests)
            assert len(results) == len(observed_steps)
            for row, step in zip(results, observed_steps):
                assert row["geometry"] == initial["geometry"]
                with Image.open(directory / row["after"]) as actual:
                    assert actual.convert("RGB").tobytes() == step[4]
            return len(observed_steps)

        normal = evaluate("normal", 123, (), ACTIONS, same_as=trained[0])
        # Alternate ordinary prefix reaches state 10 with a right-facing sprite
        # rather than the downward one in the demonstration. It is not a new
        # board or an unseen mechanic; it falsifies a simple action-index script.
        shifted = evaluate("different-visible-start", 456,
                           (("s", 4), ("s", 8), ("d", 9), ("d", 10)),
                           (("s", 14), ("d", 15)), distinct_from=trained[4])
        unknown = evaluate("unrepresented", 789,
                           (("d", 1), ("d", 2), ("d", 3)), ())
        print(f"FROZEN_LAKE_NATIVE_CATALOG normal={normal} shifted={shifted} unknown={unknown} model=0")
