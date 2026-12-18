"""Actually drive Gymnasium FrozenLake through X11, on a private Xvfb only."""
from contextlib import closing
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
