import json
import threading
from dataclasses import replace
from unittest.mock import Mock

import pytest

from cvplay.actions import ActionCapabilities, ExtendedAction
from cvplay.core import Action, Decision, Outcome
from cvplay.demo import DemoGame
from cvplay.engine import run_episode
from cvplay.models import OpenAIModel
from cvplay.storage import Profile
from cvplay.windows import WindowsGame


CAPS = ActionCapabilities(("a", "s", "d"), ("hold", "chord", "move", "click", "scroll", "drag"), ("left",))
HOLD = {"kind": "hold", "keys": ["s"], "duration_ms": 100}
DRAG = {"kind": "drag", "point": [0, 0], "end": [1, 1], "button": "left", "duration_ms": 60}


@pytest.mark.parametrize("raw", [
    {"kind": "hold", "keys": ["s"], "duration_ms": True},
    {"kind": "hold", "keys": ["s"], "duration_ms": 1001},
    {"kind": "hold", "keys": ["f12"], "duration_ms": 100},
    {"kind": "chord", "keys": ["a", "a"], "duration_ms": 100},
    {"kind": "click", "point": [-.1, 0], "button": "left"},
    {"kind": "move", "point": [float("nan"), 0]},
    {"kind": "scroll", "point": [0, 0], "ticks": 4},
    {"kind": "sequence", "actions": [HOLD]},
    HOLD | {"unexpected": True},
])
def test_invalid_action(raw):
    with pytest.raises(ValueError):
        ExtendedAction.parse(raw)


def test_capability_authorization_and_legacy():
    assert CAPS.parse_decision({"key": "s"}).action == Action("s")
    assert CAPS.parse_decision({"action": HOLD}).action.to_dict() == HOLD
    assert CAPS.parse_decision({"action": None}).action is None
    for raw in (HOLD | {"keys": ["z"]}, DRAG | {"button": "right"}):
        with pytest.raises(ValueError, match="allowlist"):
            CAPS.parse_decision({"action": raw})
    with pytest.raises(ValueError, match="capability"):
        ActionCapabilities(("s",)).parse_decision({"action": HOLD})
    with pytest.raises(ValueError):
        CAPS.parse_decision({"action": HOLD, "key": "s"})
    with pytest.raises(ValueError):
        CAPS.authorize(ExtendedAction("hold", keys=("s",), duration_ms=2000))


def test_model_extended_request(monkeypatch):
    model = OpenAIModel("http://localhost:8080/v1", "test")
    chat = Mock(return_value={"action": HOLD, "hypothesis": "hold to move"})
    monkeypatch.setattr(model, "_chat", chat)
    result = model.decide_action(DemoGame().observe(), CAPS, [], "goal")
    assert result.action.to_dict() == HOLD
    assert chat.call_args.args[1]["action_capabilities"] == CAPS.describe()


def test_engine_extended_recording_and_authorization(tmp_path):
    class Game(DemoGame):
        action_capabilities = CAPS
        def act(self, action):
            assert action.to_dict() == HOLD
            return Outcome(1, True)
    env = Game()
    model = Mock()
    model.decide_action.return_value = Decision(ExtendedAction.parse(HOLD), "test hold")
    profile = Profile(tmp_path)
    result = run_episode(env, profile, model, "goal", learn=True)
    model.decide.assert_not_called()
    assert result.reward == 1 and result.terminal
    entry = profile.history()[0]
    assert entry["key"].startswith("action-v2:") and json.loads(entry["key"].split(":", 1)[1]) == HOLD
    assert not profile.candidates()
    events = [json.loads(l) for l in (tmp_path / "sessions" / result.session / "events.jsonl").read_text().splitlines()]
    assert next(e for e in events if e["event"] == "action_request")["action"] == HOLD
    model.decide_action.return_value = Decision(ExtendedAction.parse(HOLD | {"keys": ["z"]}))
    with pytest.raises(ValueError, match="allowlist"):
        run_episode(Game(), profile, model, "goal")


def test_geometry_changes_stop_even_if_pixels_identical(tmp_path):
    class Game(DemoGame):
        action_capabilities = CAPS
        calls = 0
        def observe(self):
            self.calls += 1
            return replace(super().observe(), geometry=(self.calls, 0, 200, 200))
        def act(self, action):
            pytest.fail("must not dispatch")
    model = Mock()
    model.decide_action.return_value = Decision(ExtendedAction.parse(DRAG))
    assert run_episode(Game(), Profile(tmp_path), model, "goal").steps == 0


def fake_windows():
    env = WindowsGame.__new__(WindowsGame)
    env.action_capabilities = CAPS
    env.user = Mock()
    env._stopped = threading.Event()
    env._closed = threading.Event()
    env._owner_thread = threading.get_ident()
    # Existing ordering/cleanup tests exercise the high-level control flow;
    # test_native_sendinput covers the real checked transport separately.
    env._key_event=env.user.keybd_event
    env._mouse_event=env.user.mouse_event
    env._check_capture_area=Mock()
    env.user.GetAsyncKeyState.return_value = 0
    env._check = Mock()
    env._wait = Mock()
    env.hwnd = 12
    env._geometry = (-100, 50, 100, 150)
    env._client_geometry = Mock(return_value=env._geometry)
    env.user.GetAncestor.return_value = env.hwnd
    env.user.SetCursorPos.return_value = 1
    cursor = [0, 0]
    env.user.SetCursorPos.side_effect = lambda x, y: cursor.__setitem__(slice(None), [x, y]) or 1
    env._cursor = lambda: tuple(cursor)
    return env


def test_chord_releases_all_keys_on_interrupt():
    env = fake_windows()
    env._wait.side_effect = InterruptedError("stop")
    with pytest.raises(InterruptedError):
        env.act(ExtendedAction.parse({"kind": "chord", "keys": ["a", "s"], "duration_ms": 100}))
    assert [c.args for c in env.user.keybd_event.call_args_list] == [(65, 0, 0, 0), (83, 0, 0, 0), (83, 0, 2, 0), (65, 0, 2, 0)]


def test_mouse_geometry_and_interrupt_cleanup():
    env = fake_windows()
    env.act(ExtendedAction.parse(DRAG))
    assert env.user.SetCursorPos.call_args_list[0].args == (-100, 50)
    assert env.user.SetCursorPos.call_args_list[-1].args == (99, 149)
    assert [c.args[0] for c in env.user.mouse_event.call_args_list] == [2, 4]
    env.user.mouse_event.reset_mock()
    env._wait.side_effect = InterruptedError("stop")
    with pytest.raises(InterruptedError):
        env.act(ExtendedAction.parse(DRAG))
    assert [c.args[0] for c in env.user.mouse_event.call_args_list] == [2, 4]
    env.user.mouse_event.reset_mock()
    env._client_geometry.return_value = (0, 0, 200, 200)
    with pytest.raises(RuntimeError, match="geometry"):
        env.act(ExtendedAction.parse(DRAG))
    env.user.mouse_event.assert_not_called()
    env._client_geometry.return_value = env._geometry
    env.user.GetAncestor.return_value = 99
    with pytest.raises(RuntimeError, match="authorized game"):
        env.act(ExtendedAction.parse(DRAG))
    env.user.mouse_event.assert_not_called()


def test_pointer_click_scroll_and_held_button():
    env = fake_windows()
    env.act(ExtendedAction.parse({"kind": "click", "point": [.5, .5], "button": "left"}))
    assert [c.args[0] for c in env.user.mouse_event.call_args_list] == [2, 4]
    env.user.mouse_event.reset_mock()
    env.act(ExtendedAction.parse({"kind": "scroll", "point": [.5, .5], "ticks": -2}))
    assert env.user.mouse_event.call_args.args == (0x0800, 0, 0, (-240) & 0xffffffff, 0)
    env.user.mouse_event.reset_mock()
    env.user.GetAsyncKeyState.side_effect = lambda vk: 0x8000 if vk == 1 else 0
    with pytest.raises(RuntimeError, match="already held"):
        env.act(ExtendedAction.parse(DRAG))
    env.user.mouse_event.assert_not_called()


def test_chord_partial_release_and_missing_capabilities():
    env = fake_windows()
    env.user.GetAsyncKeyState.side_effect = lambda vk: 0x8000 if vk == 83 else 0
    with pytest.raises(RuntimeError, match="already held"):
        env.act(ExtendedAction.parse({"kind": "chord", "keys": ["a", "s"], "duration_ms": 100}))
    env.user.keybd_event.assert_not_called()
    # A key may become held after preflight; release only the injected key.
    env.user.GetAsyncKeyState.side_effect = [0, 0, 0, 0x8000]
    with pytest.raises(RuntimeError, match="already held"):
        env.act(ExtendedAction.parse({"kind": "chord", "keys": ["a", "s"], "duration_ms": 100}))
    assert [c.args for c in env.user.keybd_event.call_args_list] == [(65, 0, 0, 0), (65, 0, 2, 0)]
    with pytest.raises(ValueError):
        ActionCapabilities(("a",), ("drag",))


def test_legacy_tools_and_skills_cannot_propose_extended_actions(tmp_path):
    from cvplay.core import Skill
    class Game(DemoGame):
        action_capabilities = CAPS
        def act(self, action):
            pytest.fail("must not execute an extended Python tool proposal")
    action = ExtendedAction.parse(HOLD)
    with pytest.raises(ValueError, match="legacy"):
        Skill(.5, .5, (1, 2, 3), 0, action)
    tool = Mock()
    tool.describe.return_value = {}
    tool.propose.return_value = action
    with pytest.raises(ValueError, match="key-only"):
        run_episode(Game(), Profile(tmp_path), None, "goal", tool=tool)



def test_all_pressed_keys_are_released_even_if_one_release_raises():
    env = fake_windows()
    env.user.keybd_event.side_effect = [None, None, OSError("release failed"), None]
    with pytest.raises(OSError, match="release failed"):
        env.act(ExtendedAction.parse({"kind": "chord", "keys": ["a", "s"], "duration_ms": 100}))
    assert [c.args for c in env.user.keybd_event.call_args_list] == [(65, 0, 0, 0), (83, 0, 0, 0), (83, 0, 2, 0), (65, 0, 2, 0)]
    assert env._stopped.is_set()


def test_drag_preflight_rejects_obstruction_before_mouse_down():
    env = fake_windows()
    env.user.GetAncestor.side_effect = [env.hwnd, 99]
    with pytest.raises(RuntimeError, match="authorized game"):
        env.act(ExtendedAction.parse(DRAG))
    env.user.SetCursorPos.assert_not_called()
    env.user.mouse_event.assert_not_called()


def test_click_detects_cursor_displacement_and_releases_button():
    env = fake_windows()
    env._wait.side_effect = lambda *a, **k: setattr(env, "_cursor", lambda: (900, 900))
    with pytest.raises(RuntimeError, match="Cursor or pointer target changed"):
        env.act(ExtendedAction.parse({"kind": "click", "point": [.5, .5], "button": "left"}))
    assert [c.args[0] for c in env.user.mouse_event.call_args_list] == [2, 4]


def test_window_identity_and_owner_thread_guards():
    from concurrent.futures import ThreadPoolExecutor

    env = fake_windows()
    env._check = WindowsGame._check.__get__(env)
    env.user.GetForegroundWindow.return_value = env.hwnd
    env.user.IsIconic.return_value = False
    env._window_identity = (10, 20)
    env._identity = Mock(return_value=(10, 21))
    with pytest.raises(RuntimeError, match="identity changed"):
        env._check()
    env._identity.return_value = (10, 20)
    env._check()
    env._watcher = None
    env._dpi_previous = None
    env._lease = 42
    env.kernel = Mock()
    with ThreadPoolExecutor(max_workers=1) as pool:
        with pytest.raises(RuntimeError, match="owner thread"):
            pool.submit(env.act, Action("s")).result()
        with pytest.raises(RuntimeError, match="owner thread"):
            pool.submit(env.close).result()
    assert not env._closed.is_set() and env._lease == 42
    env.kernel.CloseHandle.assert_not_called()
    env.close()
    env.kernel.CloseHandle.assert_called_once_with(42)


def test_final_freshness_check_after_capability_read(tmp_path, monkeypatch):
    import cvplay.engine as engine

    clock = [100.0]
    monkeypatch.setattr(engine.time, "monotonic", lambda: clock[0])

    class Game(DemoGame):
        reads = 0
        @property
        def action_capabilities(self):
            self.reads += 1
            if self.reads == 2:
                clock[0] += 2
            return CAPS
        def act(self, action):
            pytest.fail("must not dispatch stale action")

    model = Mock()
    model.decide_action.return_value = Decision(ExtendedAction.parse(HOLD))
    with pytest.raises(RuntimeError, match="Stale observation"):
        run_episode(Game(), Profile(tmp_path), model, "goal", max_age=1)


def test_impossible_keyboard_capabilities_rejected():
    with pytest.raises(ValueError, match="capabilities"):
        ActionCapabilities((), ("hold",))
    with pytest.raises(ValueError, match="capabilities"):
        ActionCapabilities(("a",), ("chord",))
