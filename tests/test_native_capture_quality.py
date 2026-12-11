from dataclasses import replace
from unittest.mock import Mock
import pytest
from PIL import Image,ImageDraw
from cvplay.capture_quality import capture_quality
from cvplay.windows import WindowsGame
from cvplay.core import Action
from test_actions import fake_windows


def test_quality_distinguishes_blank_and_static_content():
    im=Image.new("RGB",(200,100),(28,27,34))
    assert capture_quality(im)["reason"]=="uniform"
    ImageDraw.Draw(im).rectangle((0,0,9,9),fill="white")
    assert capture_quality(im)["suspect"]
    ImageDraw.Draw(im).rectangle((30,30,100,60),fill="red")
    assert not capture_quality(im)["suspect"]
    assert capture_quality(im)==capture_quality(im.copy())


def setup_capture(monkeypatch,blank=False,preview=False):
    from cvplay import windows
    env=fake_windows()
    env._check_capture_area=WindowsGame._check_capture_area.__get__(env)
    env.user.GetWindow.return_value=None
    env._capture_only=preview
    env._capture_diagnostics=None
    im=Image.new("RGB",(200,100),"black")
    if not blank:
        ImageDraw.Draw(im).rectangle((40,10,140,80),fill="blue")
    grab=Mock(return_value=im)
    monkeypatch.setattr(windows.ImageGrab,"grab",grab)
    return env,grab


def test_keyboard_client_capture_has_geometry(monkeypatch):
    env,grab=setup_capture(monkeypatch)
    env._pointer=False
    obs=env.observe()
    assert obs.geometry==(-100,50,100,150)
    assert env.capture_diagnostics()["backend"]=="pillow-client-desktop"
    assert not env.capture_diagnostics()["quality"]["suspect"]
    grab.assert_called_once_with(bbox=obs.geometry,all_screens=True)


def test_blank_capture_blocks_gameplay_but_preview_reports(monkeypatch):
    env,grab=setup_capture(monkeypatch,blank=True)
    with pytest.raises(RuntimeError,match="suspect blank"):
        env.observe()
    assert env.capture_diagnostics()["quality"]["suspect"]
    env._capture_only=True
    assert env.observe().geometry==env._geometry
    with pytest.raises(RuntimeError,match="Capture-only"):
        env.act(Action("a"))
    env.user.keybd_event.assert_not_called()


def test_obstruction_and_geometry_change_fail_closed(monkeypatch):
    env,grab=setup_capture(monkeypatch)
    env.user.GetAncestor.return_value=99
    with pytest.raises(RuntimeError,match="obstructed"):
        env.observe()
    grab.assert_not_called()
    env.user.GetAncestor.return_value=env.hwnd
    env._client_geometry.side_effect=[(-100,50,100,150),(0,0,200,100)]
    with pytest.raises(RuntimeError,match="geometry changed"):
        env.observe()


def test_keyboard_geometry_rechecked_before_dispatch():
    env=fake_windows()
    env._client_geometry.return_value=(0,0,200,100)
    with pytest.raises(RuntimeError,match="geometry changed"):
        env.act(Action("a"))
    env.user.keybd_event.assert_not_called()


def test_small_topmost_overlap_not_missed_by_sample_grid(monkeypatch):
    import ctypes
    from ctypes import wintypes
    env,grab=setup_capture(monkeypatch)
    env.user.GetWindow.side_effect=[99,None]
    env.user.IsWindowVisible.return_value=True
    env.user.IsIconic.return_value=False
    def rect(hwnd,ptr):
        r=ctypes.cast(ptr,ctypes.POINTER(wintypes.RECT)).contents
        r.left,r.top,r.right,r.bottom=-90,60,-80,70
        return True
    env.user.GetWindowRect.side_effect=rect
    with pytest.raises(RuntimeError,match="obstructed"):
        env.observe()
    grab.assert_not_called()
    assert env._geometry is None
