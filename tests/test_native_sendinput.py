import ctypes
from unittest.mock import Mock
import pytest
from cvplay.win_input import Input,keyboard,mouse,dispatch
from cvplay.windows import WindowsGame
from cvplay.core import Action
from test_actions import fake_windows


def test_sendinput_abi_and_exact_event_count():
    assert ctypes.sizeof(Input)==(40 if ctypes.sizeof(ctypes.c_void_p)==8 else 28)
    user=Mock()
    seen=[]
    def send(n,ptr,size):
        event=ctypes.cast(ptr,ctypes.POINTER(Input)).contents
        seen.append((n,size,event.type,event.ki.wVk,event.ki.dwFlags))
        return 1
    user.SendInput.side_effect=send
    dispatch(user,keyboard(65,2))
    assert seen==[(1,ctypes.sizeof(Input),1,65,2)]
    user.SendInput.side_effect=None
    user.SendInput.return_value=0
    with pytest.raises(RuntimeError,match="rejected"):
        dispatch(user,mouse(0x800,(-120)&0xffffffff))


def test_rejected_sendinput_latches_stop_and_reports_counts():
    env=fake_windows()
    # Exercise the production wrapper instead of the legacy mock adapter.
    env._key_event=WindowsGame._key_event.__get__(env)
    env.user.SendInput.side_effect=[0,1]
    with pytest.raises(RuntimeError,match="rejected"):
        env.act(Action("a"))
    assert env._stopped.is_set()
    row=env.dispatch_diagnostics()
    assert row["attempted_events"]==2
    assert row["accepted_events"]==1 and row["rejected_events"]==1
    assert row["completed"] is False and row["game_delivery_verified"] is False


def test_successful_sendinput_not_game_delivery():
    env=fake_windows()
    env._key_event=WindowsGame._key_event.__get__(env)
    env.user.SendInput.return_value=1
    env.act(Action("a"))
    row=env.dispatch_diagnostics()
    assert row["completed"] and row["accepted_events"]==2
    assert not row["game_delivery_verified"]
