from io import BytesIO
from unittest.mock import Mock

import pytest
from PIL import Image, ImageDraw

from cvplay.actions import ActionCapabilities, ExtendedAction
from cvplay.capture_region import validate_region, parse_region, region_geometry, region_point
from cvplay.core import Action, Skill
from cvplay.native_hybrid import run_native_hybrid
from cvplay.storage import Profile
from cvplay import windows
from test_actions import fake_windows


@pytest.mark.parametrize("region",[(0,0,0,1),(0,0,1,.01),(-.1,0,1,1),
                                    (0,0,1,float("nan")),(False,0,1,1),[0,0,1],"0,0,1,1"])
def test_invalid_region(region):
    with pytest.raises(ValueError):
        validate_region(region)


def test_normalized_region_survives_move_and_resize():
    region=parse_region("0.25,0.2,0.75,0.8")
    assert region_geometry((-100,50,100,150),region)==(-50,70,50,130)
    assert region_geometry((100,100,500,300),region)==(200,140,400,260)
    assert region_point((-50,70,50,130),(0,0))==(-50,70)
    assert region_point((-50,70,50,130),(1,1))==(49,129)


def test_native_capture_only_reads_region_and_maps_drag(monkeypatch):
    env=fake_windows()
    env._capture_region=(.25,.2,.75,.8)
    image=Image.new("RGB",(100,60),"red")
    ImageDraw.Draw(image).rectangle((25,15,74,44),fill="blue")
    grab=Mock(return_value=image)
    monkeypatch.setattr(windows.ImageGrab,"grab",grab)
    obs=env.observe()
    grab.assert_called_once_with(bbox=(-50,70,50,130),all_screens=True)
    assert obs.geometry==(-100,50,100,150)  # Keep full-client geometry for safety.
    with Image.open(BytesIO(obs.png)) as frame:
        assert frame.size==(100,60)
    assert env.capture_diagnostics()["capture_geometry"]==(-50,70,50,130)
    assert all(call.args==((-100,50,100,150),) for call in env._check_capture_area.call_args_list)
    env.act(ExtendedAction.parse({"kind":"drag","point":[0,0],"end":[1,1],"button":"left","duration_ms":100}))
    assert env.user.SetCursorPos.call_args_list[0].args==(-50,70)
    assert env.user.SetCursorPos.call_args_list[-1].args==(49,129)
    env.user.mouse_event.reset_mock()
    env._client_geometry.return_value=(0,0,200,100)
    with pytest.raises(RuntimeError,match="geometry"):
        env.act(ExtendedAction.parse({"kind":"click","point":[.5,.5],"button":"left"}))
    env.user.mouse_event.assert_not_called()


def test_blank_crop_fails_closed(monkeypatch):
    env=fake_windows()
    env._capture_region=(.25,.2,.75,.8)
    monkeypatch.setattr(windows.ImageGrab,"grab",Mock(return_value=Image.new("RGB",(100,60),"black")))
    with pytest.raises(RuntimeError,match="suspect blank"):
        env.observe()
    assert env._geometry is None
    assert env._observed_region is None


def test_cropped_catalog_is_rejected_before_backend(tmp_path):
    with pytest.raises(ValueError,match="full-frame"):
        run_native_hybrid(Profile(tmp_path),1,ActionCapabilities(("a",)),
                          [Skill(.5,.5,(0,0,0),0,Action("a"))],
                          goal="test",authorize=True,capture_region=(.1,.1,.9,.9))
