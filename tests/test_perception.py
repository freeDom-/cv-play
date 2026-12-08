import pytest
from PIL import Image, ImageDraw
from cvplay.core import Observation
from cvplay.perception import LocalPerception, Scene, SceneIndex, similarity


def frame(offset=0, scale=1, distractor=False):
    im = Image.new("RGB", (320*scale, 240*scale), (10, 10, 10))
    d = ImageDraw.Draw(im)
    for x,y,color in [(40+offset, 40, "red"), (140+offset, 100, "blue")]:
        d.rectangle((x*scale,y*scale,(x+39)*scale,(y+39)*scale), fill=color)
    if distractor:
        d.rectangle((250*scale, 170*scale, 279*scale, 199*scale), fill="green")
    return Observation.from_image(im)


def test_local_scene_retrieval():
    detector = LocalPerception()
    a = detector.perceive(frame())
    b = detector.perceive(frame(20, 2, True))
    assert len(a.objects) == 2
    assert len(b.objects) == 3
    assert similarity(a,b) >= .7
    assert any(r["relation"] == "left_of" for r in a.describe()["relationships"])
    index = SceneIndex()
    index.add(a)
    assert index.search(b)[0][1] == a


def test_model_scene_strict_schema():
    base = dict(label="player", point=[.1,.2], area=.05, confidence=.9, color=None)
    scene = Scene.parse({"objects":[base]}, "a"*64, "multimodal")
    assert scene.objects[0].label == "player"
    for patch in (dict(confidence=float("nan")), dict(point=[2,0]), dict(label="do something!"),
                  dict(action="a"), dict(color=[0,0,256])):
        with pytest.raises(ValueError):
            Scene.parse({"objects":[dict(base, **patch)]}, "a"*64, "multimodal")
    with pytest.raises(ValueError):
        Scene.parse({"objects":[base]*33}, "a"*64, "multimodal")


def test_ambiguous_duplicates_do_not_match():
    obj = dict(label="enemy", point=[.2,.3], area=.05, confidence=.9, color=None)
    a = Scene.parse({"objects":[obj,obj]}, "a"*64, "multimodal")
    assert similarity(a,a) == 0


def test_low_confidence_does_not_match():
    obj = dict(label="enemy", point=[.2,.3], area=.05, confidence=.2, color=None)
    a = Scene.parse({"objects":[obj]}, "a"*64, "multimodal")
    assert similarity(a,a) == 0


def test_color_invariant_labeled_matching():
    obj = dict(label="player", point=[.2,.3], area=.05, confidence=.9, color=[255,0,0])
    a = Scene.parse({"objects":[obj]}, "a"*64, "multimodal")
    b = Scene.parse({"objects":[dict(obj, point=[.4,.5], color=[0,0,255])]}, "b"*64, "multimodal")
    assert similarity(a,b) == 0
    assert similarity(a,b,ignore_color=True) == 1
    assert a.describe()["confidence_kind"] == "unverified_model_estimate"


def test_invalid_direct_constructors():
    from cvplay.perception import VisualObject
    with pytest.raises(ValueError):
        VisualObject("player", (0,0), 10**400, .9)
    with pytest.raises(ValueError):
        Scene("bad", "multimodal", ())


def test_model_perception_parses_response(monkeypatch):
    from cvplay.models import OpenAIModel
    model = OpenAIModel("http://127.0.0.1:1234/v1", "test")
    obs = frame()
    monkeypatch.setattr(model, "_chat", lambda *args: {"objects":[dict(
        label="player", point=[.1,.2], area=.05, confidence=.9, color=None)]})
    assert model.perceive(obs).frame == obs.digest
    monkeypatch.setattr(model, "_chat", lambda *args: {"action":"a"})
    with pytest.raises(ValueError):
        model.perceive(obs)


def test_cli_requires_explicit_remote_authorization(tmp_path, capsys):
    import json
    from cvplay.cli import main
    path = tmp_path / "frame.png"
    path.write_bytes(frame().png)
    with pytest.raises(SystemExit) as exc:
        main(["perceive", str(path), "--endpoint", "http://127.0.0.1:1234/v1", "--model", "test"])
    assert exc.value.code == 2
    main(["perceive", str(path)])
    assert json.loads(capsys.readouterr().out)["scene"]["backend"] == "local-regions"
