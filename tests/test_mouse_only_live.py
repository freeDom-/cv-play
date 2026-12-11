import pytest
from cvplay.cli import main
from cvplay.actions import ActionCapabilities, ExtendedAction
from cvplay.core import Action, Skill
from cvplay.reactive import freeze


@pytest.mark.parametrize("command", ["live", "hybrid-live", "reactive-live"])
def test_empty_native_scope_rejected_before_backend(tmp_path, capsys, command):
    extra = ["--goal", "Test"] if command != "reactive-live" else ["--skills", str(tmp_path / "catalog.json")]
    with pytest.raises(SystemExit) as exc:
        main(["--profile", str(tmp_path / "profile"), command, "--hwnd", "1", "--authorize", *extra])
    assert exc.value.code == 2
    assert "At least one input capability is required" in capsys.readouterr().err


def test_pointer_only_hybrid_cli(tmp_path, monkeypatch):
    from cvplay import native_hybrid, cli
    calls=[]
    monkeypatch.setattr(native_hybrid, "supported", lambda: True)
    monkeypatch.setattr(cli.time, "sleep", lambda _: None)
    def run(profile, hwnd, caps, skills, **kwargs):
        calls.append(caps)
        return {"actions": 0}
    monkeypatch.setattr(native_hybrid, "run_native_hybrid", run)
    main(["--profile", str(tmp_path / "profile"), "hybrid-live", "--hwnd", "1",
          "--goal", "Test", "--actions", "click,drag", "--buttons", "left", "--authorize"])
    assert calls == [ActionCapabilities((), ("click", "drag"), ("left",))]


def test_pointer_catalog_scope():
    caps=ActionCapabilities((), ("click",), ("left",))
    skill=Skill.parse({"schema_version":3,"all":[{"x":0.5,"y":0.5,"rgb":[1,2,3],"tolerance":0}],
                      "action":{"kind":"click","point":[0.5,0.5],"button":"left"}})
    assert freeze([skill],caps)==(skill,)
    with pytest.raises(ValueError):
        caps.authorize(Action("a"))
    with pytest.raises(ValueError):
        ActionCapabilities(("f12",), ("click",), ("left",))
