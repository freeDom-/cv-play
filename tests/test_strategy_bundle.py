from dataclasses import FrozenInstanceError, replace
from hashlib import sha256
import json
import socket

import pytest
from PIL import Image, ImageDraw

from cvplay.actions import ActionCapabilities
from cvplay.core import Action, Observation, Skill
from cvplay.reactive import propose
from cvplay.storage import canonical
from cvplay.strategy_bundle import MAX_BYTES, StrategyScope, compile_bundle, load_bundle, read_bundle


CAPS = ActionCapabilities(("enter",), ("click",), ("left",))
SCOPE = StrategyScope("menu-demo", "local-test", "windows", (64, 48), CAPS, (0, 0, 1, 1))
TAP = Skill(.5, .5, (255, 0, 0), 0, Action("enter"))
CLICK = Skill.parse({
    "schema_version": 4,
    "target": {"color": [0, 0, 7], "min_cells": 3, "max_cells": 384},
    "action": {"kind": "click", "button": "left"},
})


def _load(data, scope=SCOPE):
    return load_bundle(data, expected_digest=sha256(data).hexdigest(), expected_scope=scope)


def test_compile_is_content_addressed_and_immutable():
    skills = [TAP, CLICK]
    bundle = compile_bundle(SCOPE, skills)
    assert bundle == compile_bundle(SCOPE, tuple(skills))
    assert bundle.digest == sha256(bundle.data).hexdigest()
    assert compile_bundle(SCOPE, list(reversed(skills))).digest != bundle.digest
    skills.clear()
    assert _load(bundle.data) == bundle and bundle.skills == (TAP, CLICK)
    bundle.scope.to_dict()["capabilities"]["keys"].clear()
    assert bundle.scope.capabilities.keys == ("enter",)
    with pytest.raises(FrozenInstanceError):
        bundle.data = b"changed"


def test_read_only_offline_consumer_can_propose_or_abstain(tmp_path, monkeypatch):
    bundle = compile_bundle(SCOPE, [TAP, CLICK])
    path = tmp_path / "strategy.json"
    path.write_bytes(bundle.data)
    stamp = path.stat().st_mtime_ns

    def unexpected_network(*args, **kwargs):
        pytest.fail("strategy loading or proposal attempted to initialize a socket")

    with monkeypatch.context() as m:
        m.setattr(socket, "socket", unexpected_network)
        loaded = read_bundle(path, expected_digest=bundle.digest, expected_scope=SCOPE)
        blank = Image.new("RGB", SCOPE.image_size, (0, 0, 0))
        assert propose(Observation.from_image(blank), loaded.skills, CAPS) is None
        image = blank.copy()
        ImageDraw.Draw(image).rectangle((14, 14, 26, 26), fill=(0, 0, 255))
        decision = propose(Observation.from_image(image), loaded.skills, CAPS)
        assert decision.kind == "click" and decision.button == "left"
        image.putpixel((32, 24), (255, 0, 0))
        assert propose(Observation.from_image(image), loaded.skills, CAPS) is None
    assert path.read_bytes() == bundle.data and path.stat().st_mtime_ns == stamp
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("change", [
    {"game": "other-game"}, {"profile": "other-profile"}, {"environment": "x11"},
    {"image_size": (64, 49)}, {"capture_region": None},
    {"capabilities": ActionCapabilities(("enter", "space"), ("click",), ("left",))},
])
def test_load_rejects_mismatched_runtime_scope(change):
    original = compile_bundle(SCOPE, [TAP])
    with pytest.raises(ValueError, match="scope mismatch"):
        _load(original.data, replace(SCOPE, **change))


def test_rejects_unknown_encoder_bad_digest_and_rehashed_permission_change():
    with pytest.raises(ValueError, match="encoder"):
        replace(SCOPE, encoder="other-v1")
    original = compile_bundle(SCOPE, [TAP])
    with pytest.raises(ValueError, match="digest mismatch"):
        load_bundle(original.data + b" ", expected_scope=SCOPE, expected_digest=original.digest)
    with pytest.raises(ValueError, match="pinned"):
        load_bundle(original.data, expected_scope=SCOPE, expected_digest=None)
    raw = json.loads(original.data)
    raw["skills"][0]["key"] = "space"
    with pytest.raises(ValueError, match="allowlist"):
        _load(canonical(raw).encode())


def test_rejects_unknown_schema_duplicate_fields_noncanonical_and_size(tmp_path):
    original = compile_bundle(SCOPE, [TAP])
    raw = json.loads(original.data)
    for fields in ({"schema_version": True}, {"format": "remote-v1"}, {"artifact_path": "../../model"}):
        with pytest.raises(ValueError, match="schema"):
            _load(canonical(raw | fields).encode())
    with pytest.raises(ValueError, match="Duplicate"):
        _load(original.data[:-1] + b',"schema_version":1}')
    with pytest.raises(ValueError, match="canonical"):
        _load(original.data + b" ")
    path = tmp_path / "oversized.json"
    path.write_bytes(b"0" * (MAX_BYTES + 1))
    with pytest.raises(ValueError, match="size"):
        read_bundle(path, expected_digest=original.digest, expected_scope=SCOPE)
    with pytest.raises(ValueError, match="regular"):
        read_bundle(tmp_path, expected_digest=original.digest, expected_scope=SCOPE)
