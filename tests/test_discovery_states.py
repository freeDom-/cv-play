from contextlib import closing
from io import BytesIO
import json
import sqlite3
import subprocess
import sys

import pytest
from PIL import Image

from cvplay.discovery_evidence import import_recording
from cvplay.discovery_states import _insert, _lookup, _row, _schema, index_session, query_image
from test_discovery_evidence import sample


def png(color):
    data = BytesIO()
    Image.new("RGB", (20, 20), color).save(data, format="PNG")
    return data.getvalue()


def cli(profile, *args):
    out = subprocess.run([sys.executable, "-m", "cvplay.cli", "--profile", str(profile), *args],
                         check=True, text=True, capture_output=True)
    return json.loads(out.stdout)


def test_cli_restarts_abstains_for_same_pixels_after_action(tmp_path):
    profile, rec, green = sample(tmp_path)
    import_recording(tmp_path, rec.id, "game")
    view = cli(tmp_path, "discovery-state-index", rec.id)
    assert view["inserted"] == 3
    assert cli(tmp_path, "discovery-state-index", rec.id)["status"] == "already_indexed"
    red = next(path for path in rec.path.glob("*.png") if path.name != green)
    assert cli(tmp_path, "discovery-state-query", rec.id, str(red))["status"] == "ambiguous"
    green_view = cli(tmp_path, "discovery-state-query", rec.id, str(rec.path / green))
    assert green_view["status"] == "exact" and green_view["authority"] == "descriptive_only"
    exact = cli(tmp_path, "discovery-state-query", rec.id, str(red),
                "--context", green_view["match"]["context"])
    assert exact["status"] == "exact" and exact["match"]["ordinal"] == 3
    assert query_image(tmp_path, rec.id, png("white"))["status"] == "unknown"


def test_scope_and_integrity(tmp_path):
    _, first, first_green = sample(tmp_path)
    _, second, _ = sample(tmp_path, passive=False)
    for rec, game in ((first, "first"), (second, "second")):
        import_recording(tmp_path, rec.id, game)
    assert index_session(tmp_path, first.id)["scope"] != index_session(tmp_path, second.id)["scope"]
    with pytest.raises(ValueError, match="capture scope"):
        query_image(tmp_path, first.id, _square_png(24))
    (first.path / first_green).write_bytes(png("blue"))
    with pytest.raises(ValueError, match="hash mismatch"):
        index_session(tmp_path, first.id)
    assert not query_image(tmp_path, second.id, png("green"), context="f" * 64)["match"]


def _square_png(size):
    data = BytesIO()
    Image.new("RGB", (size, size)).save(data, format="PNG")
    return data.getvalue()


def test_index_capacity_rolls_back(tmp_path, monkeypatch):
    profile, rec, _ = sample(tmp_path)
    import_recording(tmp_path, rec.id, "game")
    monkeypatch.setattr("cvplay.discovery_states.MAX_STATES", 1)
    with pytest.raises(ValueError, match="capacity reached"):
        index_session(tmp_path, rec.id)
    with closing(profile.connect()) as db:
        assert db.execute("SELECT 1 FROM sqlite_master WHERE name='discovery_state_v1'").fetchone() is None


def test_candidate_bands_verify_distance_and_overflow(monkeypatch):
    with closing(sqlite3.connect(":memory:")) as db:
        _schema(db)
        rgb = bytes(192)
        bits = 0x1212484878780101
        exact = "a" * 64
        _insert(db, [_row("scope", exact, "0" * 64, (bits, rgb), "s", 0)])
        # Three separate bands change but the fourth still finds the candidate.
        near = bits ^ 0x0001000100010000
        assert _lookup(db, "scope", "b" * 64, (near, rgb))["status"] == "perceptual"
        assert _lookup(db, "scope", "b" * 64, (near, bytes([255]) * 192))["status"] == "unknown"
        assert _lookup(db, "other", exact, (bits, rgb))["status"] == "unknown"
        _insert(db, [_row("scope", "c" * 64, "0" * 64, (bits, rgb), "s", 0)])
        assert _lookup(db, "scope", "b" * 64, (near, rgb))["status"] == "ambiguous"
        monkeypatch.setattr("cvplay.discovery_states.MAX_CANDIDATES", 1)
        assert _lookup(db, "scope", "b" * 64, (near, rgb))["status"] == "candidate_budget"
        assert _lookup(db, "scope", exact, (bits, rgb))["status"] == "exact"


def test_shifted_widget_is_candidate_not_action_authority(tmp_path):
    from PIL import ImageDraw
    from cvplay.actions import ActionCapabilities
    from cvplay.core import Observation
    from cvplay.storage import Profile, Recording

    def scene(x):
        image = Image.new("RGB", (100, 100), (20, 20, 20))
        ImageDraw.Draw(image).rectangle((x, 30, x+17, 45), fill=(220, 220, 220))
        return Observation.from_image(image)

    profile = Profile(tmp_path)
    profile.bind_environment("windows")
    rec = Recording(tmp_path)
    rec.event("session_context", environment="windows", mode="explore")
    rec.event("configuration", mode="hybrid", action_capabilities=ActionCapabilities(("a",)).describe())
    original = scene(20)
    rec.event("initial_observation", frame=rec.frame(original))
    rec.event("session_end", steps=0, stop="deadline")
    import_recording(tmp_path, rec.id, "menu")
    index_session(tmp_path, rec.id)
    answer = query_image(tmp_path, rec.id, scene(22).png)
    assert answer["status"] == "perceptual" and answer["match"]["sha256"] == original.digest
    assert answer["authority"] == "descriptive_only"
