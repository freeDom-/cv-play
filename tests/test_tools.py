import json
import os
import subprocess
import sys
from contextlib import closing
from pathlib import Path
from unittest.mock import Mock

import pytest
from PIL import Image

from cvplay.core import Action, Observation
from cvplay.demo import DemoGame
from cvplay.engine import run_episode
from cvplay.models import OpenAIModel
from cvplay.sandbox import DockerSandbox, bounded_process, checked_source, load_frame, parse_proposal, payload
from cvplay.storage import Profile
from cvplay.tools import ApprovedTool, Fixture, ToolRegistry, load_fixtures

IMAGE = "sha256:" + "a" * 64
OTHER = "sha256:" + "b" * 64
SOURCE = "def decide(frame, allowed_keys):\n    return 's'\n"


def fixtures():
    game = DemoGame()
    result = []
    for seed, expected in ((0, "s"), (1, "d"), (2, "a")):
        game.reset(seed)
        result.append(Fixture(game.observe(), game.allowed_keys, expected))
    return result


def fake_sandbox(cases):
    sandbox = Mock(image=IMAGE)
    sandbox.propose.side_effect = lambda source, frame, keys: Action(cases[frame.digest])
    return sandbox


def test_tool_lifecycle_and_playback(tmp_path):
    p = Profile(tmp_path)
    registry = ToolRegistry(p)
    ident = registry.stage("sample", SOURCE)
    assert ident == registry.stage("sample", SOURCE)
    assert ident != registry.stage("sample", SOURCE + "# new version\n")
    with pytest.raises(ValueError, match="not approved"):
        registry.approved_source(ident, IMAGE)
    cases = fixtures()
    mapping = {f.frame.digest: f.expected for f in cases}
    game = DemoGame()
    for key in ("s", "d", "a"):
        mapping[game.observe().digest] = key
        game.act(Action(key))
    sandbox = fake_sandbox(mapping)
    report = registry.validate(ident, cases, sandbox)
    assert report["passed"]
    with pytest.raises(ValueError, match="not approved"):
        registry.approved_source(ident, IMAGE)
    registry.approve(ident, report["id"])
    registry = ToolRegistry(Profile(tmp_path))
    assert registry.approved_source(ident, IMAGE) == SOURCE
    with pytest.raises(ValueError, match="not approved"):
        registry.approved_source(ident, OTHER)
    result = run_episode(DemoGame(), p, None, "goal", tool=ApprovedTool(registry, ident, sandbox))
    assert result.terminal and result.reward == 3 and result.model_calls == 0 and result.tool_calls == 3
    events = [json.loads(line) for line in (p.root / "sessions" / result.session / "events.jsonl").read_text().splitlines()]
    assert next(e for e in events if e["event"] == "configuration")["tool"] == {"id": ident, "image": IMAGE}
    assert {e["source"] for e in events if e["event"] == "action_request"} == {"tool"}
    assert p.champion() == (None, [])
    registry.revoke(ident)
    with pytest.raises(ValueError, match="not approved"):
        registry.approved_source(ident, IMAGE)


def test_pending_and_failed_validation_cannot_approve(tmp_path):
    registry = ToolRegistry(Profile(tmp_path))
    ident = registry.stage("sample", SOURCE)
    cases = fixtures()
    sandbox = fake_sandbox({f.frame.digest: f.expected for f in cases})
    old = registry.validate(ident, cases, sandbox)
    registry.approve(ident, old["id"])
    def interrupted(*args):
        with pytest.raises(ValueError, match="latest"):
            registry.approve(ident, old["id"])
        with pytest.raises(ValueError, match="not approved"):
            registry.approved_source(ident, IMAGE)
        raise KeyboardInterrupt()
    sandbox.propose.side_effect = interrupted
    with pytest.raises(KeyboardInterrupt):
        registry.validate(ident, cases, sandbox)
    assert registry.reports(ident)[0]["pending"]
    sandbox.propose.side_effect = RuntimeError("tool failed")
    report = registry.validate(ident, cases, sandbox)
    assert not report["passed"] and len(report["results"]) == 1
    with pytest.raises(ValueError, match="latest"):
        registry.approve(ident, report["id"])
    with pytest.raises(ValueError, match="distinct"):
        registry.validate(ident, [cases[0], cases[0]], sandbox)
    with closing(registry.connect()) as db, db:
        db.execute("UPDATE tools SET source='modified' WHERE id=?", (ident,))
    with pytest.raises(RuntimeError, match="integrity"):
        registry.get(ident)


@pytest.mark.parametrize("raw", [b'{}', b'{"key":"f12"}', b'{"key":"a","other":1}', b'{"key":123}', b'[]'])
def test_invalid_proposal(raw):
    with pytest.raises(ValueError):
        parse_proposal(raw, ("s",))


def test_fixture_limits_and_payload(tmp_path):
    frame = tmp_path / "frame.png"
    Image.new("RGB", (5, 5), (1, 2, 3)).save(frame)
    obs = load_frame(frame)
    encoded = json.loads(payload(SOURCE, obs, ("s",)))
    assert encoded["frame"]["width"] == 5
    assert parse_proposal(b'{"key":null}', ("s",)) is None
    with pytest.raises(ValueError):
        checked_source(" " * 40000)
    manifest = tmp_path / "fixtures.json"
    case = dict(frame="frame.png", keys=["s"], expected="s")
    manifest.write_text(json.dumps([case, case | {"frame": "../other.png"}]))
    with pytest.raises(ValueError, match="inside"):
        load_fixtures(manifest)
    manifest.write_text(json.dumps([case, case | {"keys": ["f12"]}]))
    with pytest.raises(ValueError, match="reserved"):
        load_fixtures(manifest)
    manifest.write_text(json.dumps([case, case | {"expected": None}]))
    assert len(load_fixtures(manifest)) == 2


def test_model_generation_is_staged_not_executed(monkeypatch, tmp_path):
    model = OpenAIModel("http://localhost:8080/v1", "test")
    source = "raise RuntimeError('must never execute on host')"
    monkeypatch.setattr(model, "_chat", lambda *a: {"source": source})
    registry = ToolRegistry(Profile(tmp_path))
    ident = registry.stage("generated", model.generate_tool(DemoGame().observe(), ("s",), [], "goal"))
    assert registry.get(ident) == source
    assert registry.list()[0]["approved_validation"] is None
    monkeypatch.setattr(model, "_chat", lambda *a: {"source": source, "extra": True})
    with pytest.raises(ValueError, match="Invalid generated"):
        model.generate_tool(DemoGame().observe(), ("s",), [], "goal")


def test_docker_fail_closed_and_command(monkeypatch):
    monkeypatch.setattr(Path, "is_socket", lambda self: False)
    with pytest.raises(RuntimeError, match="no fallback"):
        DockerSandbox(IMAGE)
    with pytest.raises(ValueError, match="immutable"):
        DockerSandbox("python:latest")
    sandbox = DockerSandbox.__new__(DockerSandbox)
    sandbox.image = IMAGE
    args = sandbox.create_args("test")
    assert {"--network=none", "--read-only", "--cap-drop=ALL", "--user=65534:65534", "--pull=never",
            "--pids-limit=16", "--memory=128m", "--memory-swap=128m", "--security-opt=no-new-privileges:true"} <= set(args)
    assert not any(a.startswith(("--mount", "--volume", "--privileged", "--device")) for a in args)


@pytest.mark.skipif(sys.platform != "linux", reason="Linux pipe selectors")
def test_bounded_process():
    env = {"PATH": os.defpath}
    assert bounded_process([sys.executable, "-c", "import sys; print(sys.stdin.read())"], b"test", 2, env=env) == b"test\n"
    with pytest.raises(RuntimeError, match="output limit"):
        bounded_process([sys.executable, "-c", "print('a'*100000)"], b"", 2, env=env)
    with pytest.raises(TimeoutError):
        bounded_process([sys.executable, "-c", "import time; time.sleep(10)"], b"", .1, env=env)


@pytest.mark.skipif(not os.environ.get("CVPLAY_TEST_IMAGE"), reason="Docker integration requires explicit test image")
def test_real_docker_isolation_and_cleanup(tmp_path, monkeypatch):
    # Integration only: no user files or secrets are passed to the container.
    sentinel = tmp_path / "cvplay-host-sentinel"
    sentinel.write_text("private-test-value")
    monkeypatch.setenv("CV_PLAY_API_KEY", "test-secret")
    sandbox = DockerSandbox(os.environ["CVPLAY_TEST_IMAGE"], timeout=5)
    frame = Observation.from_image(Image.new("RGB", (1, 1)))
    code = f'''def decide(frame, allowed_keys):
    import os, socket
    assert os.getuid() == 65534
    assert not os.path.exists({str(sentinel)!r})
    assert 'CV_PLAY_API_KEY' not in os.environ
    assert not os.path.exists('/var/run/docker.sock')
    assert set(os.listdir('/sys/class/net')) <= {{'lo'}}
    try:
        open('/tmp/cvplay-test', 'w').close()
    except OSError:
        pass
    else:
        raise AssertionError('writable root')
    status = open('/proc/self/status').read()
    assert 'NoNewPrivs:\\t1' in status and 'Seccomp:\\t2' in status
    assert 'CapEff:\\t0000000000000000' in status
    return 's'
'''
    assert sandbox.propose(code, frame, ("s",)) == Action("s")
    for code in ("def decide(frame, keys):\n    while True: pass", "def decide(frame, keys):\n    print('x'*1000000)\n    return 's'", "def decide(frame, keys):\n    return 'f12'"):
        with pytest.raises((RuntimeError, ValueError, TimeoutError, subprocess.TimeoutExpired)):
            sandbox.propose(code, frame, ("s",))
    containers = sandbox._control("ps", "-a", "--filter", "name=cvplay-tool-", "--format", "{{.Names}}")
    assert not containers.strip()


@pytest.mark.skipif(not os.environ.get("CVPLAY_TEST_IMAGE"), reason="Docker integration requires explicit test image")
def test_real_docker_tool_lifecycle(tmp_path):
    sandbox = DockerSandbox(os.environ["CVPLAY_TEST_IMAGE"])
    profile = Profile(tmp_path)
    registry = ToolRegistry(profile)
    source = """def decide(frame, allowed_keys):
    import base64
    rgb = base64.b64decode(frame['rgb'])
    width, height = frame['width'], frame['height']
    index = (height // 2 * width + width // 2) * 3
    return {(220, 40, 40): 's', (40, 180, 60): 'd', (40, 80, 220): 'a'}.get(tuple(rgb[index:index+3]))
"""
    ident = registry.stage("reference", source)
    report = registry.validate(ident, fixtures(), sandbox)
    assert report["passed"], report
    registry.approve(ident, report["id"])
    result = run_episode(DemoGame(), profile, None, "goal", tool=ApprovedTool(registry, ident, sandbox), max_age=120)
    assert result.reward == 3 and result.terminal and result.tool_calls == 3 and result.model_calls == 0
