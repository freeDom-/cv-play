import json
import time
from io import BytesIO
from urllib.error import HTTPError

from cvplay.core import Action, Skill
from cvplay.hybrid import run_hybrid
from cvplay.live_diagnostics import build_revision
from cvplay.models import OpenAIModel
from test_hybrid import Game
from test_reasoning_gateway import completion, frame, mock_responses


def test_pending_model_monitors_at_lower_rate_and_recaptures_before_dispatch():
    env=Game()
    def slow(obs):
        time.sleep(.35)
        return Action("a")
    report=run_hybrid(env,(),slow,seconds=3,interval_ms=10,max_age_ms=1000,
                      max_reasoning_age_ms=3000,max_requests=1,reasoning_capture_ms=500)
    assert report["reasoning_actions"]==1 and env.closed
    assert report["reasoning_wait_skips"]>0
    captures=report["session_telemetry"]["captures"]
    assert captures["capture"]<=5
    assert captures["recapture"]==1


def test_local_catalog_not_throttled():
    env=Game()
    skill=Skill(.5,.5,(255,0,0),0,Action("a"))
    report=run_hybrid(env,[skill],lambda obs:None,seconds=1,max_age_ms=500,
                      reasoning_capture_ms=500)
    assert report["local_actions"]==1
    assert "reasoning_wait_skips" not in report


def test_http_attempts_correlate_retries_and_redact_provider_text(monkeypatch):
    model=OpenAIModel("http://localhost:1234/v1","test",api_key="PRIVATE_KEY",
                      structured_json_mode="auto",retries=1)
    mock_responses(monkeypatch,model,[
        HTTPError(model.url,502,"PRIVATE_ERROR",{},BytesIO()),completion('{"key":"a"}')])
    assert model.decide(frame(),("a",),[],"test").action==Action("a")
    telemetry=model.telemetry()
    attempts=telemetry["http_attempts"]
    assert attempts["started"]==attempts["completed"]==2
    assert [row["kind"] for row in attempts["recent"]]==["http","success"]
    assert attempts["recent"][0]["status"]==502
    assert all(row["elapsed_ms"]>=0 for row in attempts["recent"])
    assert telemetry["recent_completions"][-1]["first_attempt"]==1
    assert telemetry["recent_completions"][-1]["attempts"]==2
    assert "PRIVATE" not in json.dumps(telemetry) and "scratchpad" not in json.dumps(telemetry)


def test_build_revision_uses_only_validated_metadata(tmp_path,monkeypatch):
    monkeypatch.delenv("CV_PLAY_BUILD_REVISION",raising=False)
    assert build_revision(tmp_path) is None
    git=tmp_path/".git"
    (git/"refs"/"heads").mkdir(parents=True)
    (git/"HEAD").write_text("ref: refs/heads/main\n")
    (git/"refs"/"heads"/"main").write_text("a"*40+"\n")
    assert build_revision(tmp_path)=="a"*40
    (git/"HEAD").write_text("ref: refs/heads/../../secret\n")
    assert build_revision(tmp_path) is None
    monkeypatch.setenv("CV_PLAY_BUILD_REVISION","b"*40)
    assert build_revision(tmp_path)=="b"*40
    monkeypatch.setenv("CV_PLAY_BUILD_REVISION","secret")
    assert build_revision(tmp_path) is None
