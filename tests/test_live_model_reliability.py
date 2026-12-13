import json
import threading
import time
from urllib.error import URLError
from urllib.request import Request

import pytest

from cvplay.hybrid import run_hybrid
from cvplay.live_diagnostics import failure
from cvplay.models import ModelRequestError, OpenAIModel
from cvplay.core import Action, Outcome
from test_hybrid import Game


def client(**kwargs):
    return OpenAIModel("http://127.0.0.1:8080/v1", "test", **kwargs)


def test_failed_worker_is_not_reported_twice():
    env = Game()
    def decide(obs):
        raise ModelRequestError("secret", kind="timeout")
    with pytest.raises(RuntimeError) as error:
        run_hybrid(env, [], decide, seconds=2, interval_ms=10)
    row = failure(error.value)
    assert row["model_error_kind"] == "timeout"
    assert "cleanup_errors" not in row
    assert "secret" not in json.dumps(row)
    assert env.closed and not env.actions


def test_live_deadline_discards_blocked_worker():
    model = client()
    env = Game()
    entered, release, exited = threading.Event(), threading.Event(), threading.Event()
    def decide(obs):
        entered.set()
        try:
            release.wait(5)
            return Action("a")
        finally:
            exited.set()
    start = time.monotonic()
    try:
        report = run_hybrid(env, [], decide, seconds=.5, interval_ms=10,
                            reasoning_join_timeout=10, live_model=model)
        assert entered.is_set()
        assert report["stop"] == "deadline" and report["reasoner_detached"]
        assert time.monotonic() - start < 2
        assert env.closed and not env.actions
        with pytest.raises(ModelRequestError) as error:
            model._request(Request(model.url))
        assert error.value.kind == "cancelled" and model.calls == 0
    finally:
        release.set()
        if entered.is_set():
            assert exited.wait(2)
    assert not env.actions


def test_live_transport_timeout_classification(monkeypatch):
    model = client(retries=0)
    def fail(*args, **kwargs):
        raise URLError(TimeoutError("secret"))
    monkeypatch.setattr(model.opener, "open", fail)
    with pytest.raises(ModelRequestError) as error:
        model._request(Request(model.url))
    row = failure(error.value)
    assert row["model_error_kind"] == "timeout"
    assert "secret" not in json.dumps(row)


def test_expired_budget_never_opens_connection(monkeypatch):
    model = client()
    model.start_live_budget(time.monotonic() - 1)
    monkeypatch.setattr(model.opener, "open", lambda *a, **k: pytest.fail("unexpected request"))
    with pytest.raises(ModelRequestError) as error:
        model._request(Request(model.url))
    assert error.value.kind == "deadline"
    assert model.calls == 0


def test_multiple_live_decisions():
    class ContinuingGame(Game):
        def act(self, action):
            self.actions.append(action)
            return Outcome(1, len(self.actions) == 3)
    model = client()
    env = ContinuingGame()
    report = run_hybrid(env, [], lambda obs: Action("a"), seconds=3,
                        interval_ms=10, max_age_ms=500, live_model=model)
    assert report["reasoning_actions"] == 3 and report["terminal"]
    assert not report["reasoner_detached"]
    assert env.closed
