import time
import pytest

from cvplay.app_service import Application


def test_managed_qualification(tmp_path):
    app = Application(tmp_path)
    try:
        row = app.api("POST", ["qualification"], dict(games=["racing"],
                      episodes=2, steps=4, repetitions=1, neural=False))
        ident = row["id"]
        assert row["state"] == "created"
        assert app.api("GET", ["qualification"], {})[0]["id"] == ident
        with pytest.raises(ValueError):
            app.api("POST", ["qualification", ident, "advance"], {"holdout":True})
        job = app.api("POST", ["qualification", ident, "advance"], {"holdout":False})
        deadline = time.monotonic() + 60
        while app.jobs.get(job["id"])["state"] == "running" and time.monotonic() < deadline:
            time.sleep(.02)
        assert app.jobs.get(job["id"])["state"] == "complete"
        assert app.api("GET", ["qualification", ident], {})["state"] == "ready"
        assert not app.api("GET", ["qualification", ident], {})["holdout_evaluated"]
        assert app.api("GET", ["qualification"], {})[0]["state"] == "ready"
    finally:
        app.close()
