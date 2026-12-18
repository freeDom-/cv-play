"""Native movement, ledger and application restart regressions on Xvfb."""
import json
import os
import sys
import time

import pytest

from cvplay.discovery_evidence import import_recording
from cvplay.storage import Profile
from native_x11_game_fixture import fixture
from test_app_native_x11 import native_server,create_profile
from test_app_training import call,wait

pytestmark=pytest.mark.skipif(sys.platform!="linux" or os.environ.get("CVPLAY_X11_TEST")!="1",
                              reason="requires explicitly selected disposable Xvfb display")


@pytest.fixture(autouse=True)
def isolated_countdown(monkeypatch):
    from cvplay import app_live
    monkeypatch.setattr(app_live,"FOCUS_DELAY",0)


def inspect(server,ident,region=None):
    return call(server,"POST","profiles/"+ident+"/native-controls",{"capture_region":region})


def exploration(server,game,ident,*,remember=True,seconds=3):
    row=next(row for row in call(server,"GET","live/targets/linux-x11") if row["xid"]==str(game.window))
    target={key:row[key] for key in ("xid","pid","process_start_ticks")}
    body=dict(profile=ident,mode="explore",seconds=seconds,window=target,
              authorize=True,catalog=[],exploration_options={"stagnation_limit":4,"settle_ms":150})
    if remember:
        body["remember_controls"]=True
    return call(server,"POST","live/start",body)


def test_native_control_memory_restart_and_scope(tmp_path):
    exercise_control_memory(tmp_path)


def exercise_control_memory(tmp_path,*,managed=False):
    with fixture("movement",managed=managed) as game:
        assert (game.frame is not None)==managed
        with native_server(tmp_path) as server:
            ident=create_profile(server,keys=("a","w"))["id"]
            empty=inspect(server,ident)
            assert empty["matching_sessions"]==empty["profile_sessions"]==0
            assert empty["eligible_keys"]==[]
            row=wait(server,exploration(server,game,ident)["id"])
            assert row["state"]=="complete",json.dumps(row,indent=2)
            result=row["result"]
            if managed:
                assert result["capture"]["frame_xid"]==str(game.frame),row
            assert result["control_observations"]["persistence"]=="committed"
            assert result["control_observations"]["matching_prior_sessions"]==0
            assert result["reward"] is None and not result["promotion"]
            first=inspect(server,ident)
            assert first["matching_sessions"]==first["profile_sessions"]==1
            assert first["observations"]["w"][1]>=2
            assert first["observations"]["a"][1]==0
            assert first["eligible_keys"]==["w"]
            assert len(game.snapshot()["received"])==result["actions"]
            scope=inspect(server,ident,[.1,.1,.9,.9])
            assert scope["matching_sessions"]==0 and scope["profile_sessions"]==1
            assert scope["observations"]=={}
            # The terminal log records eligibility; actual commit is verified
            # from the ledger, not inferred from a job result.
            profile_root=tmp_path/"profiles"/ident
            rows=[json.loads(line) for line in (profile_root/"sessions"/result["session"]/"events.jsonl").read_text().splitlines()]
            assert rows[-1]["event"]=="session_end"
            assert rows[-1]["control_observations"]["commit_eligible"]
            imported=import_recording(profile_root,result["session"],"native-movement")
            assert imported["scope"]["environment"]=="linux-x11"
            assert imported["actions"]==result["actions"]
            assert imported["control_ledger_link"] and not imported["promotion"]
            assert import_recording(profile_root,result["session"],"native-movement")["status"]=="already_imported"
        game.command("reset")
        # New Application/JobQueue instance, same profile and real native target.
        with native_server(tmp_path) as server:
            assert inspect(server,ident)==first
            row=wait(server,exploration(server,game,ident)["id"])
            assert row["state"]=="complete",json.dumps(row,indent=2)
            result=row["result"]
            assert result["control_observations"]["prior"]==first["observations"]
            assert result["control_observations"]["matching_prior_sessions"]==1
            assert result["control_observations"]["prior_eligible_keys"]==["w"]
            assert result["exploration"]["prior_supported_taps"]>0
            assert result["control_observations"]["persistence"]=="committed"
            second=inspect(server,ident)
            assert second["matching_sessions"]==2
            assert second["observations"]["w"][1]>first["observations"]["w"][1]
            game.command("reset")
            row=wait(server,exploration(server,game,ident,remember=False,seconds=2)["id"])
            assert row["state"]=="complete",json.dumps(row,indent=2)
            assert "control_observations" not in row["result"]
            assert row["result"]["exploration"]["prior_supported_taps"]==0
            assert inspect(server,ident)==second
            game.command("reset")
            job=exploration(server,game,ident,seconds=30)
            until=time.monotonic()+5
            while not game.snapshot()["received"] and time.monotonic()<until:
                time.sleep(.02)
            assert game.snapshot()["received"]
            call(server,"POST","jobs/"+job["id"]+"/cancel",{})
            row=wait(server,job["id"])
            assert row["state"] in ("cancelled","failed"),json.dumps(row,indent=2)
            if row["state"]=="failed":
                assert row["failure"]["error_type"]=="InterruptedError",json.dumps(row,indent=2)
            assert inspect(server,ident)==second
        profile=Profile(profile_root)
        assert not profile.history() and profile.champion()==(None,[])
