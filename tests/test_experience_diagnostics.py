from dataclasses import replace
from io import BytesIO

from PIL import Image
import pytest

from cvplay.actions import ActionCapabilities
from cvplay.experience_diagnostics import analyze,inspect
from cvplay.replay import Transition

CAPS=ActionCapabilities(("a","s","d"))


def png(color):
    data=BytesIO()
    Image.new("RGB",(32,32),color).save(data,format="PNG")
    return data.getvalue()


def episode(session,colors,actions,rewards,terminal=True):
    frames=[png(c) for c in colors]
    return [Transition(session,i,frames[i],frames[i+1],a,r,"native",
                       terminal and i==len(actions)-1)
            for i,(a,r) in enumerate(zip(actions,rewards))]


def test_native_success_sparsity_and_causal_context():
    red,blue,green=(255,0,0),(0,0,255),(0,255,0)
    a=episode("a"*32,[red,green,red],["a","s"],[0,1])
    b=episode("b"*32,[blue,green,blue],["a","s"],[0,-1])
    report=analyze([a,b],CAPS)
    assert report["reward_counts"]==dict(negative=1,zero=2,positive=1)
    assert report["positive_terminals"]==1
    assert report["positive_episode_transitions"]==2
    assert report["rgb24"]["reward_terminal_conflicts"]==1
    assert report["causal_history"]["reward_terminal_conflicts"]==0
    assert report["rgb24"]["successor_conflicts"]==1
    assert report["causal_history"]["successor_conflicts"]==0
    assert report["positive_episode_actions"]==dict(a=1,s=1,d=0)
    assert not report["action_authority"] and not report["promotion"]


def test_duplicate_trajectory_and_truncated_positive_return():
    a=episode("a"*32,[(0,0,0),(255,0,0)],["a"],[1])
    b=[replace(t,session="b"*32) for t in a]
    c=[replace(t,session="c"*32,terminal=False) for t in a]
    report=analyze([a,b,c],CAPS)
    assert report["positive_terminals"]==2
    assert report["distinct_positive_trajectories"]==1
    assert report["duplicate_trajectories"]==1
    assert report["truncated_episodes"]==1
    with pytest.raises(ValueError,match="Duplicate"):
        analyze([a,a],CAPS)
    with pytest.raises(ValueError,match="native"):
        analyze([[replace(a[0],reward_source="visual_proxy")]],CAPS)


def test_read_only_verified_training_and_cli(tmp_path,capsys):
    from cvplay.algorithms import create_algorithm
    from cvplay.demo import DemoGame
    from cvplay.engine import run_episode
    from cvplay.storage import Profile
    from cvplay.cli import main
    profile=Profile(tmp_path/"game")
    profile.bind_environment("stages")
    def run(learn):
        env=DemoGame()
        env.reset(7)
        return run_episode(env,profile,create_algorithm("key-v1"),"Explore",
                           learn=learn,mode="train" if learn else "evaluate",
                           max_steps=8,refresh_unchanged=True)
    trained=run(True)
    evaluation=run(False)
    result=inspect(profile.root,[trained.session])
    assert result["transitions"]==trained.steps
    assert result["scope"]["environment"]=="stages"
    with pytest.raises(ValueError,match="training"):
        inspect(profile.root,[evaluation.session])
    main(["--profile",str(profile.root),"experience-diagnostics","--sessions",trained.session])
    import json
    assert json.loads(capsys.readouterr().out)==result
    frame=next((profile.root/"sessions"/trained.session).glob("*.png"))
    frame.write_bytes(b"corrupt")
    with pytest.raises(ValueError,match="checksum"):
        inspect(profile.root,[trained.session])


def test_identical_pixels_different_png_encoding_grouped_at_rgb_resolution():
    from PIL.PngImagePlugin import PngInfo
    a=png((0,0,0))
    data=BytesIO()
    meta=PngInfo()
    meta.add_text("comment","different encoding")
    Image.new("RGB",(32,32),(0,0,0)).save(data,format="PNG",pnginfo=meta)
    b=data.getvalue()
    assert a!=b
    rows=[[Transition("a"*32,0,a,a,"a",0,"native",True)],
          [Transition("b"*32,0,b,b,"a",0,"native",True)]]
    report=analyze(rows,CAPS)
    assert report["rgb24_alias_groups"]==1
    assert report["rgb24"]["successor_conflicts"]==0
    assert report["exact"]["state_action_groups"]==2
    assert report["rgb24"]["state_action_groups"]==1


def test_diagnostic_capacity(tmp_path,monkeypatch):
    from cvplay import experience_diagnostics as diag
    a=episode("a"*32,[(0,0,0),(255,0,0)],["a"],[1])
    monkeypatch.setattr(diag,"MAX_TRANSITIONS",0)
    with pytest.raises(ValueError,match="budget"):
        analyze([a],CAPS)
