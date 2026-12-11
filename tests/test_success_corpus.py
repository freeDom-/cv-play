from dataclasses import replace
import pytest
from cvplay.success_corpus import Corpus,load
from test_experience_diagnostics import CAPS,episode

BLACK=(0,0,0)
RED=(255,0,0)
GREEN=(0,255,0)


def test_deduplicated_native_success_and_action_conflicts():
    a=episode("a"*32,[BLACK,RED,GREEN],["a","s"],[0,1])
    b=episode("b"*32,[BLACK,RED,GREEN],["d","a"],[0,1])
    duplicate=[replace(t,session="c"*32) for t in a]
    failed=episode("d"*32,[GREEN,BLACK],["s"],[-1])
    truncated=episode("e"*32,[GREEN,BLACK],["s"],[1],terminal=False)
    corpus=Corpus([a,b,duplicate,failed,truncated],CAPS)
    report=corpus.summary()
    assert report["recorded_episodes"]==5
    assert report["distinct_trajectories"]==4
    assert report["distinct_positive_trajectories"]==2
    assert report["positive_labels"]==4
    assert len(corpus.labels())==6
    assert report["contexts"]["single"]["conflicting_action_groups"]==2
    assert report["contexts"]["actions"]["conflicting_action_groups"]==1
    assert report["contexts"]["single"]["majority_label_ceiling"]==.5
    assert report["contexts"]["actions"]["majority_label_ceiling"]==.75
    assert not report["action_authority"] and not report["promotion"]


def test_empty_success_is_explicit_and_native_only():
    rows=episode("a"*32,[BLACK,RED],["s"],[-1])
    corpus=Corpus([rows],CAPS)
    assert corpus.labels(success_only=True)==()
    assert corpus.summary()["contexts"]["single"]["majority_label_ceiling"] is None
    with pytest.raises(ValueError):
        Corpus([[replace(rows[0],reward_source="visual_proxy")]],CAPS)
    with pytest.raises(ValueError):
        Corpus([rows,rows],CAPS)
    with pytest.raises(ValueError):
        corpus.labels(success_only=1)


def test_verified_training_source(tmp_path,capsys):
    from cvplay.algorithms import create_algorithm
    from cvplay.demo import DemoGame
    from cvplay.engine import run_episode
    from cvplay.storage import Profile
    profile=Profile(tmp_path/"game")
    profile.bind_environment("stages")
    def run(learn):
        env=DemoGame()
        env.reset(7)
        return run_episode(env,profile,create_algorithm("key-v1"),"Explore",
            learn=learn,mode="train" if learn else "evaluate",max_steps=8,refresh_unchanged=True)
    trained=run(True)
    evaluated=run(False)
    scope,corpus=load(profile.root,[trained.session])
    assert scope["environment"]=="stages"
    assert corpus.summary()["recorded_transitions"]==trained.steps
    from cvplay.cli import main
    import json
    main(["--profile",str(profile.root),"success-corpus","--sessions",trained.session])
    assert json.loads(capsys.readouterr().out)==dict(corpus.summary(),scope=scope)
    with pytest.raises(ValueError,match="training"):
        load(profile.root,[evaluated.session])


def test_padding_does_not_create_spurious_frame_history_labels():
    rows=episode("a"*32,[BLACK,BLACK,BLACK],["a","s"],[0,1])
    report=Corpus([rows],CAPS).summary()
    assert report["contexts"]["frames"]["groups"]==1
    assert report["contexts"]["frames"]["conflicting_action_groups"]==1
    assert report["contexts"]["frames"]["majority_label_ceiling"]==.5
    assert report["contexts"]["frames-actions"]["groups"]==2
