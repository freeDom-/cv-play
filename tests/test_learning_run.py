import pytest
from cvplay.learning_run import LearningRun, LearningSpec


def test_relative_real_pipeline(tmp_path):
    run=LearningRun.create(tmp_path/"run",LearningSpec("relative",8))
    assert run.status()["state"]=="created"
    with pytest.raises(ValueError,match="holdout"):
        run.advance(holdout=True)
    assert run.advance()["state"]=="trained"
    result=LearningRun(run.root).advance()
    assert result["state"] in ("accepted","rejected")
    assert result["development"]["split"]=="development"
    assert result["holdout"] is None
    if result["state"]=="accepted":
        result=run.advance(holdout=True)
        assert result["state"] in ("validated","holdout-rejected")
        assert result["holdout"]["split"]=="holdout"
    assert not result["automatic_promotion"]


def test_phase_failure_is_terminal(tmp_path,monkeypatch):
    from cvplay import learning_run
    run=LearningRun.create(tmp_path/"run",LearningSpec("dqn",8))
    def fail(*args):
        raise RuntimeError("failed")
    monkeypatch.setattr(learning_run,"_train",fail)
    with pytest.raises(RuntimeError,match="failed"):
        run.advance()
    assert run.status()["state"]=="failed"
    with pytest.raises(ValueError,match="unavailable"):
        run.advance()


def test_explicit_holdout_and_development_recheck(tmp_path,monkeypatch):
    from cvplay import learning_run
    run=LearningRun.create(tmp_path/"run",LearningSpec("dqn",8))
    calls=[]
    monkeypatch.setattr(learning_run,"_train",lambda *a:{"candidate":"frozen"})
    def evaluate(root,spec,trained,split):
        calls.append(split)
        return dict(split=split,promotion=False,seeds=[1],results={name:[dict(seed=1,unknown_rewards=0,reward=score,initial_frame="paired")] for name,score in (("candidate",1),("initial",0),("random",0))},summary={
            "candidate":{"mean_reward":1,"terminal_rate":1},
            "initial":{"mean_reward":0},"random":{"mean_reward":0}})
    monkeypatch.setattr(learning_run,"_evaluate",evaluate)
    run.advance()
    assert run.advance()["state"]=="accepted"
    with pytest.raises(ValueError,match="holdout"):
        run.advance()
    assert calls==["development"]
    assert run.advance(holdout=True)["state"]=="validated"
    assert calls==["development","development","holdout"]
    with pytest.raises(ValueError):
        run.advance(holdout=True)


@pytest.mark.parametrize("args",[("unknown",8),("relative",9),("relative",8,1),
                                  ("dqn",True),("actor-critic",8),("dqn",8,0,"gpu")])
def test_spec_limits(args):
    with pytest.raises(ValueError):
        LearningSpec(*args)


def test_cli_status(tmp_path,capsys):
    from cvplay.cli import main
    import json
    prefix=["--profile",str(tmp_path/"run")]
    main(prefix+["learning-create","--algorithm","relative","--episodes","8"])
    assert json.loads(capsys.readouterr().out)["state"]=="created"
    main(prefix+["learning-status"])
    assert json.loads(capsys.readouterr().out)["game"]=="benchmark-v2-relay"


def test_gate_rejects_unknown_reward_and_mismatched_frames():
    from cvplay.learning_run import _gate
    report=dict(split="development",promotion=False,seeds=[1],
                summary={"candidate":{"mean_reward":1,"terminal_rate":1},
                         "initial":{"mean_reward":0},"random":{"mean_reward":0}},
                results={name:[dict(seed=1,unknown_rewards=0,reward=score,initial_frame="same")]
                         for name,score in (("candidate",1),("initial",0),("random",0))})
    assert _gate(report,"development")
    report["results"]["candidate"][0]["unknown_rewards"]=1
    assert not _gate(report,"development")
    report["results"]["candidate"][0]["unknown_rewards"]=0
    report["results"]["candidate"][0]["initial_frame"]="different"
    with pytest.raises(ValueError,match="frames differ"):
        _gate(report,"development")


def test_empty_baseline_only_can_have_no_reward():
    from cvplay.learning_run import _gate
    report=dict(split="development",promotion=False,seeds=[1],
                summary={"candidate":{"mean_reward":1,"terminal_rate":1},
                         "empty":{"mean_reward":0},"random":{"mean_reward":0}},
                results={"candidate":[dict(seed=1,unknown_rewards=0,reward=1,initial_frame="same",steps=1)],
                         "empty":[dict(seed=1,unknown_rewards=0,reward=None,initial_frame="same",steps=0)],
                         "random":[dict(seed=1,unknown_rewards=0,reward=0,initial_frame="same",steps=1)]})
    assert _gate(report,"development")
    report["results"]["empty"][0]["steps"]=1
    assert not _gate(report,"development")
