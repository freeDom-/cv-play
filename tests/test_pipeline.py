import json

import pytest

from cvplay.anchor_game import AnchorPuzzle
from cvplay.storage import Profile
from cvplay.training import TrainingJobs, TrainingSpec


def test_autonomous_job_from_empty_profile(tmp_path):
    profile = Profile(tmp_path)
    spec = TrainingSpec("anchors", "Locate and click the target", "relative", 2, 2, 20,
                        autonomous=True)
    jobs = TrainingJobs(profile)
    ident = jobs.create(spec, AnchorPuzzle)
    assert jobs.run_one(ident, "anchors", AnchorPuzzle)
    first = jobs.get(ident)["results"][0]
    assert first["promoted"] == 1
    assert first["candidate_score"] > first["baseline"]
    assert first["pipeline"]["promotion_gate"]["all_terminal"]
    assert first["pipeline"]["experiments"]["curriculum"] == "skill_hypotheses"
    assert not first["pipeline"]["experimental_evidence_promotes"]
    restarted = TrainingJobs(Profile(tmp_path))
    assert restarted.run_one(ident, "anchors", AnchorPuzzle)
    state = restarted.get(ident)
    assert state["state"] == "complete" and state["completed"] == 2
    assert set(state["results"][0]["training_seeds"]).isdisjoint(state["results"][1]["training_seeds"])
    assert not restarted.run_one(ident, "anchors", AnchorPuzzle)


def test_curriculum_and_lineage(monkeypatch, tmp_path):
    from cvplay import pipeline
    calls = []

    class Scheduler:
        def __init__(self, profile):
            pass
        def discover(self, *args, **kwargs):
            return ["test"]
        def run(self, *args, **kwargs):
            calls.append(("trials", kwargs["limit"]))
            return {"executed": 2, "hypotheses": [{"status":"supported"}]}

    class Mechanics:
        def __init__(self, profile):
            pass
        def discover(self, *args, **kwargs):
            calls.append(("refine",kwargs["refine"]))
            return {"id":"child","hypotheses":[{"status":"contradicted"}]}

    monkeypatch.setattr(pipeline,"HypothesisScheduler",Scheduler)
    monkeypatch.setattr(pipeline,"MechanicsStore",Mechanics)
    previous = {"promoted": None, "pipeline":{"experiments":{"mechanics_lineage":"parent"}}}
    report = pipeline.experiment_phase(Profile(tmp_path),"anchors",AnchorPuzzle,"goal",previous)
    assert calls == [("trials",8),("refine","parent")]
    assert report["mechanics_lineage"] == "child"


def test_legacy_job_spec_and_limits():
    legacy = dict(environment="anchors",goal="goal",explorer="relative",
                  iterations=2,episodes=2,max_steps=20,allow_efficient_ties=False)
    assert not TrainingSpec.parse(legacy).autonomous
    with pytest.raises(ValueError,match="Autonomous jobs"):
        TrainingSpec.parse(legacy | {"autonomous":True,"iterations":21})
    with pytest.raises(ValueError,match="autonomous option"):
        TrainingSpec.parse(legacy | {"autonomous":1})


def test_autonomous_cli(tmp_path,capsys):
    from cvplay.cli import main
    prefix = ["--profile",str(tmp_path)]
    main(prefix+["training-create","--game","anchors","--iterations","1",
                 "--episodes","2","--autonomous"])
    ident = capsys.readouterr().out.strip()
    main(prefix+["training-run",ident,"--game","anchors","--limit","1"])
    result = json.loads(capsys.readouterr().out)
    assert result["spec"]["autonomous"] and result["state"] == "complete"
    assert "pipeline" in result["results"][0]


def test_mechanics_lineage_survives_promotion_and_exhaustion(monkeypatch, tmp_path):
    from cvplay import pipeline
    class Scheduler:
        def __init__(self, profile):
            pass
        def discover(self, *args, **kwargs):
            return []
        def run(self, *args, **kwargs):
            return {"executed":0,"hypotheses":[]}
    def unexpected(*args, **kwargs):
        pytest.fail("Exhausted scope must not be re-tested")
    monkeypatch.setattr(pipeline,"HypothesisScheduler",Scheduler)
    monkeypatch.setattr(pipeline,"MechanicsStore",unexpected)
    prior = {"promoted":1,"pipeline":{"experiments":{"mechanics_lineage":"last",
              "mechanics_exhausted":True},"weaknesses":{"investigate_no_visual_change":1}}}
    report = pipeline.experiment_phase(Profile(tmp_path),"anchors",AnchorPuzzle,"goal",prior)
    assert report["mechanics_lineage"] == "last" and report["mechanics_exhausted"]
    assert report["trial_budget"] == 8
    prior["promoted"] = None
    report = pipeline.experiment_phase(Profile(tmp_path),"anchors",AnchorPuzzle,"goal",prior)
    assert report["mechanics_exhausted"]


def test_failed_experiment_phase_pauses_job_without_checkpoint(monkeypatch,tmp_path):
    from cvplay import pipeline
    profile = Profile(tmp_path)
    jobs = TrainingJobs(profile)
    spec = TrainingSpec("anchors","goal","relative",1,2,20,autonomous=True)
    ident = jobs.create(spec,AnchorPuzzle)
    original = pipeline.experiment_phase
    def failure(*args, **kwargs):
        raise RuntimeError("controlled experiment interrupted")
    monkeypatch.setattr(pipeline,"experiment_phase",failure)
    with pytest.raises(RuntimeError,match="interrupted"):
        jobs.run_one(ident,"anchors",AnchorPuzzle)
    state = jobs.get(ident)
    assert state["state"] == "paused" and state["completed"] == 0
    assert profile.champion() == (None,[])
    monkeypatch.setattr(pipeline,"experiment_phase",original)
    assert jobs.run_one(ident,"anchors",AnchorPuzzle)
    assert jobs.get(ident)["state"] == "complete"


def test_experiment_callback_cannot_expand_frozen_candidate(tmp_path,monkeypatch):
    from cvplay.engine import train_iteration
    from cvplay.core import Decision
    profile = Profile(tmp_path)
    class Stop:
        def decide(self,*args):
            return Decision(None)
    def experiment():
        monkeypatch.setattr(profile,"candidates",lambda: [object()])
        return {"diagnostic_only":True}
    result = train_iteration(AnchorPuzzle,profile,Stop(),"goal",episodes=1,
                             max_steps=2,before_evaluation=experiment)
    assert result["candidate_skills"] == 0 and result["promoted"] is None
    assert result["experiments"]["diagnostic_only"]
