from cvplay.core import Action, Skill
from cvplay.demo import DemoGame
from cvplay.engine import EVALUATION_SEEDS
from cvplay.hypotheses import HypothesisScheduler
from cvplay.storage import Profile


def record(profile, step, key, hypothesis, reward, source="native"):
    skill = Skill(.5, .5, (220, 40, 40), 0, Action(key))
    profile.record("source", step, "a", "b", key, hypothesis, reward, skill, reward_source=source)


def test_hypothesis_discovery_and_lifecycle(tmp_path):
    profile = Profile(tmp_path)
    record(profile, 0, "s", "Red responds to s", None, "visual_proxy")
    record(profile, 1, "a", "Red responds to a", -1)
    record(profile, 2, "s", "Alternative wording", None)
    scheduler = HypothesisScheduler(profile)
    ids = scheduler.discover("stages", DemoGame)
    assert len(ids) == 2
    assert scheduler.discover("stages", DemoGame) == []
    assert all(h["status"] == "pending" for h in scheduler.list())
    assert scheduler.run("stages", DemoGame, limit=1)["executed"] == 1
    assert any(h["status"] == "testing" for h in scheduler.list())
    restarted = HypothesisScheduler(Profile(tmp_path))
    result = restarted.run("stages", DemoGame, limit=20)
    assert result["executed"] == 11
    by_key = {h["experiment"]["spec"]["skill"]["key"]: h for h in result["hypotheses"]}
    assert by_key["s"]["status"] == "supported"
    assert by_key["a"]["status"] == "contradicted"
    assert len(profile.history()) == 3 and not profile.candidates()
    assert profile.champion() == (None, [])


def test_hypothesis_scope_and_seed_isolation(tmp_path):
    profile = Profile(tmp_path)
    profile.evaluation_seeds(EVALUATION_SEEDS, (20001, 20002))
    record(profile, 0, "f12", "Reserved key", 1)
    record(profile, 1, "s", "Authorized", None)
    scheduler = HypothesisScheduler(profile)
    ids = scheduler.discover("stages", DemoGame, trials=6)
    assert len(ids) == 1
    spec = scheduler.experiments.get(ids[0])["spec"]
    assert spec["seed"] >= 20003
    assert spec["skill"]["key"] == "s"


def test_hypothesis_cli(tmp_path, capsys):
    import json
    from cvplay.cli import main
    profile = Profile(tmp_path)
    record(profile, 0, "s", "Red responds to s", None)
    prefix = ["--profile", str(tmp_path)]
    main(prefix + ["hypothesis-run", "--game", "stages", "--discover", "--limit", "6"])
    result = json.loads(capsys.readouterr().out)
    assert result["executed"] == 6 and result["hypotheses"][0]["status"] == "supported"


def test_repeated_bounded_discovery_advances_to_new_proposals(tmp_path):
    profile = Profile(tmp_path)
    for i, key in enumerate(("a", "s", "d")):
        record(profile, i, key, "Test " + key, None)
    scheduler = HypothesisScheduler(profile)
    ids = []
    for _ in range(3):
        found = scheduler.discover("stages", DemoGame, limit=1)
        assert len(found) == 1
        ids.extend(found)
    assert len(set(ids)) == 3
    assert scheduler.discover("stages", DemoGame, limit=1) == []
    assert len(scheduler.list(limit=2)) == 2
