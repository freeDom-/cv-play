import json
from contextlib import closing

import pytest

gym = pytest.importorskip("gymnasium")
pytest.importorskip("pygame")

from cvplay.core import Action
from cvplay.external_games import EXTERNAL_GAMES, FrozenLake, MountainCar, train_external, evaluate_external, external_report, HORIZON
from cvplay.storage import Profile


@pytest.mark.parametrize("game",list(EXTERNAL_GAMES))
def test_real_provider_render_reset_action_and_close(game):
    factory,_=EXTERNAL_GAMES[game]
    env=factory()
    try:
        env.reset(123)
        before=env.observe()
        assert before.png.startswith(b"\x89PNG")
        with pytest.raises(ValueError):
            env.act(Action("z"))
        result=env.act(Action(factory.allowed_keys[0]))
        assert result.reward is not None
        env.reset(123)
        assert env.observe().digest==before.digest
    finally:
        env.close()
    with pytest.raises(RuntimeError):
        env.observe()


def test_frozen_lake_learns_from_pixels_and_native_rewards(tmp_path):
    profile=Profile(tmp_path)
    game="external-frozen-lake"
    report=train_external(profile,game,episodes=100,max_steps=40,authorize=True)
    assert report["revision"]==100 and report["accepted"]>0
    evaluation=evaluate_external(Profile(tmp_path),game,max_steps=40,authorize=True)
    baseline=evaluation["baseline"]
    candidate=evaluation["candidate"]
    print("EXTERNAL_BENCHMARK",json.dumps({"baseline":baseline,"candidate":candidate},sort_keys=True))
    assert candidate["positive_terminal_rate"]>baseline["positive_terminal_rate"]
    assert candidate["mean_return_within_budget"]>baseline["mean_return_within_budget"]
    assert candidate["positive_terminal_rate"]>=.75
    assert candidate["http_requests"]==baseline["http_requests"]==0
    assert evaluation["promotion"] is False
    assert external_report(Profile(tmp_path),evaluation["id"]) == evaluation
    assert not evaluation["recordings_retained"]
    assert profile.champion()==(None,[])
    with closing(profile.connect()) as db:
        assert db.execute("SELECT COUNT(*) FROM credit_episodes").fetchone()[0]==100


def test_explicit_authorization_and_scope(tmp_path,monkeypatch):
    profile=Profile(tmp_path)
    with pytest.raises(ValueError,match="authorization"):
        train_external(profile,"external-frozen-lake")
    with pytest.raises(ValueError,match="authorization"):
        evaluate_external(profile,"external-frozen-lake")
    profile.check_environment("other")
    report=train_external(profile,"external-frozen-lake",episodes=1,max_steps=2,authorize=True)
    assert report["provider"]["game_id"]=="FrozenLake-v1"
    original=FrozenLake.scope
    monkeypatch.setattr(FrozenLake,"scope",classmethod(lambda cls: dict(original(),adapter_version=2)))
    with pytest.raises(ValueError,match="scope changed"):
        evaluate_external(profile,"external-frozen-lake",max_steps=2,authorize=True)


def test_native_truncation_not_terminal():
    env=MountainCar()
    try:
        env.reset(0)
        for _ in range(HORIZON):
            result=env.act(Action("b"))
            assert not result.terminal
        with pytest.raises(RuntimeError,match="not active"):
            env.act(Action("b"))
        env.reset(0)
        assert not env.act(Action("b")).terminal
    finally:
        env.close()
        env.close()


def test_no_observation_before_reset():
    env=FrozenLake()
    try:
        with pytest.raises(RuntimeError):
            env.observe()
    finally:
        env.close()


@pytest.mark.parametrize("game",list(EXTERNAL_GAMES))
def test_paired_external_comparison(tmp_path,game):
    from cvplay.external_comparison import train_comparison,evaluate_comparison
    root=tmp_path/"comparison"
    trained=train_comparison(root,game,episodes=4,steps=24,authorize=True)
    assert not trained["holdout_evaluated"]
    assert set(trained["training"])=={"exact-credit","coarse-credit"}
    assert all(len(arm["training"])==4 for arm in trained["training"].values())
    exact,coarse=(trained["training"][a] for a in ("exact-credit","coarse-credit"))
    assert exact["represented_state_actions"]==exact["observed_state_actions"]
    assert coarse["represented_state_actions"]<=coarse["observed_state_actions"]
    result=evaluate_comparison(root,trained["artifact"],authorize=True)
    assert result["holdout_evaluated"] and not result["promotion"]
    assert not result["generalization_claim"] and not result["cross_game_reward_aggregation"]
    summary=result["holdout"]["summary"]
    assert set(summary)=={"exact-credit","coarse-credit","random"}
    assert all(arm["episodes"]==4 for arm in summary.values())
    for arm in result["holdout"]["results"].values():
        assert [row["seed"] for row in arm]==result["scope"]["seeds"]["holdout"]
        assert all(not row["unknown_rewards"] and not row["http_requests"] for row in arm)
    if game=="external-frozen-lake":
        assert result["holdout_initial_frame_overlap"]>0
        assert not result["initial_frames_disjoint"]
    print("EXTERNAL_COMPARISON",game,json.dumps({
        "training_accepted":{a:r["accepted_episodes"] for a,r in trained["training"].items()},
        "development":trained["development"]["summary"],"holdout":summary,
        "holdout_overlap":result["holdout_initial_frame_overlap"]},sort_keys=True))


def test_external_comparison_replays_before_holdout(tmp_path,monkeypatch):
    from cvplay import external_comparison as compare
    from cvplay.reasoning_artifacts import ReasoningArtifacts
    root=tmp_path/"comparison"
    with pytest.raises(ValueError,match="authorization"):
        compare.train_comparison(root,"external-frozen-lake")
    assert not root.exists()
    trained=compare.train_comparison(root,"external-frozen-lake",episodes=2,steps=3,authorize=True)
    payload=ReasoningArtifacts(root).load(compare.KIND,trained["artifact"])
    payload["training"]["exact-credit"]["policy_size"]+=1
    bad=ReasoningArtifacts(root).save(compare.KIND,payload)
    original=compare._evaluate
    def guard(spec,policies,split):
        assert split!="holdout"
        return original(spec,policies,split)
    monkeypatch.setattr(compare,"_evaluate",guard)
    with pytest.raises(ValueError,match="evidence differs"):
        compare.evaluate_comparison(root,bad,authorize=True)
    with pytest.raises(ValueError,match="authorization"):
        compare.evaluate_comparison(root,trained["artifact"])


def test_learned_catalog_qualification_cli_is_guarded_offline_and_reports_overlap(tmp_path, monkeypatch, capsys):
    import socket
    import ssl  # Load trusted transport modules before installing the fail-fast test guard.
    from cvplay import cli
    from cvplay.native_backend import NativeBackend

    def forbidden(*args, **kwargs):
        pytest.fail("Offline catalog qualification attempted a socket or native backend")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    monkeypatch.delenv("SDL_WINDOWID", raising=False)
    monkeypatch.setattr(socket, "socket", forbidden)
    monkeypatch.setattr(NativeBackend, "open", forbidden)
    cli.main(["qualification-learned-catalog"])
    raw = capsys.readouterr()
    assert not raw.err
    report = json.loads(raw.out)
    assert not (tmp_path / ".cv-play").exists()
    assert report["passed"] and report["wrong_scope_refused"]
    assert report["fixture_guard"] == "exact_training_png_sha256"
    assert not any(report[k] for k in ("native_desktop_tested", "model_authorized",
                                       "generalization_claim", "promotion", "artifact_retained"))
    assert report["training_episodes"] == 100
    assert 0 < report["training_actions"] <= 4000
    assert 0 < report["training_positive_terminals"] <= report["training_episodes"]
    assert 0 < report["skills"] <= 64
    assert len(report["bundle_sha256"]) == len(report["qualification_sha256"]) == 64
    assert 0 < report["training_bytes"] <= report["scratch_bytes"] <= 16 * 1024 * 1024
    assert report["training_holdout_seed_overlap"] == 0
    assert report["holdout_initial_frames_seen_in_training"] == 8
    assert report["unique_holdout_initial_frames"] == 1
    result = report["evaluation"]
    assert result["cold_goals"] == 1 and result["distilled_goals"] == 8
    assert result["cold_credit"]["mean_reward"] == .125 and result["frozen_credit"]["mean_reward"] == 1.
    assert result["cold_credit"]["http_requests"] == result["frozen_credit"]["http_requests"] == 0
    assert all(row["actions"] == 6 and row["goal"] and row["native_simulator_return"] == 1.
               and row["initial_seen_in_training"] and row["first_key"] == "c"
               and not row["model_requests"] for row in result["holdout"])
    shift = result["shifted"]
    assert shift["initial_seen_in_training"] and shift["initial_png"] != result["holdout"][0]["initial_png"]
    assert shift["setup_actions"] == 4 and shift["actions"] == 2 and shift["goal"] and shift["first_key"] == "b"
    neg = result["novel_visual_negative"]
    assert neg["guarded_unknown"] and neg["stop"] == "cancelled" and not neg["initial_seen_in_training"]
    assert not neg["actions"] and not neg["goal"] and not neg["model_requests"] and not neg["native_simulator_terminal"]
    assert not result["empty_catalog"]["actions"] and not result["empty_catalog"]["goal"]
    print("EXTERNAL_LEARNED_CATALOG", json.dumps({
        "training_actions": report["training_actions"], "cold_goals": result["cold_goals"],
        "distilled_goals": result["distilled_goals"], "shifted_actions": shift["actions"],
        "novel_actions": neg["actions"], "novel_sparse_match": neg["bare_catalog_would_propose"],
        "same_initial_png_count": report["holdout_initial_frames_seen_in_training"],
    }, sort_keys=True))


def test_learned_catalog_cli_refuses_user_profile_before_writing(tmp_path, capsys):
    from cvplay import cli
    marker = tmp_path / "keep"
    marker.write_text("unchanged", encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        cli.main(["--profile", str(tmp_path), "qualification-learned-catalog"])
    assert exc.value.code == 2 and "disposable profiles" in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == [marker] and marker.read_text(encoding="utf-8") == "unchanged"


def test_learned_catalog_refuses_indistinguishable_conflicting_pinned_images():
    from cvplay.learned_catalog_qualification import _catalog, _labels, _SIZE
    from cvplay.strategy_bundle import StrategyScope

    fixture = "external-frozen-lake"
    scope = StrategyScope(fixture, "isolated-test", "offline-gym", _SIZE, FrozenLake.action_capabilities)
    a, b = "a" * 64, "b" * 64
    frame = bytes(160 * 160 * 3)
    # A true scoring tie abstains; differing actions on identical pixels cannot
    # produce a catalog even if two encoded observation IDs were recorded.
    vals = {(a, "a"): (1., 2), (a, "b"): (1., 2), (b, "c"): (3., 3)}
    assert _labels((a, b), vals) == {a: None, b: "c"}
    with pytest.raises(ValueError, match="cannot distinguish"):
        _catalog({a: frame, b: frame}, {a: "a", b: "c"}, scope)

def test_learned_catalog_cli_refuses_desktop_sdl_setup(tmp_path, monkeypatch, capsys):
    from cvplay import cli

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SDL_VIDEODRIVER", "x11")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    with pytest.raises(SystemExit) as exc:
        cli.main(["qualification-learned-catalog"])
    assert exc.value.code == 2 and "dummy SDL" in capsys.readouterr().err
    assert not list(tmp_path.iterdir())


def test_frozen_lake_augmented_appearance_holdout(tmp_path, monkeypatch):
    import socket
    import ssl  # Load trusted transport modules before installing the fail-fast test guard.
    from cvplay.native_backend import NativeBackend
    from external_appearance_fixture import measure

    def forbidden(*args, **kwargs):
        pytest.fail("Offline appearance benchmark attempted a socket or native backend")

    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    monkeypatch.delenv("SDL_WINDOWID", raising=False)
    monkeypatch.setattr(socket, "socket", forbidden)
    monkeypatch.setattr(NativeBackend, "open", forbidden)
    result = measure(tmp_path, monkeypatch)
    assert result["training_rows"] == 231
    assert (result["train_steps"], result["train_positive"]) == (783, 40)
    identity = result["results"]["identity"]
    assert identity["augmented_training_start_rgb_overlap"] == 2  # Known-screen control.
    for arm in ("exact", "exact_guard", "augmented"):
        assert identity["arms"][arm]["goals"] == 8

    for variant in ("dusk", "screen-film", "inset-cycle"):
        row = result["results"][variant]
        assert row["unique_initial_png"] == 2
        for scope in ("start", "all"):
            for encoding in ("rgb", "png"):
                assert row[f"augmented_training_{scope}_{encoding}_overlap"] == 0
        assert row["arms"]["cold"]["sequences"] == row["arms"]["exact"]["sequences"]
        assert row["arms"]["exact"]["goals"] == row["arms"]["cold"]["goals"] == 0
        assert row["arms"]["exact_guard"]["withheld"] == 8
        assert row["arms"]["exact_guard"]["actions"] == 0

    film = result["results"]["screen-film"]
    assert (film["arms"]["augmented"]["goals"], film["augmented_actions"], film["augmented_abstentions"]) == (8, 32, 0)
    assert film["arms"]["augmented"]["standard_goals"] == film["arms"]["augmented"]["shifted_goals"] == 4
    for variant in ("dusk", "inset-cycle"):
        row = result["results"][variant]
        assert (row["arms"]["augmented"]["goals"], row["augmented_actions"]) == (0, 0)
        assert row["augmented_abstentions"] == row["augmented_local_decisions"] == 8
    print("EXTERNAL_APPEARANCE_HOLDOUT", json.dumps(result, sort_keys=True))
