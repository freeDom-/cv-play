"""Actual optional CPU neural backend tests; legacy CI may skip this module."""
from contextlib import closing

import pytest

torch = pytest.importorskip("torch")

from PIL import Image
from cvplay.actions import ActionCapabilities
from cvplay.algorithms import create_algorithm
from cvplay.core import Observation
from cvplay.demo import DemoGame
from cvplay.engine import run_episode
from cvplay.neural import NeuralPolicy, encode_png
from cvplay.neural_training import NeuralCheckpoints, evaluate_neural, fit_replay, ReadOnlyNeuralProfile
from cvplay.replay import ReplayStore
from cvplay.storage import Profile


@pytest.fixture(autouse=True)
def single_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


def test_encoder_scope_and_deterministic_initialization():
    obs = Observation.from_image(Image.new("RGB",(32,32),(255,0,0)))
    frame = encode_png(obs.png)
    assert frame.shape==(3,24,24)
    assert frame[0].mean().item()==1 and frame[1:].sum().item()==0
    before = torch.random.get_rng_state().clone()
    a = create_algorithm("neural-v1",keys=("a","s"),seed=13)
    b = create_algorithm("neural-v1",keys=("a","s"),seed=13)
    assert torch.equal(before,torch.random.get_rng_state())
    assert a.export_state()==b.export_state()
    previous_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        assert create_algorithm("neural-v1",keys=("a","s"),seed=13).export_state()==a.export_state()
    finally:
        torch.set_default_dtype(previous_dtype)
    assert a.decide(obs,("a","s"),[],"")==b.decide(obs,("a","s"),[],"")
    with pytest.raises(ValueError):
        a.decide(obs,("s","a"),[],"")
    with pytest.raises(ValueError):
        a.decide_action(obs,ActionCapabilities(("a","s"),("hold",)),[],"")
    with pytest.raises(ValueError):
        create_algorithm("neural-v1",keys=("f12",),seed=1)
    with pytest.raises(ValueError):
        encode_png(b"")
    with pytest.raises(ValueError):
        encode_png(b"not an image")
    state = a.export_state()
    name = next(iter(state))
    state[name][0] = float("nan")
    with pytest.raises(ValueError):
        a.restore_state(state)
    assert a.export_state()==b.export_state()


def test_replay_warmstart_checkpoint_and_paired_gameplay(tmp_path):
    profile = Profile(tmp_path)
    profile.bind_environment("stages")
    replay = ReplayStore(profile)
    # Collect actual exploration feedback. No simulator internals or oracle
    # mapping are supplied as labels to the learner.
    explorer = create_algorithm("key-v1")
    for seed in range(3):
        env = DemoGame()
        env.reset(seed)
        result = run_episode(env,profile,explorer,"Explore",learn=True,mode="train",
                             max_steps=9,refresh_unchanged=True)
        assert replay.ingest(result.session)
    result = fit_replay(profile,"stages",seed=7,epochs=80)
    ident = result["checkpoint"]
    metrics = result["training"]["metrics"]
    assert metrics["examples"] >= 3
    assert metrics["training_accuracy"] == 1
    assert metrics["final_loss"] < metrics["initial_loss"]
    store = NeuralCheckpoints(profile,"stages")
    policy,metadata = store.load(ident)
    assert metadata == result["training"]
    assert store.save(policy,metadata)==ident
    second, _ = NeuralCheckpoints(Profile(tmp_path),"stages").load(ident)
    assert second.export_state()==policy.export_state()
    with closing(profile.connect()) as db:
        evidence_before = db.execute("SELECT COUNT(*) FROM evidence").fetchone()
    report = evaluate_neural(ReadOnlyNeuralProfile(tmp_path),"stages",ident,max_steps=6)
    assert report["initial_baseline_verified"]
    with closing(profile.connect()) as db:
        assert db.execute("SELECT COUNT(*) FROM evidence").fetchone()==evidence_before
    assert report["summary"]["candidate"]["mean_reward"]==3
    assert report["summary"]["candidate"]["terminal_rate"]==1
    assert report["summary"]["candidate"]["mean_reward"]>report["summary"]["initial"]["mean_reward"]
    assert report["summary"]["candidate"]["http_requests"]==0
    assert not report["promotion"] and not report["split_isolation_verified"]
    assert profile.champion()==(None,[])
    with pytest.raises(ValueError):
        NeuralCheckpoints(profile,"gates")
    with closing(store.connect(write=True)) as db,db:
        db.execute("UPDATE checkpoints SET payload=payload||' ' WHERE id=?",(ident,))
    with pytest.raises(ValueError,match="checksum"):
        store.load(ident)


def test_missing_profile_evaluation_does_not_create_it(tmp_path):
    from cvplay.cli import main
    path = tmp_path/"missing"
    with pytest.raises(SystemExit) as exc:
        main(["--profile",str(path),"neural-evaluate","0"*64,"--game","stages"])
    assert exc.value.code==2
    assert not path.exists()
