from hashlib import sha256
from pathlib import Path
import json
import subprocess
import sys

from PIL import Image
import pytest

from cvplay.hybrid import run_hybrid
from cvplay.knowledge_library import environments
from cvplay.live_learning import LearningLedger, RegionLearner
from cvplay.live_learning_evaluation import evaluate
from cvplay.live_learning_run import run
from cvplay.mixed_menu_fixture import GAME, UNKNOWN_SEED, RelocatedMenuPuzzle
from cvplay.storage import Profile, Recording, canonical


TRAIN = tuple(range(320000000, 320000006))
HOLDOUT = tuple(range(720000000, 720000004))
CAPS = RelocatedMenuPuzzle.action_capabilities
# Each invocation starts a distinct process and refuses any attempted socket
# creation/use, independently of the scheduler's reported reasoning count.
OFFLINE_CLI = """import sys
def offline(event, args):
    if event.startswith("socket."):
        raise RuntimeError("offline fixture forbids sockets")
sys.addaudithook(offline)
from cvplay.cli import main
main()
"""


def _cli(root, command, *args):
    result = subprocess.run(
        [sys.executable, "-c", OFFLINE_CLI, "--profile", str(root), command,
         "--game", GAME, "--variant", "mixed-v2", "--authorize", *args],
        cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def _events(path):
    events = [json.loads(line) for line in (path / "events.jsonl").read_text().splitlines()]
    conf, = (e for e in events if e["event"] == "configuration")
    assert conf["max_requests"] == 0
    end = events[-1]
    assert end["event"] == "session_end"
    assert end["reasoning_requests"] == end["reasoning_actions"] == 0
    assert "native_dispatch" not in end and end["promotion"] is False
    return events


def _frame(path, filename, point):
    data = (path / filename).read_bytes()
    assert filename == sha256(data).hexdigest() + ".png"
    with Image.open(path / filename) as image:
        return image.getpixel(point)


def _goal(path, events):
    outcome = [e for e in events if e["event"] == "action_result"]
    achieved = bool(outcome and _frame(path, outcome[-1]["after"], (159, 3)) == (190, 242, 80))
    assert events[-1]["terminal"] is achieved
    return achieved


def _never_reason(_):
    raise AssertionError("reasoner must not be used by the offline qualification")


def _local(seed, recording, policy):
    env = RelocatedMenuPuzzle()
    env.reset(seed)
    report = run_hybrid(
        # Match the paired offline evaluator's real capture-age window.
        env, (), _never_reason, max_actions=16, max_requests=0, seconds=3, max_age_ms=1000,
        expected_capabilities=CAPS, recording=recording, reward_policy=policy,
    )
    recording.event("session_end", steps=report["actions"], **report)
    return report


def test_relocated_mixed_menu_resumes_and_freezes_without_network(tmp_path):
    root = tmp_path / "qualification"
    first, resumed = (
        _cli(root, "learn-live-offline", "--authorize-learning", "--seconds", "10",
             "--episodes", str(count), "--max-actions", "32")
        for count in (2, 4)
    )
    assert first["learning_after"] == resumed["learning_before"]
    episodes = first["episodes"] + resumed["episodes"]
    assert tuple(e["seed"] for e in episodes if e["committed"]) == TRAIN
    assert sum(e["actions"] for e in episodes) == 29

    profile = Profile(root)
    ledger = LearningLedger(profile, GAME, CAPS, read_only=True, variant="mixed-v2")
    snapshot = ledger.snapshot()
    seen = ledger.training_frames()
    assert {row[-1] for row in snapshot[0]} == set(TRAIN)
    assert snapshot[1]["qualified_rules"] == 4
    for ep in episodes:
        _events(root / "sessions" / ep["session"])

    result = _cli(root, "evaluate-live-offline", "--episodes", "4", "--steps", "16")
    assert tuple(result["holdout_seeds"]) == HOLDOUT
    assert result["completed_pairs"] == 4 and result["holdout_evaluated"]
    assert result["learning_snapshot"] == sha256(canonical(snapshot[0]).encode()).hexdigest()
    assert result["http_requests"] == 0 and not result["network_authorized"]
    assert not result["native_desktop"] and not result["automatic_promotion"]
    assert result["training_frame_overlap"]["frozen"] == {"initial_frames": 0, "action_frames": 4}
    assert [result["metrics"][a]["actions"] for a in ("exploration", "frozen")] == [32, 16]

    for seed, baseline, frozen in zip(HOLDOUT, result["results"]["exploration"],
                                      result["results"]["frozen"], strict=True):
        assert baseline["seed"] == frozen["seed"] == seed
        assert baseline["initial_frame"] == frozen["initial_frame"]
        for arm, expected in ((baseline, False), (frozen, True)):
            path = root / "sessions" / arm["session"]
            events = _events(path)
            assert _goal(path, events) is expected
            if expected:
                trace = arm["trace"]
                assert [e["kind"] for e in trace] == ["click", "tap", "tap", "click"]
                assert [e["key"] for e in trace[1:3]] == ["escape", "enter"]
                assert trace[0]["before"] == trace[1]["after"] == trace[2]["before"]
                assert [e["before"] in seen[1] for e in trace] == [False, True, False, False]
                assert all(e["reward"] == 1 for e in trace)
                # Independent pixel checks of the clicked relocated centers.
                requests = [e for e in events if e["event"] == "action_request"]
                for click, color in zip(requests[::3], ((245, 214, 44), (45, 222, 230)), strict=True):
                    x, y = click["action"]["point"]
                    assert _frame(path, click["before"], (int(x * 319), int(y * 239))) == color

    # An empty learner can use rewards within one episode, but the episode's
    # staged evidence is never persisted or fed to another seed or the frozen arm.
    cold_actions = []
    for seed, held in zip(HOLDOUT, result["results"]["frozen"], strict=True):
        tape = Recording(tmp_path / "ephemeral", terminal_reserve=8192)
        report = _local(seed, tape, RegionLearner(CAPS, variant="mixed-v2"))
        events = _events(tape.path)
        initial, = (e for e in events if e["event"] == "initial_observation")
        assert initial["frame"] == held["initial_frame"] + ".png"
        assert _goal(tape.path, events)
        cold_actions.append(report["actions"])
    assert cold_actions == [9] * 4

    tape = Recording(tmp_path / "ephemeral", terminal_reserve=8192)
    unknown = _local(UNKNOWN_SEED, tape, ledger.learner(frozen=True))
    events = _events(tape.path)
    assert unknown["actions"] == 0 and not _goal(tape.path, events)
    assert unknown["learning"]["abstention_code"] == "no_qualified_rule"
    assert not any(e["event"] in ("action_request", "action_result") for e in events)
    assert ledger.snapshot() == snapshot and ledger.training_frames() == seen
    assert profile.champion() == (None, [])


def test_relocated_menu_eligibility_is_exact_cli_mixed_only(tmp_path):
    assert GAME not in environments()
    profile = Profile(tmp_path / "profile")
    for args in (
        {"authorize": True, "authorize_learning": False, "variant": "mixed-v2"},
        {"authorize": True, "authorize_learning": True, "variant": "mixed-v2", "workflow": "dashboard"},
        {"authorize": True, "authorize_learning": True, "variant": "relative-v1"},
    ):
        with pytest.raises(ValueError, match="authorization|registered offline pointer game"):
            run(profile, GAME, **args)
    with pytest.raises(ValueError, match="registered offline pointer game"):
        evaluate(profile, GAME, authorize=True, variant="mixed-v2", workflow="dashboard")

    class Lookalike(RelocatedMenuPuzzle):
        def observe(self):
            pytest.fail("unapproved fixture must be rejected before capture")

        def act(self, _action):
            pytest.fail("unapproved fixture must be rejected before action")

    for fixture, variant in ((Lookalike, "mixed-v2"), (RelocatedMenuPuzzle, "relative-v1")):
        with pytest.raises(ValueError, match="offline reward learning scope"):
            run_hybrid(
                fixture(), (), _never_reason, max_actions=1, max_requests=0, seconds=1,
                expected_capabilities=CAPS, recording=Recording(profile.root),
                reward_policy=RegionLearner(CAPS, variant=variant),
            )


def _fixture_appearance(obs):
    """Bounded test projection; neither a state identity nor input authority."""
    from io import BytesIO

    assert obs.geometry is None and len(obs.png) <= 16_384
    with Image.open(BytesIO(obs.png)) as im:
        assert im.format == "PNG" and im.mode == "RGB" and im.size == (320, 240)
        colors = im.getcolors(8)
    return sorted([list(rgb), n] for n, rgb in colors) if colors else None


def _fit_test_contract(root, episodes, rows):
    """Test-only chain from matching committed positive training trajectories."""
    from cvplay.actions import action_dict
    from cvplay.core import Observation
    from cvplay.mixed_live_actions import validate_mixed_rule
    from cvplay.relative import RelativeSkill
    from cvplay.replay import _frame

    chains = []
    for ep in episodes:
        path = root / "sessions" / ep["session"]
        events = _events(path)
        outcome = [e for e in events if e["event"] == "action_result"]
        if not outcome[-1]["terminal"] or not all(r["reward"] > 0 for r in outcome):
            continue
        assert _goal(path, events)
        actual = [e for e in events if e["event"] == "action_request"]
        evidence = [row for row in rows if row[-1] == ep["seed"]]
        chain = []
        for order, (req, res, (_, rule, reward, _)) in enumerate(zip(actual, outcome, evidence, strict=True)):
            assert req["step"] == res["step"] == order
            assert res["reward_source"] == "native" and res["reward"] == reward
            names = (req["before"], res["after"])
            before, after = (Observation(_frame(path, n, n[:-4]), 0) for n in names)
            assert not chain or chain[-1][2].digest == before.digest
            spec = validate_mixed_rule(rule, CAPS)
            act = spec.resolve(before) if isinstance(spec, RelativeSkill) else spec
            assert action_dict(act) == req["action"]
            chain.append((rule, before, after))
        chains.append(chain)
    assert len(chains) >= 2
    edges = []
    for i, aligned in enumerate(zip(*chains, strict=True)):
        rules = {e[0] for e in aligned}
        assert len(rules) == 1
        edge = {"rule": rules.pop()}
        for name, pos in (("before", 1), ("after", 2)):
            visuals = {canonical(_fixture_appearance(e[pos])) for e in aligned}
            exact = {e[pos].digest for e in aligned}
            assert len(visuals) == 1 and "null" not in visuals
            edge[name] = dict(visual=json.loads(visuals.pop()), pin=exact.pop() if len(exact) == 1 else None)
        same = [j for j in range(i + 1) if all(c[j][1].digest == c[i][2].digest for c in chains)]
        assert len(same) <= 1
        edge["return_to"] = same[0] if same else None
        edges.append(edge)
    assert 1 <= len(edges) <= 8
    return dict(game=GAME, capabilities=CAPS.describe(), edges=edges)


def _reward_blind_fixture_worker(path, digest):
    """Private test worker; only its evaluator reads Outcome after the loop."""
    import time

    from cvplay.actions import action_dict
    from cvplay.capture_stream import LatestFrame
    from cvplay.live_revalidation import match_observation
    from cvplay.mixed_live_actions import validate_mixed_rule
    from cvplay.relative import RelativeSkill
    from cvplay.replay import _read

    data = _read(Path(path), 8192)
    assert sha256(data).hexdigest() == digest
    contract = json.loads(data)
    assert contract["game"] == GAME and contract["capabilities"] == CAPS.describe()
    edges = contract["edges"]
    assert 1 <= len(edges) <= 8

    def env_at(seed):
        game = RelocatedMenuPuzzle()
        game.reset(seed)
        return game

    def matches(obs, check):
        return _fixture_appearance(obs) == check["visual"] and check["pin"] in (None, obs.digest)

    def fresh(frame, sequence):
        return frame.sequence > sequence and 0 <= time.monotonic() - frame.observation.captured_at <= .4

    def attempt(seed, fault=None):
        game = env_at(UNKNOWN_SEED if fault == "unknown" else seed)
        assert type(game) is RelocatedMenuPuzzle and game.action_capabilities == CAPS
        other = env_at(TRAIN[0])  # Different *owned* renderer instance for development fault injection.
        mb = LatestFrame()
        previous = None
        last_seq = 0
        bounds, outcomes, actions = [], [], []
        stop = "chain_complete"
        verified = 0
        try:
            for i, edge in enumerate(edges):
                before_obs = other.observe() if fault == "first_alias" else game.observe()
                if i == 1 and fault == "next_before":
                    before_obs = other.observe()
                if i == 0 and fault == "old_before":
                    time.sleep(.43)  # Actual age; never rewrite a capture timestamp.
                before = mb.publish(before_obs)
                if (not fresh(before, last_seq) or (previous is not None and before.digest != previous)
                        or not matches(before.observation, edge["before"])):
                    stop = "unverified_before"
                    break
                spec = validate_mixed_rule(edge["rule"], CAPS)
                act = spec.resolve(before.observation) if isinstance(spec, RelativeSkill) else spec
                if act is None:
                    stop = "unresolved_action"
                    break
                CAPS.authorize(act)
                recapture = mb.publish(other.observe() if fault == "first_alias" else game.observe())
                if (not fresh(before, last_seq) or not fresh(recapture, before.sequence)
                        or match_observation(before.observation, recapture.observation, act, guarded=False) != "exact"):
                    stop = "unverified_recapture"
                    break
                bounds.append(recapture.digest)
                # Trusted synchronous in-process call. Its result belongs only
                # to the evaluator; a return is not native delivery evidence.
                outcomes.append(game.act(act))
                actions.append(action_dict(act))
                post = mb.publish(other.observe() if i == 1 and fault == "back_alias" else game.observe())
                if i == 0 and fault == "old_after":
                    time.sleep(.43)
                if i == 0 and fault == "prior_frame":
                    post = before  # Reuse actual old frame, no fabricated sequence.
                relation = edge["return_to"]
                if not fresh(post, recapture.sequence) or not matches(post.observation, edge["after"]):
                    stop = "unverified_after"
                    break
                if relation is not None and post.digest != bounds[relation]:
                    stop = "returned_to_different_frame"
                    break
                verified += 1
                last_seq, previous = post.sequence, post.digest
            # The only reward/terminal/goal access takes place after replay ends.
            terminal = bool(outcomes and outcomes[-1].terminal)
            visible_goal = game.observe().pixel(.5, .0125) == (190, 242, 80)
            assert visible_goal is terminal
            return dict(inputs=len(actions), actions=actions, verified=verified, goal=visible_goal, stop=stop,
                        initial=bounds[0] if bounds else None,
                        independent_last_reward=outcomes[-1].reward if outcomes else None)
        finally:
            mb.close()
            other.close()
            game.close()

    # Ninth and final distinct layout (the fixture cycles seeds modulo nine).
    # All faults use a separate old development layout, not this efficacy case.
    controls = ("unknown", "old_before", "old_after", "prior_frame", "back_alias", "next_before", "first_alias")
    return dict(fresh=attempt(720000008), controls={case: attempt(HOLDOUT[0], case) for case in controls})


def test_reward_blind_mixed_menu_proof_stays_inside_owned_fixture(tmp_path):
    root = tmp_path / "qualification"
    batch = [_cli(root, "learn-live-offline", "--authorize-learning", "--seconds", "10",
                  "--episodes", str(n), "--max-actions", "32") for n in (2, 4)]
    eps = batch[0]["episodes"] + batch[1]["episodes"]
    assert tuple(e["seed"] for e in eps if e["committed"]) == TRAIN
    profile = Profile(root)
    ledger = LearningLedger(profile, GAME, CAPS, read_only=True, variant="mixed-v2")
    snapshot = ledger.snapshot()
    assert {r[-1] for r in snapshot[0]} == set(TRAIN)
    contract = _fit_test_contract(root, eps, snapshot[0])
    assert [r["return_to"] for r in contract["edges"]] == [None, 0, None, None]
    data = canonical(contract).encode()
    file = tmp_path / "fixture-proof.json"
    file.write_bytes(data)
    worker = OFFLINE_CLI.split("from cvplay.cli import main", 1)[0] + """
import json, runpy
module = runpy.run_path(sys.argv[1])
print(json.dumps(module["_reward_blind_fixture_worker"](sys.argv[2], sys.argv[3])))
"""
    result = subprocess.run(
        [sys.executable, "-c", worker, str(Path(__file__).resolve()), str(file), sha256(data).hexdigest()],
        cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True, timeout=15,
    )
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["fresh"]["goal"] and report["fresh"]["inputs"] == report["fresh"]["verified"] == 4
    assert report["fresh"]["initial"] not in ledger.training_frames()[1]
    assert [a["kind"] for a in report["fresh"]["actions"]] == ["click", "tap", "tap", "click"]
    assert [a["key"] for a in report["fresh"]["actions"][1:3]] == ["escape", "enter"]
    expected = dict(unknown=(0, 0, "unverified_before"), old_before=(0, 0, "unverified_before"),
                    old_after=(1, 0, "unverified_after"), prior_frame=(1, 0, "unverified_after"),
                    back_alias=(2, 1, "returned_to_different_frame"),
                    next_before=(1, 1, "unverified_before"),
                    # The known limit: coherent wrong capture can admit one
                    # wrong click. Nothing is certified for arbitrary actors.
                    first_alias=(1, 0, "unverified_after"))
    assert set(report["controls"]) == set(expected)
    for name, (inputs, verified, stop) in expected.items():
        trial = report["controls"][name]
        assert not trial["goal"] and (trial["inputs"], trial["verified"], trial["stop"]) == (inputs, verified, stop)
    assert report["controls"]["first_alias"]["independent_last_reward"] < 0
    assert file.read_bytes() == data and ledger.snapshot() == snapshot and profile.champion() == (None, [])
