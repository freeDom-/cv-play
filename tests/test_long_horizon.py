import random
from dataclasses import replace
from io import BytesIO

import pytest
from PIL import Image

from cvplay.long_horizon import Window, episode_windows, prioritized_sample
from cvplay.replay import Transition


def frame(color):
    data = BytesIO()
    Image.new("RGB", (48, 48), color).save(data, format="PNG")
    return data.getvalue()


def episode(terminal=True):
    frames = [frame((i * 40, 10, 10)) for i in range(4)]
    return [Transition("a" * 32, i, frames[i], frames[i + 1], "a",
                       1 if i == 2 else 0, "native", terminal and i == 2)
            for i in range(3)]


def test_native_terminal_and_truncation():
    windows = episode_windows(episode(), horizon=3)
    assert [len(w.transitions) for w in windows] == [3, 2, 1]
    assert windows[0].target_parts(.5) == (.25, 0)
    truncated = episode_windows(episode(False), horizon=3)
    assert truncated[0].target_parts(.5) == (.25, .125)
    assert truncated[-1].target_parts(.5) == (1, .5)
    assert episode_windows(episode(), horizon=1)[0].target_parts(.5) == (0, .5)


@pytest.mark.parametrize("change", [{"session": "b" * 32}, {"step": 3},
                                    {"before": b"mismatch"}, {"reward_source": "visual_proxy"},
                                    {"reward": None}, {"after": b""}, {"session": None}])
def test_reject_cross_episode_and_non_native(change):
    rows = episode()
    rows[1] = replace(rows[1], **change)
    with pytest.raises(ValueError):
        episode_windows(rows)
    with pytest.raises(ValueError):
        Window(tuple(rows))


def test_reject_premature_terminal():
    rows = episode()
    rows[0] = replace(rows[0], terminal=True)
    with pytest.raises(ValueError, match="Noncontiguous"):
        episode_windows(rows)


def test_prioritized_sampling_is_reproducible_and_bounded():
    windows = episode_windows(episode())
    a = prioritized_sample(windows, random.Random(7), 16)
    assert a == prioritized_sample(windows, random.Random(7), 16)
    assert all(0 < weight <= 1 for _, weight in a)
    uniform = prioritized_sample(windows, random.Random(7), 16, alpha=0)
    assert all(weight == 1 for _, weight in uniform)
    for count in (0, 17, True):
        with pytest.raises(ValueError):
            prioritized_sample(windows, random.Random(7), count)


def test_numeric_optimizer_resume_and_comparison(tmp_path):
    torch = pytest.importorskip("torch")
    from cvplay.algorithms import create_algorithm
    from cvplay.dqn import DQNTrainer
    from cvplay.dqn_resume import checkpoint, restore
    from cvplay.long_horizon import update_windows
    from cvplay.qualification_v2 import train_comparison, evaluate_comparison
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        trainer = DQNTrainer(create_algorithm("neural-v1", keys=("a", "s"), seed=4))
        windows = episode_windows(episode())
        rng = random.Random(12)
        update_windows(trainer, prioritized_sample(windows, rng, 3))
        ident, data = checkpoint(trainer, rng)
        resumed, other = restore(ident, data, expected_keys=("a", "s"))
        for _ in range(9):
            assert update_windows(trainer, prioritized_sample(windows, rng, 3)) == update_windows(
                resumed, prioritized_sample(windows, other, 3))
        assert checkpoint(trainer, rng) == checkpoint(resumed, other)
        root = tmp_path / "compare"
        trained = train_comparison(root, games=("strategy",),
                                   algorithms=("dqn-v1", "dqn-nstep-v1"),
                                   episodes=2, steps=4, repetitions=1)
        row = trained["games"]["strategy"]["algorithms"]["dqn-nstep-v1"][0]
        assert row["updates"] == 2 and row["sequence_replay"]["multi_step"] > 0
        assert not trained["holdout_evaluated"]
        assert evaluate_comparison(root, trained["artifact"])["holdout_evaluated"]
    finally:
        torch.set_num_threads(previous)


def test_one_step_window_matches_legacy_update():
    torch = pytest.importorskip("torch")
    from cvplay.algorithms import create_algorithm
    from cvplay.dqn import DQNTrainer
    from cvplay.long_horizon import update_windows
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        a = DQNTrainer(create_algorithm("neural-v1", keys=("a", "s"), seed=2))
        b = DQNTrainer(create_algorithm("neural-v1", keys=("a", "s"), seed=2))
        rows = episode()
        windows = episode_windows(rows, horizon=1)
        assert a.update(rows) == update_windows(b, [(w, 1.) for w in windows])
        assert a.policy.export_state() == b.policy.export_state()
        with pytest.raises(ValueError):
            update_windows(b, [(windows[0], float("nan"))])
    finally:
        torch.set_num_threads(previous)
