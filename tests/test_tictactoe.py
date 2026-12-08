import pytest

from cvplay.actions import ExtendedAction
from cvplay.core import Outcome
from cvplay.discovery import AdaptiveActionModel
from cvplay.engine import run_episode, train_iteration
from cvplay.storage import Profile
from cvplay.tictactoe import TicTacToe, winner


def click(cell):
    return ExtendedAction.parse(dict(kind="click", point=[((cell % 3)+.5)/3, ((cell // 3)+.5)/3],
                                     button="left"))


class ScriptedOpponent(TicTacToe):
    def reset(self, seed):
        super().reset(seed)
        self.moves = iter((3, 4, 5))

    def _opponent_move(self):
        return next(self.moves)


def test_native_turns_illegal_move_and_win():
    env = ScriptedOpponent()
    initial = env.observe().digest
    assert env.act(click(0)) == Outcome(0, False)
    assert env.observe().digest != initial
    unchanged = env.observe().digest
    assert env.act(click(0)) == Outcome(-1, False)
    assert env.observe().digest == unchanged
    assert env.act(click(1)) == Outcome(0, False)
    assert env.act(click(2)) == Outcome(1, True)
    assert winner(env.board) == "X"
    with pytest.raises(RuntimeError, match="terminal"):
        env.act(click(8))


def test_native_loss_and_draw():
    env = ScriptedOpponent()
    for cell in (0, 1):
        assert env.act(click(cell)) == Outcome(0, False)
    assert env.act(click(8)) == Outcome(-1, True)
    class DrawOpponent(ScriptedOpponent):
        def reset(self, seed):
            super().reset(seed)
            self.moves = iter((1, 4, 5, 6))
    env = DrawOpponent()
    for cell in (0, 2, 3, 7):
        assert env.act(click(cell)) == Outcome(0, False)
    assert env.act(click(8)) == Outcome(0, True)
    assert winner(env.board) is None


def test_seeded_opponent_and_tactical_block():
    first, second = TicTacToe(), TicTacToe()
    for env in (first, second):
        env.reset(15)
        env.act(click(0))
    assert first.board == second.board
    env = TicTacToe()
    env.board = ["X", "X", None, None, "O", None, None, None, None]
    assert env._opponent_move() == 2


def test_generic_visual_explorer_and_training_contract(tmp_path):
    profile = Profile(tmp_path)
    result = run_episode(TicTacToe(), profile, AdaptiveActionModel(), "Discover", learn=True, max_steps=30)
    assert result.steps > 0 and result.unknown_rewards == 0
    assert all(row["reward_source"] == "native" for row in profile.history())
    # No claim of strategic mastery: this verifies the game-independent broker
    # and promotion gate with adversarial, delayed objective rewards.
    training = train_iteration(TicTacToe, profile, AdaptiveActionModel(), "Discover", episodes=2, max_steps=20)
    assert len(training["training_sessions"]) == 2
    assert training["coverage"]["evaluation_episodes"] == 4


def test_board_cli(tmp_path, capsys):
    import json
    from cvplay.cli import main
    main(["--profile", str(tmp_path), "train-demo", "--game", "tictactoe",
          "--offline", "--iterations", "1", "--episodes", "2"])
    result = json.loads(capsys.readouterr().out)
    assert len(result["training_sessions"]) == 2


def test_rendered_grid_lines_are_not_legal_moves():
    env = TicTacToe()
    before = env.observe().digest
    for point in ([100/299, .5], [.5, 200/299], [98/299, .5]):
        action = ExtendedAction.parse(dict(kind="click", point=point, button="left"))
        assert env.act(action) == Outcome(-1, False)
        assert env.observe().digest == before
    assert env.act(click(4)) == Outcome(0, False)
