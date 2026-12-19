"""Public read-only checkpoint comparator and separate terminal goal checks."""
from contextlib import closing
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import shutil
import sqlite3

from PIL import Image
import pytest

from cvplay import checkpoint_comparison as compare
from cvplay.actions import ExtendedAction
from cvplay.cli import main
from cvplay.core import Decision, Outcome
from cvplay.tictactoe import TicTacToe


def _check_cli(root, capsys, command, *args):
    main(["--profile", str(root), command, "--game", "tictactoe", *map(str, args)])
    return json.loads(capsys.readouterr().out)


@pytest.fixture
def frozen(tmp_path, capsys):
    root = tmp_path / "profile"
    _check_cli(root, capsys, "credit-train", "--episodes", 4, "--steps", 12)
    a = _check_cli(root, capsys, "checkpoint-save")["id"]
    _check_cli(root, capsys, "checkpoint-select", a, "--expected-generation", 0, "--confirm")
    _check_cli(root, capsys, "credit-train", "--episodes", 16, "--steps", 12)
    b = _check_cli(root, capsys, "checkpoint-save")["id"]
    return root,a,b


def _outcome_from_pixels(data):
    # Test-only independent objective: read actual rendered marks, not
    # simulator winner() or comparator terminal codes.
    with Image.open(BytesIO(data), formats=["PNG"]) as image:
        rgb = image.convert("RGB")
    rows = []
    for y in range(0, 300, 100):
        row = []
        for x in range(0, 300, 100):
            row.append("X" if rgb.getpixel((x+50,y+50)) == (200,48,48) else
                       "O" if rgb.getpixel((x+20,y+50)) == (40,96,208) else "-")
        rows.append(row)
    lines = rows + [[rows[y][x] for y in range(3)] for x in range(3)]
    lines += [[rows[i][i] for i in range(3)], [rows[i][2-i] for i in range(3)]]
    if any(line == ["X"]*3 for line in lines):
        return "goal"
    if any(line == ["O"]*3 for line in lines):
        return "loss"
    return "draw" if all("-" not in row for row in rows) else "censored"


def _opts(a, b, steps):
    return ["--incumbent", a, "--challenger", b, "--split", "development", "--steps", str(steps)]


def test_cli_reports_censors_and_known_regression_without_changing_checkpoint(frozen, capsys, monkeypatch):
    root,a,b = frozen
    original = _check_cli(root,capsys,"checkpoint-list","--audit")
    db_before = {name: sha256((root/name).read_bytes()).hexdigest()
                 for name in ("knowledge.sqlite3","checkpoints.sqlite3")}
    history = []
    run = compare._run

    def independently_observe(*args, **kwargs):
        row, transitions, audit = run(*args, **kwargs)
        labels = _outcome_from_pixels(transitions[-1].after)
        history.append((row["seed"], row["reward"], labels))
        return row, transitions, audit

    monkeypatch.setattr(compare, "_run", independently_observe)
    full = _check_cli(root,capsys,"checkpoint-compare",*_opts(a,b,12))
    assert full["comparison"] == "incomplete" and len(full["pairs"])==8
    assert len(full["incomplete_seeds"])==3 and full["distinct_initial_frames"]==1
    assert full["max_steps"]==12 and not full["original_training_provenance_verified"]
    assert not full["start_novelty_checked"] and not full["evaluation_recordings_retained"] and not full["promotion"]
    expected = []
    for i, pair in enumerate(full["pairs"]):
        keys = ("incumbent","challenger") if i%2==0 else ("challenger","incumbent")
        assert pair["incumbent"]["initial_frame"]==pair["challenger"]["initial_frame"]
        for key in keys:
            row = pair[key]
            expected.append((row["seed"],row["native_return"],row["outcome"]))
            assert len(row["trajectory_sha256"])==64
    assert history==expected
    assert any(label=="goal" and native<=0 for _,native,label in history)
    assert any(label=="loss" for _,_,label in history)
    reversed_roles = _check_cli(root,capsys,"checkpoint-compare",*_opts(b,a,12))
    assert reversed_roles["comparison"]=="incomplete" and reversed_roles["regressed_seeds"]
    completed = _check_cli(root,capsys,"checkpoint-compare",*_opts(a,b,64))
    assert completed["comparison"]=="regressed" and not completed["incomplete_seeds"]
    assert completed["regressed_seeds"] and completed["goal_gain_seeds"]
    capped = _check_cli(root,capsys,"checkpoint-compare",*_opts(a,b,1))
    assert capped["comparison"]=="incomplete" and len(capped["incomplete_seeds"])==8
    assert all(pair[k]["outcome"]=="censored" and not pair[k]["terminal"]
               for k in ("incumbent","challenger") for pair in capped["pairs"])
    assert _check_cli(root,capsys,"checkpoint-list","--audit")==original
    assert original["active"]=={"generation":1,"checkpoint":a}
    assert db_before == {name: sha256((root/name).read_bytes()).hexdigest() for name in db_before}


def test_public_comparison_can_only_attest_rebuilt_evaluation_not_old_training_logs(frozen, tmp_path, capsys):
    root,a,b = frozen
    clone = tmp_path / "clone"
    shutil.copytree(root,clone,ignore=shutil.ignore_patterns("sessions","*-shm","*-wal"))
    assert not (clone/"sessions").exists()
    first = _check_cli(root,capsys,"checkpoint-compare",*_opts(a,b,12))
    second = _check_cli(clone,capsys,"checkpoint-compare",*_opts(a,b,12))
    assert first==second and not second["original_training_provenance_verified"]
    assert not (clone/"sessions").exists()


@pytest.mark.parametrize("role,expected", [("goal", 1), ("loss", -1), ("draw", 0)])
def test_terminal_step_mapping_on_played_visible_boards(monkeypatch, tmp_path, role, expected):
    our_moves, their_moves = {
        "goal": ((0,0,1,2), (3,4)),
        "loss": ((0,1,8), (3,4,5)),
        "draw": ((0,2,3,7,8), (1,4,5,6)),
    }[role]

    class FixedOpponent(TicTacToe):
        def reset(self, seed):
            super().reset(seed)
            self.moves = iter(their_moves)

        def _opponent_move(self):
            return next(self.moves)

    class Scripted:
        def __init__(self, *args):
            self.moves = iter(our_moves)

        def decide_action(self, observation, capabilities, history, goal):
            cell = next(self.moves)
            point = [((cell%3)+.5)/3, ((cell//3)+.5)/3]
            return Decision(ExtendedAction.parse(dict(kind="click",point=point,button="left")))

    run = compare._run
    checked = []
    def observe(*args, **kwargs):
        row, transitions, audit = run(*args, **kwargs)
        checked.append(_outcome_from_pixels(transitions[-1].after))
        return row,transitions,audit

    monkeypatch.setattr(compare, "CreditPolicy", Scripted)
    monkeypatch.setattr(compare, "_run", observe)
    row = compare._evaluate(tmp_path,FixedOpponent,"goal",{},0,12)
    assert checked==[role] and row["outcome"]==role and row["final_native_reward"]==expected
    if role=="goal":
        assert row["native_return"]==0  # Invalid earlier move, real later win.


def test_unknown_feedback_cannot_be_a_loss_or_a_win(tmp_path):
    class MissingReward(TicTacToe):
        def act(self,action):
            taken = super().act(action)
            return Outcome(None,taken.terminal)

    with pytest.raises(ValueError,match="requires native offline feedback"):
        compare._evaluate(tmp_path,MissingReward,"goal",{},0,2)


@pytest.mark.parametrize("damage", ["size_blob", "payload_and_size_blobs", "wrong_small_declared_size"])
def test_compare_rejects_malformed_checkpoint_without_materializing(frozen, capsys, monkeypatch, damage):
    root,a,b = frozen
    db_path = root/"checkpoints.sqlite3"
    update = {
        "size_blob": "bytes=zeroblob(8388608)",
        "payload_and_size_blobs": "payload=zeroblob(8388608), bytes=zeroblob(8388608)",
        "wrong_small_declared_size": "payload=CAST(zeroblob(8388608) AS TEXT), bytes=1",
    }[damage]
    with closing(sqlite3.connect(db_path)) as db,db:
        db.execute(f"UPDATE checkpoints SET {update} WHERE id=?",(a,))
    original = compare.CheckpointStore.connect
    sizes = []
    queries = []

    def connection(self):
        db = original(self)
        def rows(cursor,row):
            sizes.extend(len(x) for x in row if isinstance(x,(bytes,str)))
            assert all(not isinstance(x,bytes) for x in row)
            return row
        db.row_factory = rows
        db.set_trace_callback(queries.append)
        return db

    monkeypatch.setattr(compare.CheckpointStore,"connect",connection)
    with pytest.raises(SystemExit) as exc:
        _check_cli(root,capsys,"checkpoint-compare",*_opts(a,b,12))
    assert exc.value.code==2
    assert not capsys.readouterr().out and sizes and max(sizes)<8*1024*1024
    assert any("THEN bytes END" in query for query in queries)
    assert not any("THEN payload END" in query for query in queries)

def test_comparison_does_not_infer_an_active_checkpoint_or_create_a_profile(tmp_path,capsys):
    path = tmp_path / "not-created"
    for ids in (("selected","0"*64),("0"*64,"0"*64),("0"*64,"1"*64)):
        with pytest.raises(SystemExit) as exc:
            _check_cli(path,capsys,"checkpoint-compare",*_opts(*ids,12))
        assert exc.value.code==2 and not capsys.readouterr().out
        assert not path.exists()

def test_new_comparison_refuses_nonstandard_registry_without_changing_legacy_loader(tmp_path,capsys):
    path = tmp_path / "profile"
    path.mkdir()
    with closing(sqlite3.connect(path/"checkpoints.sqlite3")) as db,db:
        db.execute("PRAGMA encoding='UTF-16BE'")
        db.execute("CREATE TABLE encoding_marker (id INTEGER)")
    _check_cli(path,capsys,"credit-train","--episodes",2,"--steps",8)
    a = _check_cli(path,capsys,"checkpoint-save")["id"]
    _check_cli(path,capsys,"credit-train","--episodes",1,"--steps",8)
    b = _check_cli(path,capsys,"checkpoint-save")["id"]
    legacy = _check_cli(path,capsys,"credit-evaluate","--checkpoint",a,"--steps",8,"--split","development")
    assert legacy["checkpoint"]==a
    with pytest.raises(SystemExit) as exc:
        _check_cli(path,capsys,"checkpoint-compare",*_opts(a,b,8))
    assert exc.value.code==2 and not capsys.readouterr().out
