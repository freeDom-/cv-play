"""Public offline checkpoint selection and read-only history regression tests."""
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import subprocess
import sys

import pytest

from cvplay import checkpoints
from cvplay.app_profiles import ManagedProfiles
from cvplay.checkpoints import CheckpointStore, MAX_SELECTIONS
from cvplay.cli import main
from cvplay.credit import train_credit
from cvplay.storage import Profile


_GAME = "tictactoe"
_NO_NETWORK_CLI = """
import runpy
import sys
def deny_socket(event, args):
    if event.startswith("socket."):
        raise RuntimeError("Checkpoint fixture must not use Python sockets")
sys.addaudithook(deny_socket)
runpy.run_module("cvplay.cli", run_name="__main__")
"""


def _cli(*argv):
    result = subprocess.run(
        [sys.executable, "-B", "-c", _NO_NETWORK_CLI, *map(str, argv)],
        cwd=Path(__file__).resolve().parents[1], check=True, capture_output=True,
        text=True, timeout=30,
    )
    return json.loads(result.stdout)


def _fingerprints(root):
    # A mode=ro WAL reader may create -shm and an empty -wal. Hash every
    # persistent byte, including a nonempty WAL, but not coordination metadata.
    return {str(path.relative_to(root)): sha256(path.read_bytes()).hexdigest()
            for path in root.rglob("*") if path.is_file() and not path.name.endswith(".sqlite3-shm")
            and not (path.name.endswith(".sqlite3-wal") and not path.stat().st_size)}


def test_cli_audits_behavioral_rollback_and_restored_registry(tmp_path):
    workspace = tmp_path / "workspace"
    profile_id = ManagedProfiles(workspace).create({
        "label": "Offline credit rollback", "game": _GAME, "capabilities": None,
    })["id"]
    profile = workspace / "profiles" / profile_id

    def credit(command, *args, root=profile):
        return _cli("--profile", root, command, "--game", _GAME, *args)

    def evaluate(*, root=profile):
        return credit("credit-evaluate", "--checkpoint", "selected", "--steps", 12,
                      "--split", "development", root=root)

    def select(checkpoint, prior):
        return credit("checkpoint-select", checkpoint, "--expected-generation", prior, "--confirm")

    credit("credit-train", "--episodes", 4, "--steps", 12)
    a = credit("checkpoint-save")["id"]
    assert credit("checkpoint-list", "--audit")["selections"] == []
    assert select(a, 0) == {"generation": 1, "checkpoint": a}
    original = evaluate()
    credit("credit-train", "--episodes", 16, "--steps", 12)
    b = credit("checkpoint-save")["id"]
    assert b != a
    assert select(b, 1) == {"generation": 2, "checkpoint": b}
    replacement = evaluate()
    assert original["results"]["baseline"] == replacement["results"]["baseline"]
    first, second = original["results"]["candidate"], replacement["results"]["candidate"]
    assert len(first) == len(second) == 8
    for old, new in zip(first, second):
        assert (old["seed"], old["initial_frame"]) == (new["seed"], new["initial_frame"])
        # Credit uses the local model protocol; those decisions are not LLM calls.
        assert old["http_requests"] == new["http_requests"] == 0
    assert first != second  # A different checksum alone is not behavioral evidence.
    assert select(a, 2) == {"generation": 3, "checkpoint": a}
    assert evaluate() == original  # New subprocess; actual game rollouts, not just pointer checks.

    before = _fingerprints(profile)
    audit = credit("checkpoint-list", "--audit")
    assert _fingerprints(profile) == before
    assert audit["active"] == {"generation": 3, "checkpoint": a}
    assert audit["selections"] == [
        {"generation": 1, "checkpoint": a, "returned_to_generation": None},
        {"generation": 2, "checkpoint": b, "returned_to_generation": None},
        {"generation": 3, "checkpoint": a, "returned_to_generation": 1},
    ]
    assert [cp["revision"] for cp in audit["checkpoints"]] == [4, 20]
    assert not any(audit[key] for key in ("selection_history_authenticated", "evaluated", "promotion"))
    assert set(credit("checkpoint-list")) == {"checkpoints", "active"}

    backups = tmp_path / "backups"
    saved = _cli("workspace-storage", "backup", "--workspace", workspace, "--backup", backups)
    backup = backups / saved["id"]
    assert _cli("workspace-storage", "verify", "--backup", backup)["verified"]
    restored = tmp_path / "restored"
    assert _cli("workspace-storage", "restore", "--workspace", restored, "--backup", backup)["restored"]
    restored_profile = restored / "profiles" / profile_id
    assert credit("checkpoint-list", "--audit", root=restored_profile) == audit
    assert evaluate(root=restored_profile) == original


@pytest.mark.parametrize("damage", [
    "gap", "dangling", "corrupt", "bytes_blob", "scope_blob", "environment_blob", "too_many", "wrong_game",
])
def test_audit_rejects_invalid_registry_without_rewriting(tmp_path, capsys, damage):
    root = tmp_path / "profile"
    profile = Profile(root)
    train_credit(profile, _GAME, episodes=2, max_steps=12)
    store = CheckpointStore(profile, _GAME)
    a = store.save()
    store.select(a, expected_generation=0, confirm=True)
    train_credit(profile, _GAME, episodes=1, max_steps=12)
    b = store.save()
    store.select(b, expected_generation=1, confirm=True)
    # The newer pointer is otherwise valid: an older damaged row must not be ignored.
    connection = store.connect()
    connection.execute("PRAGMA foreign_keys=OFF")
    with closing(connection) as db, db:
        if damage == "gap":
            db.execute("DELETE FROM selections WHERE ordinal=1")
        elif damage == "dangling":
            db.execute("UPDATE selections SET checkpoint=? WHERE ordinal=1", ("0" * 64,))
        elif damage == "corrupt":
            db.execute("UPDATE checkpoints SET payload=replace(payload,'credit-v1','credit-v2') WHERE id=?", (a,))
        elif damage == "bytes_blob":
            db.execute("UPDATE checkpoints SET bytes=zeroblob(8388608) WHERE id=?", (a,))
        elif damage == "too_many":
            db.executemany("INSERT INTO selections VALUES (?,?)",
                           ((i, b) for i in range(3, MAX_SELECTIONS + 2)))
    if damage in ("scope_blob", "environment_blob"):
        with closing(profile.connect()) as db, db:
            if damage == "scope_blob":
                db.execute("UPDATE credit_scope SET scope=zeroblob(8388608) WHERE id=1")
            else:
                db.execute("UPDATE metadata SET value=zeroblob(8388608) WHERE key='environment'")
    before = _fingerprints(root)
    game = "platformer" if damage == "wrong_game" else _GAME
    with pytest.raises(SystemExit) as exc:
        main(["--profile", str(root), "checkpoint-list", "--audit", "--game", game])
    assert exc.value.code == 2
    captured = capsys.readouterr()
    assert not captured.out and "Cannot audit checkpoint history" in captured.err
    assert a not in captured.err and b not in captured.err
    assert _fingerprints(root) == before


def test_audit_does_not_create_new_profile_or_checkpoint_database(tmp_path, capsys):
    for root in (tmp_path / "not-created", tmp_path / "no-checkpoint-store"):
        if root.name == "no-checkpoint-store":
            train_credit(Profile(root), _GAME, episodes=1, max_steps=8)
        before = _fingerprints(root)
        with pytest.raises(SystemExit) as exc:
            main(["--profile", str(root), "checkpoint-list", "--audit", "--game", _GAME])
        assert exc.value.code == 2
        assert not capsys.readouterr().out
        assert _fingerprints(root) == before
        assert not (root / "checkpoints.sqlite3").exists()
    assert not (tmp_path / "not-created").exists()

def test_audit_resolves_profile_ancestor_alias_once(tmp_path, monkeypatch):
    def prepare(parent, episodes):
        root = parent / "profile"
        profile = Profile(root)
        train_credit(profile, _GAME, episodes=episodes, max_steps=12)
        store = CheckpointStore(profile, _GAME)
        digest = store.save()
        store.select(digest, expected_generation=0, confirm=True)
        return digest

    first, second = tmp_path / "first", tmp_path / "second"
    a, b = prepare(first, 1), prepare(second, 2)
    assert a != b
    alias = tmp_path / "alias"
    try:
        alias.symlink_to(first, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("directory aliases are not available")
    original_open = checkpoints._open_existing_database

    def change_alias_after_open(path, **kwargs):
        db = original_open(path, **kwargs)
        if path.name == "knowledge.sqlite3" and alias.resolve() == first.resolve():
            alias.unlink()
            alias.symlink_to(second, target_is_directory=True)
        return db

    monkeypatch.setattr(checkpoints, "_open_existing_database", change_alias_after_open)
    assert checkpoints.audit_checkpoint_history(alias / "profile", _GAME)["active"]["checkpoint"] == a

def test_audit_and_legacy_evaluation_keep_compatible_knowledge_text_encodings(tmp_path):
    root = tmp_path / "profile"
    root.mkdir()
    with closing(sqlite3.connect(root / "knowledge.sqlite3")) as db, db:
        db.execute("PRAGMA encoding='UTF-16'")
        db.execute("CREATE TABLE encoding_marker (id INTEGER)")
    profile = Profile(root)
    train_credit(profile, _GAME, episodes=1, max_steps=8)
    store = CheckpointStore(profile, _GAME)
    digest = store.save()
    store.select(digest, expected_generation=0, confirm=True)
    with closing(profile.connect()) as db:
        assert db.execute("PRAGMA encoding").fetchone()[0] in ("UTF-16le", "UTF-16be")
    evaluated = _cli("--profile", root, "credit-evaluate", "--game", _GAME,
                     "--checkpoint", "selected", "--steps", 8, "--split", "development")
    assert evaluated["checkpoint"] == digest and evaluated["revision"] == 1
    assert checkpoints.audit_checkpoint_history(root, _GAME)["active"]["checkpoint"] == digest
