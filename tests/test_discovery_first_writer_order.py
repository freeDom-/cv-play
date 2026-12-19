"""Public audit constraints over actual recorded and indexed fixture contexts."""

from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import shutil
import sqlite3
from uuid import uuid4

import pytest

from cvplay import discovery_route_qualification as fixture
from cvplay.cli import main
from cvplay.discovery_candidate_route import verify_candidate_raw_recordings, verify_candidate_route
from cvplay.discovery_clip import _SECURE_OPEN
from cvplay.discovery_evidence import MAX_IMPORTS
from cvplay.discovery_state_audit import _first_writer_feasibility
from cvplay.discovery_states import ORIGIN
from cvplay.storage import Profile


def _cli(root, capsys, command, *args):
    main(["--profile", str(root), command, *map(str, args)])
    return json.loads(capsys.readouterr().out)


def _records(root):
    database = root / "knowledge.sqlite3"
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as db:
        return (
            db.execute("SELECT session FROM discovery_recordings_v1 ORDER BY rowid").fetchall(),
            db.execute("SELECT session,evidence FROM discovery_state_session_v1 ORDER BY session").fetchall(),
            db.execute("SELECT scope,exact,context,session,ordinal FROM discovery_state_v1 ORDER BY scope,exact,context").fetchall(),
        )


def _persistent(root):
    names = [root / "knowledge.sqlite3", *sorted((root / "sessions").glob("*/*"))]
    return {str(path.relative_to(root)): sha256(path.read_bytes()).hexdigest() for path in names}


def _audit(root, capsys):
    before = _persistent(root)
    plain = _cli(root, capsys, "discovery-state-audit")
    asked = _cli(root, capsys, "discovery-state-audit", "--check-rebuild-order")
    proof = asked.pop("first_writer_order")
    assert plain == asked
    assert _persistent(root) == before
    for field in ("original_order_verified", "record_origin_verified", "raw_recordings_checked"):
        assert not proof[field]
    return plain, proof


def test_rebuild_order_checks_real_owners_across_shared_keys(tmp_path, capsys):
    source = tmp_path / "source"
    candidate = fixture._train_fixture(source)
    raw = _persistent(source)
    imported, receipts, version = _records(source)
    a, b, c = (r[0] for r in imported)
    plain, proof = _audit(source, capsys)
    assert plain["status"] == "structurally_consistent"
    assert proof["feasible"] is True and proof["distinct_precedence_constraints"] == 2

    # Start with exactly the same raw traces and import order, but use b as the
    # first indexed session. Each public importer and index invocation must work.
    alternate = tmp_path / "alternate"
    Profile(alternate).bind_environment(fixture._EVIDENCE_FORMAT_ENV)
    shutil.copytree(source / "sessions", alternate / "sessions")
    for session in (a, b, c):
        assert _cli(alternate, capsys, "discovery-import", session,
                    "--game", fixture._GAME)["status"] == "imported"
    alias = uuid4().hex
    shutil.copytree(alternate / "sessions" / a, alternate / "sessions" / alias)
    duplicate = _cli(alternate, capsys, "discovery-import", alias, "--game", fixture._GAME)
    assert duplicate["status"] == "duplicate" and duplicate["source_session"] == a
    with pytest.raises(SystemExit) as exc:
        _cli(alternate, capsys, "discovery-state-index", alias)
    assert exc.value.code == 2
    capsys.readouterr()
    for session in (b, a, c):
        assert _cli(alternate, capsys, "discovery-state-index", session)["status"] == "indexed"

    alt_imported, alt_receipts, alt_version = _records(alternate)
    assert alt_imported == imported and alt_receipts == receipts
    changed = [(left, right) for left, right in zip(version, alt_version) if left != right]
    assert len(changed) == 3 and all(left[:3] == right[:3] for left, right in changed)
    assert all((left[3], right[3]) == (a, b) for left, right in changed)
    alternate_plain, alternate_proof = _audit(alternate, capsys)
    assert alternate_plain == plain and alternate_proof == proof
    start = alternate / "sessions" / b / (fixture._screen(0).digest + ".png")
    match = _cli(alternate, capsys, "discovery-state-query", b, start, "--context", ORIGIN)
    assert match["status"] == "exact" and match["match"]["session"] == b and match["match"]["ordinal"] == 0

    # Change one representative in a separate disposable copy to the other
    # proven valid row for the same shared key. The remaining shared keys still
    # require the opposite order, so no complete-session order can explain it.
    crossed = tmp_path / "crossed"
    shutil.copytree(source, crossed, ignore=shutil.ignore_patterns("*-wal", "*-shm"))
    original, replacement = changed[0]
    with closing(sqlite3.connect(crossed / "knowledge.sqlite3")) as db, db:
        assert db.execute("""UPDATE discovery_state_v1 SET session=?,ordinal=?
                            WHERE scope=? AND exact=? AND context=?""",
                          (*replacement[3:], *original[:3])).rowcount == 1
    crossed_plain, crossed_proof = _audit(crossed, capsys)
    assert crossed_plain == plain
    assert crossed_proof["feasible"] is False and crossed_proof["reason"] == "precedence_cycle"
    assert crossed_proof["distinct_precedence_constraints"] == 4 and crossed_proof["indexed_receipts"] == 3
    assert not crossed_plain["repaired"] and not crossed_plain["pixels_verified"]
    assert verify_candidate_route(crossed, candidate.data, expected_digest=candidate.digest,
                                  expected_scope_sha256=fixture._SCOPE) == candidate
    if _SECURE_OPEN:
        assert verify_candidate_raw_recordings(
            crossed, candidate.data, raw_recordings_root=crossed / "sessions",
            expected_digest=candidate.digest, expected_scope_sha256=fixture._SCOPE,
        ) == (candidate, 3)
    assert _persistent(source) == raw


def test_order_verdict_unavailable_without_structurally_valid_index(tmp_path, capsys):
    empty = tmp_path / "unindexed"
    Profile(empty)
    plain, proof = _audit(empty, capsys)
    assert plain["status"] == "not_indexed" and proof["reason"] == "no_indexed_receipts"
    assert proof["feasible"] is proof["distinct_precedence_constraints"] is None
    existing = tmp_path / "inconsistent"
    fixture._train_fixture(existing)
    with closing(sqlite3.connect(existing / "knowledge.sqlite3")) as db, db:
        db.execute("UPDATE discovery_state_v1 SET ordinal=ordinal+999")
    plain, proof = _audit(existing, capsys)
    assert plain["issues"]["invalid_representatives"] > 0
    assert proof["reason"] == "structural_issues" and proof["feasible"] is None

def test_bounded_session_graph_does_not_report_an_order():
    sessions = set(range(MAX_IMPORTS))
    edges = {session: sessions - {session} for session in sessions}
    result = _first_writer_feasibility(edges, "structurally_consistent", MAX_IMPORTS)
    assert result["distinct_precedence_constraints"] == MAX_IMPORTS * (MAX_IMPORTS - 1)
    assert result["feasible"] is False
    assert set(result) == {"feasible","reason","indexed_receipts","distinct_precedence_constraints","scope",
                           "original_order_verified","record_origin_verified","raw_recordings_checked"}
