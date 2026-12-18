from dataclasses import FrozenInstanceError
from hashlib import sha256
import json

import pytest

from cvplay import discovery_candidate_route
from cvplay.discovery_candidate_route import compile_candidate_route, main, verify_candidate_route
from cvplay.discovery_route_receipts import make_route_receipt
from cvplay.storage import canonical
from test_discovery_route_holdout import B, C, GOAL, START, S1, S2, TRIAL, database, row


def compile_route(receipt, trial=TRIAL):
    scope = json.loads(receipt.data)["discovery_scope_sha256"]
    return compile_candidate_route("unused", receipt.data, receipt_sha256=receipt.digest,
                                   expected_scope_sha256=scope, trial=trial)


def verify(candidate, scope):
    return verify_candidate_route("unused", candidate.data, expected_digest=candidate.digest,
                                  expected_scope_sha256=scope)


def test_compile_and_verify_preserve_exact_route_and_lineage(database):
    db, receipt = database
    trial_hash = row(db, TRIAL, 0.4, outcomes=(C, B))
    candidate = compile_route(receipt)
    payload = json.loads(candidate.data)
    assert payload["route_receipt"] == json.loads(receipt.data)
    assert payload["route_receipt"]["steps"][0]["before"] == START
    assert payload["route_receipt"]["steps"][0]["expected_after"] == GOAL
    assert payload["offline_replay"]["trial_evidence_sha256"] == trial_hash
    assert payload["offline_replay"]["replayed_transitions"] == 1
    assert not payload["offline_replay"]["capture_independence_verified"]
    assert not payload["offline_replay"]["verified_delivery"]
    assert not any(payload[k] for k in ("promotion", "approved_for_play", "executable"))
    assert candidate == compile_route(receipt) == verify(candidate, payload["scope_sha256"])
    with pytest.raises(FrozenInstanceError):
        candidate.data = b"changed"


def test_rejects_scope_and_evidence_drift(database):
    db, receipt = database
    row(db, TRIAL, 0.4, outcomes=(C, B))
    candidate = compile_route(receipt)
    scope = json.loads(candidate.data)["scope_sha256"]
    with pytest.raises(ValueError, match="scope mismatch"):
        verify(candidate, "0" * 64)
    with pytest.raises(ValueError, match="digest mismatch"):
        verify_candidate_route("unused", candidate.data, expected_digest="0" * 64,
                               expected_scope_sha256=scope)
    row(db, TRIAL, 0.7, outcomes=(C, B))
    with pytest.raises(ValueError, match="differs from checked evidence"):
        verify(candidate, scope)
    row(db, S1, 0.8)
    with pytest.raises(ValueError, match="no longer matches"):
        verify(candidate, scope)


def test_missing_geometry_and_unbound_profiles_do_not_compile(database):
    db, receipt = database
    row(db, TRIAL, 0.4, outcomes=(C, B))
    with db:
        db.execute("DELETE FROM metadata")
    with pytest.raises(ValueError, match="Profile binding"):
        compile_route(receipt)
    with db:
        db.execute("INSERT INTO metadata VALUES ('environment', 'windows')")
    for session, elapsed, outcomes in [(S1, 0.2, (B,)), (S2, 0.3, (B,)), (TRIAL, 0.4, (C, B))]:
        row(db, session, elapsed, outcomes=outcomes, capture_size=None)
    receipt = make_route_receipt("unused", [S1, S2], START, GOAL)
    with pytest.raises(ValueError, match="Unsupported native candidate route scope"):
        compile_route(receipt)


def test_rejects_copied_trial_and_forged_authority(database):
    db, receipt = database
    row(db, TRIAL, 0.4)
    with pytest.raises(ValueError, match="no distinct observed transition content"):
        compile_route(receipt)
    row(db, TRIAL, 0.4, outcomes=(C, B))
    payload = json.loads(compile_route(receipt).data)
    payload["approved_for_play"] = True
    payload["offline_replay"]["capture_independence_verified"] = True
    changed = canonical(payload).encode()
    with pytest.raises(ValueError, match="differs from checked evidence"):
        verify_candidate_route("unused", changed, expected_digest=sha256(changed).hexdigest(),
                               expected_scope_sha256=payload["scope_sha256"])


def test_cli_compiles_and_verifies_the_artifact(database, capsys, monkeypatch):
    db, receipt = database
    row(db, TRIAL, 0.4, outcomes=(C, B))
    scope = json.loads(receipt.data)["discovery_scope_sha256"]
    monkeypatch.setattr(discovery_candidate_route, "_read_receipt", lambda _: receipt.data)
    common = ["--profile", "unused", "--scope-sha256", scope]
    main(["compile", *common, "--receipt", "unused.json",
          "--receipt-sha256", receipt.digest, "--trial", TRIAL])
    data = capsys.readouterr().out.encode()
    assert data == compile_route(receipt).data
    monkeypatch.setattr(discovery_candidate_route, "_read_local_artifact", lambda *_: data)
    main(["verify", *common, "--candidate", "unused.json",
          "--candidate-sha256", sha256(data).hexdigest()])
    output = json.loads(capsys.readouterr().out)
    assert output["offline_evidence_matches"] and not output["executable"]
