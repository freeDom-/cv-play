"""Authorization and allowlist regressions run without the provider installed."""
import pytest

from cvplay.credit import train_credit,evaluate_credit
from cvplay.external_games import train_external,evaluate_external,external_report
from cvplay.storage import Profile


def test_cli_requires_explicit_authorization(tmp_path):
    from cvplay.cli import main
    path=tmp_path/"unused"
    with pytest.raises(SystemExit) as exc:
        main(["--profile",str(path),"external-train","--game","external-frozen-lake"])
    assert exc.value.code==2
    assert not path.exists()


def test_public_credit_api_requires_explicit_external_scope(tmp_path):
    profile=Profile(tmp_path)
    for operation in (train_credit,evaluate_credit):
        with pytest.raises(ValueError,match="authorization"):
            operation(profile,"external-frozen-lake",external=True)
    for operation in (train_external,evaluate_external):
        with pytest.raises(ValueError,match="Invalid credit game"):
            operation(profile,"arbitrary-module:Game",authorize=True)
    profile.check_environment("other")


def test_unknown_audit_and_dependency_error(tmp_path,monkeypatch):
    from cvplay import external_games
    profile=Profile(tmp_path)
    with pytest.raises(ValueError,match="No external evaluations"):
        external_report(profile,"a"*32)
    def missing(name):
        raise external_games.PackageNotFoundError(name)
    monkeypatch.setattr(external_games,"version",missing)
    with pytest.raises(RuntimeError,match="optional external"):
        train_external(profile,"external-frozen-lake",episodes=1,authorize=True)
    profile.check_environment("other")
