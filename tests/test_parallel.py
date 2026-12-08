import json
from pathlib import Path
import pytest

from cvplay.parallel import collect_parallel,benchmark_parallel


def test_parallel_native_profiles_and_deterministic_order(tmp_path):
    root=tmp_path/"parallel"
    report=collect_parallel(root,workers=2,episodes=4,seed=10)
    assert report==json.loads((root/"manifest.json").read_text())
    assert [r["index"] for r in report["episodes"]]==list(range(4))
    assert len({r["session"] for r in report["episodes"]})==4
    for row in report["episodes"]:
        assert (root/row["profile"]/"knowledge.sqlite3").is_file()
        assert row["terminal"] and all(t["reward_source"]=="native" for t in row["transitions"])
    assert not report["shared_profile"] and not report["promotion"]
    with pytest.raises(FileExistsError):
        collect_parallel(root,workers=1,episodes=1)


def test_parallel_benchmark_measures_equivalence():
    report=benchmark_parallel(workers=2,episodes=4,seed=2)
    assert report["equivalent"] and report["speedup"]>0
    assert report["serial_seconds"]>0 and report["parallel_seconds"]>0


def test_parallel_limits_and_timeout(tmp_path):
    with pytest.raises(ValueError):
        collect_parallel(tmp_path/"invalid",workers=5,episodes=8)
    assert not (tmp_path/"invalid").exists()
    root=tmp_path/"timeout"
    with pytest.raises((TimeoutError,RuntimeError)):
        collect_parallel(root,workers=2,episodes=4,timeout=.001)
    assert not (root/"manifest.json").exists()


def test_parent_verification_rejects_mismatched_metadata(tmp_path):
    from cvplay.parallel import _collect,_verify
    root=tmp_path/"verify"
    root.mkdir()
    row=_collect(root,0,100,2)
    assert _verify(root,row,(0,100,2))["terminal"]
    with pytest.raises(ValueError,match="identity"):
        _verify(root,dict(row,index=True),(0,100,2))
    with pytest.raises(ValueError,match="initial frame|action or frame|native outcome"):
        _verify(root,dict(row,policy_seed=0),(0,100,0))
