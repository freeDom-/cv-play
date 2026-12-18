import hashlib
import json
import os
import signal
import subprocess
import sys
import textwrap

import pytest

from scripts import neural_ci
from scripts.neural_ci_manifest import EXPERIMENTS


linux = pytest.mark.skipif(sys.platform != "linux", reason="Linux Actions runner")


def test_relocated_manifest_matches_original_workflow():
    # Fingerprint of the 25 (step title, exact stdin source) pairs previously
    # embedded in .github/workflows/ci.yml, including every seed/assertion.
    payload = json.dumps(EXPERIMENTS, separators=(",", ":")).encode()
    assert len(EXPERIMENTS) == len({name for name, _ in EXPERIMENTS}) == 25
    assert hashlib.sha256(payload).hexdigest() == (
        "02d1f831f98b6ea35622b5b43e7787c8a3f0f41cbfd63ece35c45505c6d25e50"
    )


@linux
def test_serial_uses_stdin_and_a_fresh_inherited_interpreter(capsys, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CVPLAY_TEST_MARKER", "same")
    source = (
        "import os, sys\n"
        "assert sys.argv == ['-'] and __file__ == '<stdin>'\n"
        f"assert os.getcwd() == {str(tmp_path)!r}\n"
        "assert os.environ.pop('CVPLAY_TEST_MARKER') == 'same'\n"
        "print('exact stdin')\n"
    )
    assert neural_ci.run([("first", source), ("second", source)], 1) == 0
    out = capsys.readouterr().out
    assert out.count("exact stdin\n") == 2
    assert "completed=2/2 failed=0 signal=0 workers=1 peak_running=1" in out


@linux
def test_two_children_really_overlap(tmp_path, capsys):
    def child(own, other):
        return textwrap.dedent(f"""\
            from pathlib import Path
            import time
            Path({str(tmp_path / own)!r}).touch()
            until = time.monotonic() + 8
            while not Path({str(tmp_path / other)!r}).exists():
                assert time.monotonic() < until, "other child never started"
                time.sleep(0.01)
            print({own!r})
            """)
    assert neural_ci.run([("a", child("one", "two")), ("b", child("two", "one"))], 2) == 0
    assert "completed=2/2 failed=0 signal=0 workers=2 peak_running=2" in capsys.readouterr().out


@linux
def test_failed_and_signaled_children_cannot_be_masked_by_later_success(capsys):
    items = [
        ("fail", "raise SystemExit(4)"),
        ("signal", "import os, signal; os.kill(os.getpid(), signal.SIGTERM)"),
        ("pass", "print('later pass')"),
    ]
    assert neural_ci.run(items, 2) == 1
    out = capsys.readouterr().out
    assert "exit=4" in out and "exit=-15" in out and "later pass" in out
    assert "completed=3/3 failed=2" in out


@linux
def test_child_cannot_leave_live_processes_in_its_group(capsys):
    items = [("orphan", "import subprocess, sys; subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])")]
    assert neural_ci.run(items, 1) == 1
    assert "exit=0 orphaned=True" in capsys.readouterr().out


@linux
def test_signal_cancels_the_active_group_and_does_not_launch_next(tmp_path):
    marker = tmp_path / "ran"
    active = "import os, signal, time; os.kill(os.getppid(), signal.SIGTERM); time.sleep(60)"
    pending = f"from pathlib import Path; Path({str(marker)!r}).touch()"
    items = [("active", active), ("pending", pending)]
    invocation = f"from scripts.neural_ci import run; raise SystemExit(run({items!r}, 1))"
    completed = subprocess.run(
        [sys.executable, "-c", invocation], capture_output=True, text=True, timeout=10,
    )
    assert completed.returncode == 128 + signal.SIGTERM
    assert "START 1/2" in completed.stdout and "START 2/2" not in completed.stdout
    assert not marker.exists()


@linux
def test_missing_or_duplicate_manifest_fails_before_launch(monkeypatch, capsys):
    with pytest.raises(ValueError, match="unique"):
        neural_ci.run([("same", "raise AssertionError"), ("same", "raise AssertionError")], 1)
    monkeypatch.setattr(neural_ci, "EXPERIMENTS", EXPERIMENTS[:-1])
    with pytest.raises(SystemExit) as exc:
        neural_ci.main([])
    assert exc.value.code == 2
    assert "START" not in capsys.readouterr().out


@linux
@pytest.mark.parametrize("signal_at", ["start_log", "input_preparation"])
def test_latched_cancellation_prevents_fresh_launch(monkeypatch, signal_at):
    opened = []
    real_temporary_file = neural_ci.tempfile.TemporaryFile

    def track_file():
        f = real_temporary_file()
        opened.append(f)
        if signal_at == "input_preparation" and len(opened) == 2:
            os.kill(os.getpid(), signal.SIGTERM)
        return f

    def intercept_log(message, **kwargs):
        print(message, **kwargs)
        if signal_at == "start_log" and message.startswith("START "):
            os.kill(os.getpid(), signal.SIGTERM)

    def unexpected_spawn(*args, **kwargs):
        pytest.fail("fresh process launched after cancellation was latched")

    monkeypatch.setattr(neural_ci.tempfile, "TemporaryFile", track_file)
    monkeypatch.setattr(neural_ci, "print", intercept_log, raising=False)
    monkeypatch.setattr(neural_ci.subprocess, "Popen", unexpected_spawn)
    assert neural_ci.run([("refused", "print('not started')")], 1) == 143
    assert len(opened) == (0 if signal_at == "start_log" else 2)
    assert all(f.closed for f in opened)
