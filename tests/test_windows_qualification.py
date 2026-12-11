import runpy
from pathlib import Path


def test_ordered_native_delivery():
    check = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts" / "qualify_windows.py"))["ordered_events"]
    a = ("key_down", "a")
    b = ("key_down", "s")
    c = ("key_up", "s")
    d = ("key_up", "a")
    assert check([a, b, c, d], [a, b, c, d])
    assert not check([a, b, d, c], [a, b, c, d])
    assert not check([a], [a, a])
    assert check([], [])
