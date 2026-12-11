"""Bounded local diagnostics; never send game frames to a model."""
from __future__ import annotations

import os
import sqlite3
import stat
from contextlib import closing
from pathlib import Path

MAX_ENTRIES = 100_000


def _link(info):
    return stat.S_ISLNK(info.st_mode) or bool(
        getattr(info, "st_file_attributes", 0) & 0x400)


def profile_health(root: Path, quota_bytes: int):
    """Report logical file size and read-only SQLite checks; do not prune evidence."""
    if type(quota_bytes) is not int or quota_bytes <= 0:
        raise ValueError("Positive profile quota required")
    root = Path(root)
    info = root.lstat()
    if not stat.S_ISDIR(info.st_mode) or _link(info):
        raise ValueError("Profile must be an existing ordinary directory")
    total = entries = skipped = 0
    databases = {}
    pending = [root]
    while pending:
        directory = pending.pop()
        with os.scandir(directory) as children:
            for entry in children:
                entries += 1
                if entries > MAX_ENTRIES:
                    raise RuntimeError("Profile entry limit exceeded")
                info = entry.stat(follow_symlinks=False)
                if _link(info):
                    skipped += 1
                elif stat.S_ISDIR(info.st_mode):
                    pending.append(Path(entry.path))
                elif stat.S_ISREG(info.st_mode):
                    total += info.st_size
                    if directory == root and entry.name.endswith(".sqlite3"):
                        databases[entry.name] = _database_health(Path(entry.path))
                else:
                    skipped += 1
    return dict(bytes=total, quota_bytes=quota_bytes, within_quota=total <= quota_bytes,
                entries=entries, skipped=skipped, databases=databases,
                passed=total <= quota_bytes and not skipped and databases.get("knowledge.sqlite3", False) and all(databases.values()))


def _database_health(path):
    try:
        # URI mode=ro avoids accidental DB creation; SQLite may use WAL sidecars.
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=1)) as db:
            db.execute("PRAGMA query_only=ON")
            # Cap SQLite virtual-machine work, including on malformed profiles.
            remaining = 100_000
            def progress():
                nonlocal remaining
                remaining -= 1
                return remaining <= 0
            db.set_progress_handler(progress, 1000)
            rows = db.execute("PRAGMA quick_check(1)").fetchmany(2)
            if rows != [("ok",)]:
                return False
            if path.name == "knowledge.sqlite3":
                tables = {row[0] for row in db.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'")}
                if not {"metadata", "evidence", "versions"} <= tables:
                    return False
            return True
    except sqlite3.Error:
        return False


def stop_requested(path: Path | None):
    """Latch on sentinel presence or failure to inspect its parent."""
    if path is None:
        return False
    try:
        path.lstat()
        return True
    except FileNotFoundError:
        try:
            parent = path.parent.lstat()
            return not stat.S_ISDIR(parent.st_mode) or _link(parent)
        except OSError:
            return True
    except OSError:
        return True


def capture_probe(hwnd: int, key: str | None = None):
    """Supervised native diagnostic; sends at most one explicitly selected tap."""
    from .core import Action
    from .windows import WindowsGame
    from PIL import Image
    from io import BytesIO

    action = Action(key) if key is not None else None
    env = WindowsGame(hwnd, (key,) if action else ("a",),capture_only=action is None)
    try:
        before = env.observe()
        with Image.open(BytesIO(before.png)) as frame:
            size = list(frame.size)
        changed = None
        if action:
            env.act(action)
            changed = env.observe().digest != before.digest
        diagnostics=getattr(env,"capture_diagnostics",lambda:None)()
        return dict(capture_passed=not bool(diagnostics and diagnostics["quality"]["suspect"]),capture=diagnostics,
                    dimensions=size, tap_sent=action is not None,
                    immediate_frame_changed=changed)
    finally:
        env.close()
