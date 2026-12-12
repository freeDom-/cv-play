"""Conservative admission for managed Live Play recording budgets.

This is not a filesystem reservation. The managed job queue serializes dashboard
jobs; external writers must be stopped. No files are automatically deleted.
"""
from pathlib import Path
import os
import shutil
import stat

from .storage import DEFAULT_RECORDING_BYTES
from .workspace_storage import _safe_name, _managed_frame, _dedup_temp, _scan_error, MAX_FILES

MIB=1024**2
DEFAULT_MIN_FREE_MIB=256


def _profile_logical_bytes(directory, root):
    """Count logical bytes without reading frame payloads or unrelated profiles.

    Link topology/content verification remains the responsibility of offline
    maintenance; admission counts every path and never credits dedup savings.
    """
    total = visited = 0
    folded = set()
    for current, dirs, names in os.walk(directory, followlinks=False, onerror=_scan_error):
        for name in dirs + names:
            visited += 1
            if visited > MAX_FILES:
                raise ValueError("Profile recording inventory entry limit exceeded")
            path = Path(current) / name
            relative = path.relative_to(root).as_posix()
            _safe_name(relative)
            info = path.lstat()
            if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400:
                raise ValueError("Unsupported profile recording member")
            key = relative.casefold()
            if key in folded:
                raise ValueError("Profile recording path collision")
            folded.add(key)
            if stat.S_ISDIR(info.st_mode):
                continue
            if (not stat.S_ISREG(info.st_mode) or _dedup_temp(relative) is not None
                    or (info.st_nlink != 1 and _managed_frame(relative) is None)):
                raise ValueError("Unsupported profile recording member")
            total += info.st_size
    return total


class LiveRecordingAdmission:
    def __init__(self,root,*,quota_mib=0,min_free_mib=DEFAULT_MIN_FREE_MIB):
        if (type(quota_mib) is not int or not 0<=quota_mib<=16384 or
                type(min_free_mib) is not int or not 0<=min_free_mib<=16384):
            raise ValueError("Invalid Live Play storage admission limits")
        self.root=Path(root)
        self.quota=quota_mib*MIB
        self.min_free=min_free_mib*MIB

    def describe(self):
        return dict(profile_recording_quota_bytes=self.quota or None,min_free_bytes=self.min_free,
                    max_session_bytes=DEFAULT_RECORDING_BYTES,admission_only=True,
                    automatic_deletion=False)

    def check(self,profile_root,mode,episodes=1):
        if (mode not in ("preview","play","model","explore","continuous","learn","evaluate") or
                type(episodes) is not int or not 1<=episodes<=8 or
                (mode not in ("continuous","learn","evaluate") and episodes!=1)):
            raise ValueError("Invalid Live Play storage admission request")
        return self.check_recordings(profile_root,episodes*(2 if mode=="evaluate" else 1))

    def check_recordings(self,profile_root,sessions):
        """Check the exact remaining count, including an odd number of paired arms."""
        if type(sessions) is not int or not 1<=sessions<=16:
            raise ValueError("Invalid remaining recording count")
        profile_root=Path(profile_root)
        if profile_root.parent!=self.root/"profiles":
            raise ValueError("Cannot verify Live Play storage")
        directory=profile_root/"sessions"
        budget=sessions*DEFAULT_RECORDING_BYTES
        logical=None
        try:
            # Refuse symlinks, junctions and non-directory ancestors. Check the
            # actual existing recording volume, not an unrelated working drive.
            for path in (self.root,self.root/"profiles",profile_root,directory):
                try:
                    info=path.lstat()
                except FileNotFoundError:
                    if path==directory:
                        continue
                    raise
                if not stat.S_ISDIR(info.st_mode) or getattr(info,"st_file_attributes",0)&0x400:
                    raise ValueError("Invalid recording directory")
            if self.quota:
                logical=_profile_logical_bytes(directory,self.root) if directory.exists() else 0
            free=shutil.disk_usage(directory if directory.exists() else profile_root).free
        except OSError as exc:
            raise ValueError("Cannot verify Live Play storage") from exc
        except ValueError as exc:
            raise ValueError(f"Cannot verify Live Play storage: {exc}") from exc
        if logical is not None and logical+budget>self.quota:
            raise ValueError("Live Play recording quota would be exceeded; reduce episode count or review storage")
        if free<budget+self.min_free:
            raise ValueError("Insufficient free space for Live Play recording budget and reserve")
        return dict(self.describe(),requested_recordings=sessions,
                    requested_recording_budget_bytes=budget,profile_recording_logical_bytes=logical,
                    observed_free_bytes=free)


def batch_boundary(admission,remaining,stopping,*,completed_sessions,actions,completed_pairs=None):
    """Check before a new recording, with cancellation taking precedence.

    A refusal is a failed job, not an incomplete trajectory: no new recording
    exists. Completed session identifiers remain available for inspection.
    """
    if stopping():
        return False
    if admission is not None:
        try:
            admission(remaining)
        except ValueError as exc:
            if stopping():
                return False
            exc._cvplay_live_progress=dict(stage="recording_admission",actions=actions,
                recording_complete=True,native_delivery_verified=False,
                completed_sessions=list(completed_sessions),remaining_recordings=remaining)
            if completed_pairs is not None:
                exc._cvplay_live_progress["completed_pairs"]=completed_pairs
                exc._cvplay_live_progress["holdout_evaluated"]=False
            raise
    return not stopping()
