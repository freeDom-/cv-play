"""Conservative admission for managed Live Play recording budgets.

This is not a filesystem reservation. The managed job queue serializes dashboard
jobs; external writers must be stopped. No files are automatically deleted.
"""
from pathlib import Path
import shutil
import stat

from .storage import DEFAULT_RECORDING_BYTES
from .workspace_storage import _scan,LOCK

MIB=1024**2
DEFAULT_MIN_FREE_MIB=256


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
        profile_root=Path(profile_root)
        if profile_root.parent!=self.root/"profiles":
            raise ValueError("Cannot verify Live Play storage")
        directory=profile_root/"sessions"
        sessions=episodes*(2 if mode=="evaluate" else 1)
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
                prefix=profile_root.relative_to(self.root).as_posix()+"/sessions/"
                files=_scan(self.root,skip={LOCK},allow_frame_links=True)
                logical=sum(size for name,size in files if name.startswith(prefix))
            free=shutil.disk_usage(directory if directory.exists() else profile_root).free
        except (OSError,ValueError) as exc:
            raise ValueError("Cannot verify Live Play storage") from exc
        if logical is not None and logical+budget>self.quota:
            raise ValueError("Live Play recording quota would be exceeded; reduce episode count or review storage")
        if free<budget+self.min_free:
            raise ValueError("Insufficient free space for Live Play recording budget and reserve")
        return dict(self.describe(),requested_recordings=sessions,
                    requested_recording_budget_bytes=budget,profile_recording_logical_bytes=logical,
                    observed_free_bytes=free)
