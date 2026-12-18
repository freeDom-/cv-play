"""Opt-in checkpoints for bounded, independently authorized native exploration."""
from hashlib import sha256
import re
import sqlite3

from . import __version__
from .discovery_checkpoints import CheckpointConflict, DiscoveryCheckpoints
from .storage import canonical

MAX_ACTIONS = 32
MAX_SLICES = 8
_JOB = re.compile(r"[0-9a-f]{32}")


def request(value):
    if type(value) is not dict:
        raise ValueError("Invalid discovery checkpoint request")
    if set(value) == {"slices"}:
        if type(value["slices"]) is int and 1 <= value["slices"] <= MAX_SLICES:
            return dict(value)
    elif set(value) == {"job", "revision"}:
        if (_is_id(value["job"]) and type(value["revision"]) is int
                and 0 <= value["revision"] <= 2**31 - 1):
            return dict(value)
    raise ValueError("Invalid discovery checkpoint request")


def _is_id(value):
    return type(value) is str and _JOB.fullmatch(value) is not None


def scope(profile_id, environment, target, identity, caps, region, settings, seconds):
    # These settings identify the exploration cohort, not an authorization
    # token or a verified state. Fresh starts still revalidate window/geometry.
    data = dict(protocol=1, app_version=__version__, profile=profile_id,
                environment=environment, target=target, identity=identity,
                capabilities=caps.describe(), capture_region=region, settings=settings,
                seconds=seconds, max_actions=MAX_ACTIONS)
    return sha256(canonical(data).encode()).hexdigest()


class ExplorationCheckpoint:
    def __init__(self, profile_id, profile, selection, scope_id, seconds):
        self.profile_id = profile_id
        self.store = DiscoveryCheckpoints(profile)
        self.charge = dict(actions=MAX_ACTIONS, wall_ms=seconds * 1000)
        if "slices" in selection:
            limits = {key: value * selection["slices"] for key, value in self.charge.items()}
            limits.update(model_calls=0, retries=0)
            self.state = self.store.create("train", scope_id, limits)
        else:
            self.state = self.store.resume_snapshot(selection["job"], mode="train", scope=scope_id)
            if self.state["revision"] != selection["revision"]:
                raise CheckpointConflict("Discovery checkpoint changed")
        if not self.has_budget:
            raise ValueError("Discovery checkpoint budget exhausted")
        self.state = self.store.reserve(self.state["job"], self.state["revision"], self.charge)

    @property
    def snapshot(self):
        return dict(self.state, profile=self.profile_id)

    @property
    def has_budget(self):
        return all(self.state["limits"][key] - self.state["used"][key] >= amount
                   for key, amount in self.charge.items())

    def _save(self, final, progress=None, evidence=()):
        pause = self.has_budget
        self.state = self.store.checkpoint(
            self.state["job"], self.state["revision"],
            progress=self.state["progress"] if progress is None else progress,
            evidence=evidence, pause=pause, terminal=None if pause else final)

    def wrap(self, task):
        self.latest = {}

        def run(stop, progress):
            def publish(**values):
                self.latest = values
                progress(**values, discovery_checkpoint=self.snapshot)

            try:
                publish(stage="discovery-reserved", actions=0)
                return task(stop, publish)
            except Exception:
                # Favor the real execution failure if recording the pause also
                # fails. The reservation is already durable and never refunded.
                try:
                    self._save("failed")
                    progress(**self.latest, discovery_checkpoint=self.snapshot)
                except (CheckpointConflict, ValueError, sqlite3.Error, OSError):
                    pass
                raise

        return run

    def finalize(self, result, stopped, progress):
        # JobQueue samples accepted cancellation and disallows future stop
        # requests atomically before running this hook. No native work remains.
        interrupted = (stopped or result.get("watchdog_stop") is True
                       or result.get("stop") in ("cancelled", "interrupted")
                       or result.get("error_code") == "stopped"
                       or result.get("dispatch_refusal") == "cancelled")
        counts = dict(self.state["progress"])
        evidence = ()
        status = "cancelled" if interrupted else "failed"
        if not interrupted and result.get("recording_complete") is not False:
            session, report, actions = result.get("session"), result.get("exploration"), result.get("actions")
            # The native runner returns this success report only after the
            # session_end record is written. Do not retain diagnostic IDs,
            # partial dispatch pairs, or estimates from cancelled sessions.
            if (_is_id(session) and type(report) is dict and type(actions) is int
                    and 0 <= actions <= MAX_ACTIONS and actions == report.get("actions")
                    and type(result.get("http_requests")) is int and result["http_requests"] == 0):
                screens, controls = report.get("observed_states"), report.get("unique_actions")
                if (type(screens) is int and 0 <= screens <= 2 * actions
                        and type(controls) is int and 0 <= controls <= actions):
                    evidence, status = (session,), "completed"
                    # Without stable cross-slice identities the maximum is
                    # a conservative lower bound, not a sum or verification.
                    counts["screens_discovered"] = max(counts["screens_discovered"], screens)
                    counts["controls_discovered"] = max(counts["controls_discovered"], controls)
        self._save(status, counts, evidence)
        progress(**dict(self.latest, stage="finishing"), discovery_checkpoint=self.snapshot)
        output = dict(result, discovery_checkpoint=self.snapshot)
        if interrupted:
            output.update(recording_complete=False, error_code="stopped")
        return output
