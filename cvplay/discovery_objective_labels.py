"""Bind offline operator annotations to exact indexed discovery observations."""
import json
import re

from .discovery_graph import STATE
from .discovery_route_holdout import _read_local_artifact
from .discovery_states import DIGEST, ID
from .temporal import MAX_STEPS

MAX_LABEL_BYTES = 128 * 1024
MAX_LABELS = 256
_OBJECTIVE = re.compile(r"[a-z0-9][a-z0-9_-]{0,47}")
_STATUSES = ("reached", "not_reached", "unknown")
_TARGET_FIELDS = {"session", "evidence_sha256", "step", "observation", "role", "state"}


def _unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate objective label JSON field")
        result[key] = value
    return result


def _invalid_constant(_):
    raise ValueError("Invalid objective label JSON constant")


def read_manifest(path):
    if str(path.drive).startswith("\\\\"):
        raise ValueError("Expected a local operator objective manifest")
    data = _read_local_artifact(path, MAX_LABEL_BYTES)
    if not 1 <= len(data) <= MAX_LABEL_BYTES:
        raise ValueError("Invalid objective label file size")
    return json.loads(data.decode("utf-8"), object_pairs_hook=_unique_pairs,
                      parse_constant=_invalid_constant)


def _matches(pattern, text):
    return type(text) is str and pattern.fullmatch(text) is not None


def target_key(target):
    return target["session"], target["step"], target["observation"]


def _valid_target(target):
    return (
        type(target) is dict and set(target) == _TARGET_FIELDS
        and _matches(ID, target["session"])
        and _matches(DIGEST, target["evidence_sha256"])
        and type(target["step"]) is int and 0 <= target["step"] < MAX_STEPS
        and type(target["observation"]) is int and 1 <= target["observation"] <= 5
        and target["role"] == ("result" if target["observation"] == 1 else "passive")
        and _matches(STATE, target["state"])
    )


def bind_labels(manifest, scope_sha256, targets):
    """Match caller-provided labels without making them part of the evidence."""
    if (
        type(manifest) is not dict or set(manifest) != {"schema_version", "scope_sha256", "labels"}
        or type(manifest["schema_version"]) is not int or manifest["schema_version"] != 1
        or manifest["scope_sha256"] != scope_sha256
        or type(manifest["labels"]) is not list or not 1 <= len(manifest["labels"]) <= MAX_LABELS
    ):
        raise ValueError("Invalid or mismatched operator objective manifest")
    labels = {}
    for row in manifest["labels"]:
        if (
            type(row) is not dict or set(row) != {"target", "objective", "status"}
            or not _valid_target(row["target"]) or not _matches(_OBJECTIVE, row["objective"])
            or row["status"] not in _STATUSES
        ):
            raise ValueError("Invalid operator objective label")
        key = target_key(row["target"])
        if targets.get(key) != row["target"]:
            raise ValueError("Operator objective target does not match selected indexed evidence")
        label_key = (*key, row["objective"])
        if label_key in labels:
            raise ValueError("Duplicate or contradictory operator objective label")
        labels[label_key] = dict(target=targets[key], objective=row["objective"], status=row["status"])
    return dict(schema_version=1, source="operator_annotation", scope_sha256=scope_sha256,
                labels=[labels[key] for key in sorted(labels)], objective_verified=False)
