"""Content-pinned local strategy catalogs; never grants permission to play."""
from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import stat

from .actions import ActionCapabilities
from .capture_region import validate_region
from .core import ExtendedSkill, Skill
from .reactive import MAX_SKILLS, freeze
from .relative import RelativeSkill
from .storage import canonical

SCHEMA_VERSION = 1
ENCODER = "guarded-catalog-v1"
MAX_BYTES = 131_072
DIGEST = re.compile(r"[a-f0-9]{64}")
IDENTIFIER = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}")


@dataclass(frozen=True)
class StrategyScope:
    """Caller-supplied runtime scope, not something inferred from the bundle."""

    game: str
    profile: str
    environment: str
    image_size: tuple[int, int]
    capabilities: ActionCapabilities
    capture_region: tuple[float, float, float, float] | None = None
    encoder: str = ENCODER

    def __post_init__(self):
        if any(type(s) is not str or not IDENTIFIER.fullmatch(s)
               for s in (self.game, self.profile, self.environment)):
            raise ValueError("Invalid strategy scope identity")
        if type(self.image_size) is not tuple or len(self.image_size) != 2 or any(
                type(n) is not int or not 1 <= n <= maximum
                for n, maximum in zip(self.image_size, (1280, 960))):
            raise ValueError("Invalid strategy image size")
        if type(self.capabilities) is not ActionCapabilities:
            raise ValueError("Invalid strategy action capabilities")
        if self.capture_region is not None and type(self.capture_region) is not tuple:
            raise ValueError("Strategy capture region must be immutable")
        object.__setattr__(self, "capture_region", validate_region(self.capture_region))
        if type(self.encoder) is not str or self.encoder != ENCODER:
            raise ValueError("Unsupported strategy encoder")

    def to_dict(self):
        return dict(game=self.game, profile=self.profile, environment=self.environment,
                    image_size=list(self.image_size), capabilities=self.capabilities.describe(),
                    capture_region=list(self.capture_region) if self.capture_region is not None else None,
                    encoder=self.encoder)


@dataclass(frozen=True)
class StrategyBundle:
    """Inert data. Consumers must obtain it through a verified loader."""

    scope: StrategyScope
    skills: tuple[Skill | RelativeSkill, ...]
    data: bytes

    @property
    def digest(self):
        return sha256(self.data).hexdigest()


def compile_bundle(scope, skills):
    """Freeze a supplied catalog; approval and promotion belong elsewhere."""
    if type(scope) is not StrategyScope:
        raise ValueError("Expected explicit strategy scope")
    if type(skills) not in (list, tuple) or not 1 <= len(skills) <= MAX_SKILLS or any(
            type(s) not in (Skill, ExtendedSkill, RelativeSkill) for s in skills):
        raise ValueError("Invalid strategy skill catalog")
    frozen = freeze(skills, scope.capabilities)
    data = canonical(dict(schema_version=SCHEMA_VERSION, format=ENCODER,
                          scope=scope.to_dict(), skills=[s.to_dict() for s in frozen])).encode("utf-8")
    if len(data) > MAX_BYTES:
        raise ValueError("Strategy bundle exceeds size limit")
    return StrategyBundle(scope, frozen, data)


def _unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate strategy bundle JSON field")
        result[key] = value
    return result


def load_bundle(data, *, expected_digest, expected_scope):
    """Validate a pinned, canonical artifact with no model or network calls."""
    if type(expected_scope) is not StrategyScope:
        raise ValueError("Expected explicit strategy scope")
    if type(expected_digest) is not str or not DIGEST.fullmatch(expected_digest):
        raise ValueError("Expected pinned strategy bundle SHA256")
    if type(data) is not bytes or not 1 <= len(data) <= MAX_BYTES:
        raise ValueError("Invalid strategy bundle size")
    if sha256(data).hexdigest() != expected_digest:
        raise ValueError("Strategy bundle digest mismatch")
    try:
        raw = json.loads(data.decode("utf-8"), object_pairs_hook=_unique_pairs)
        if (type(raw) is not dict or set(raw) != {"schema_version", "format", "scope", "skills"}
                or type(raw["schema_version"]) is not int or raw["schema_version"] != SCHEMA_VERSION
                or raw["format"] != ENCODER or type(raw["skills"]) is not list
                or not 1 <= len(raw["skills"]) <= MAX_SKILLS):
            raise ValueError("Invalid strategy bundle schema")
        if canonical(raw["scope"]) != canonical(expected_scope.to_dict()):
            raise ValueError("Strategy bundle scope mismatch")
        bundle = compile_bundle(expected_scope, [Skill.parse(s) for s in raw["skills"]])
    except (TypeError, RecursionError, OverflowError) as exc:
        raise ValueError("Invalid strategy bundle data") from exc
    if data != bundle.data:
        raise ValueError("Strategy bundle is not canonical")
    return bundle


def read_bundle(path, *, expected_digest, expected_scope):
    """Read at most the format limit from an explicit local regular file."""
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise ValueError("Expected a regular strategy bundle file")
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
    fd = os.open(path, flags | getattr(os, "O_NOFOLLOW", 0))
    with os.fdopen(fd, "rb") as handle:
        if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
            raise ValueError("Expected a regular strategy bundle file")
        data = handle.read(MAX_BYTES + 1)
    return load_bundle(data, expected_digest=expected_digest, expected_scope=expected_scope)
