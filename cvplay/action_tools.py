"""Explicitly versioned screenshot-to-action tools; no native input access."""
from dataclasses import dataclass, field
import json
from pathlib import Path

from .actions import ActionCapabilities, ExtendedAction, action_dict
from .core import Action, Observation
from .sandbox import CandidateError, DockerSandbox, checked_source, frame_data, load_frame
from .storage import canonical

KEY_CONTRACT = "screenshot-key-v1"
ACTION_CONTRACT = "screenshot-action-v2"
ACTION_POLICY = "docker-screenshot-action-v2.1"
ACTION_RUNNER = '''import json, sys
request = json.load(sys.stdin)
namespace = {"__name__": "cvplay_tool"}
try:
    exec(compile(request["source"], "<tool>", "exec"), namespace)
    action = namespace["decide"](request["frame"], request["capabilities"])
    response = json.dumps({"action": action}, allow_nan=False)
except (MemoryError, OSError):
    raise
except SyntaxError:
    response = '{"candidate_error":"syntax"}'
except Exception:
    response = '{"candidate_error":"exception"}'
print(response)
'''


def parse_scope(raw):
    if not isinstance(raw, dict) or set(raw) != {"keys", "extended", "buttons"}:
        raise ValueError("Invalid action scope fields")
    if any(not isinstance(raw[k], list) or any(type(v) is not str for v in raw[k]) for k in raw):
        raise ValueError("Invalid action scope lists")
    caps = ActionCapabilities(tuple(raw["keys"]), tuple(raw["extended"]), tuple(raw["buttons"]))
    if not caps.extended:
        raise ValueError("Extended action scope required")
    return caps


def scope_dict(caps):
    if not isinstance(caps, ActionCapabilities):
        raise ValueError("Expected action capabilities")
    raw = dict(keys=list(caps.keys), extended=list(caps.extended), buttons=list(caps.buttons))
    if parse_scope(raw) != caps:
        raise ValueError("Invalid action scope")
    return raw


def read_json(path):
    with path.open("rb") as fp:
        raw = fp.read(65537)
    if len(raw) > 65536:
        raise ValueError("JSON exceeds size limit")
    return json.loads(raw)


def parse_action(raw, caps):
    if raw is None:
        return None
    if isinstance(raw, dict) and set(raw) == {"kind", "key"} and raw["kind"] == "tap":
        action = Action(raw["key"])
    else:
        action = ExtendedAction.parse(raw)
    caps.authorize(action)
    return action


class ActionSandbox(DockerSandbox):
    """Same isolation flags as key-v1, with a separate immutable runner policy."""
    def create_args(self, name):
        args = super().create_args(name)
        args[-1] = ACTION_RUNNER
        return args

    def propose(self, source, observation, keys):
        raise ValueError("Action runtime cannot execute key-v1 tools")

    def propose_action(self, source, observation, caps):
        scope_dict(caps)
        data = canonical(dict(source=checked_source(source), frame=frame_data(observation),
                              capabilities=caps.describe())).encode()
        output = self._execute(data)
        try:
            raw = json.loads(output)
            if not isinstance(raw, dict) or set(raw) != {"action"}:
                raise ValueError("Invalid action output")
            return parse_action(raw["action"], caps)
        except (ValueError, RecursionError):
            raise CandidateError("invalid_proposal") from None


@dataclass(frozen=True)
class ActionFixture:
    frame: Observation
    expected: Action | ExtendedAction | None

    def describe(self, caps):
        from .tools import digest
        raw = action_dict(self.expected) if self.expected is not None else None
        if parse_action(raw, caps) != self.expected:
            raise ValueError("Invalid fixture action")
        return dict(frame=self.frame.digest, pixels=digest(frame_data(self.frame)), expected=raw)


def load_action_fixtures(path: Path, caps):
    entries = read_json(path)
    if not isinstance(entries, list) or not 2 <= len(entries) <= 16:
        raise ValueError("Expected 2–16 fixtures")
    root = path.resolve().parent
    result = []
    for entry in entries:
        if not isinstance(entry, dict) or set(entry) != {"frame", "expected"} or not isinstance(entry["frame"], str):
            raise ValueError("Invalid action fixture fields")
        frame = (root / entry["frame"]).resolve()
        if not frame.is_relative_to(root):
            raise ValueError("Fixture frame must be inside manifest directory")
        result.append(ActionFixture(load_frame(frame), parse_action(entry["expected"], caps)))
    return result


def require_scope_coverage(descriptions, caps):
    """Require a successful example per extended kind and mouse-button/kind pair.

    This is representative coverage, not an exhaustive test of keys, coordinates,
    durations or game states. Taps retain the existing authorized-key contract.
    """
    required = {(kind, button) for kind in caps.extended
                for button in (caps.buttons if kind in ("click", "drag") else (None,))}
    covered = set()
    for description in descriptions:
        action = parse_action(description["expected"], caps)
        if isinstance(action, ExtendedAction):
            covered.add((action.kind, action.button))
    if required - covered:
        raise ValueError("Fixture coverage missing for authorized extended actions or buttons")


def action_report_covers_scope(report):
    """Check stored reports, including reports created before coverage was required."""
    try:
        if report.get("contract") != ACTION_CONTRACT or report.get("passed") is not True:
            return False
        caps = parse_scope(report["scope"])
        descriptions, results = report["fixtures"], report["results"]
        if not 2 <= len(descriptions) == len(results) <= 16:
            return False
        if any(result.get("passed") is not True or
               parse_action(result["actual"], caps) != parse_action(desc["expected"], caps)
               for desc, result in zip(descriptions, results)):
            return False
        require_scope_coverage(descriptions, caps)
        return True
    except (KeyError, TypeError, ValueError, AttributeError):
        return False


def describe_fixtures(fixtures, caps):
    if not 2 <= len(fixtures) <= 16:
        raise ValueError("Expected 2–16 fixtures")
    descriptions = [f.describe(caps) for f in fixtures]
    if len({d["pixels"] for d in descriptions}) != len(descriptions):
        raise ValueError("Duplicate or contradictory decoded frames")
    if len({canonical(d["expected"]) for d in descriptions}) < 2:
        raise ValueError("Expected diverse action outputs")
    require_scope_coverage(descriptions, caps)
    return descriptions


def evaluate_action_fixtures(source, fixtures, sandbox, caps):
    results = []
    for fixture in fixtures:
        try:
            action = sandbox.propose_action(source, fixture.frame, caps)
            actual = action_dict(action) if action is not None else None
            if parse_action(actual, caps) != action:
                raise ValueError("Invalid runtime action")
            results.append(dict(passed=action == fixture.expected, actual=actual))
        except CandidateError as exc:
            results.append(dict(passed=False, candidate_error=exc.code))
            break
        except Exception as exc:
            results.append(dict(passed=False, error=type(exc).__name__))
            break
    return results


@dataclass(frozen=True)
class ApprovedActionTool:
    registry: object
    ident: str
    sandbox: object
    capabilities: ActionCapabilities
    approval: tuple[str, str] = field(init=False)

    def __post_init__(self):
        scope_dict(self.capabilities)
        object.__setattr__(self, "approval", self.registry.approval(self.ident, self.sandbox.image, self.capabilities))

    def describe(self):
        return dict(id=self.ident, image=self.sandbox.image, validation=self.approval[0],
                    approval_generation=self.approval[1], runtime_policy=ACTION_POLICY,
                    contract=ACTION_CONTRACT, scope=scope_dict(self.capabilities))

    def check_approval(self):
        self.registry.require_approval(self.ident, self.sandbox.image, self.approval, self.capabilities)

    def propose_action(self, frame, caps):
        if caps != self.capabilities:
            raise ValueError("Environment action scope differs from approved scope")
        self.check_approval()
        action = self.sandbox.propose_action(self.registry.get(self.ident), frame, caps)
        if action is not None:
            caps.authorize(action)
        self.check_approval()
        return action
