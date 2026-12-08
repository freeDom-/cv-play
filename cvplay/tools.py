"""Immutable Python tool versions and explicit fixture-validation approval."""
from contextlib import closing
from dataclasses import dataclass, field
import hashlib
import json
import re
import sqlite3
import time
import uuid
from pathlib import Path

from .core import Observation
from .sandbox import CandidateError, IMAGE_ID, RUNTIME_POLICY, checked_keys, checked_source, frame_data, load_frame, parse_proposal
from .storage import canonical
from .action_tools import (ACTION_CONTRACT, ACTION_POLICY, KEY_CONTRACT, scope_dict,
                           describe_fixtures, evaluate_action_fixtures, action_report_covers_scope)

POLICIES = {KEY_CONTRACT: RUNTIME_POLICY, ACTION_CONTRACT: ACTION_POLICY}


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


@dataclass(frozen=True)
class Fixture:
    frame: Observation
    keys: tuple[str, ...]
    expected: str | None

    def describe(self):
        keys = checked_keys(self.keys)
        parse_proposal(canonical({"key": self.expected}), keys)
        return dict(frame=self.frame.digest, pixels=digest(frame_data(self.frame)), keys=keys, expected=self.expected)


def load_fixtures(path: Path):
    with path.open("rb") as fp:
        raw = fp.read(65537)
    if len(raw) > 65536:
        raise ValueError("Fixture manifest exceeds size limit")
    entries = json.loads(raw)
    if not isinstance(entries, list) or not 2 <= len(entries) <= 16:
        raise ValueError("Expected 2–16 independently authored fixtures")
    root = path.resolve().parent
    fixtures = []
    for entry in entries:
        if not isinstance(entry, dict) or set(entry) != {"frame", "keys", "expected"} or not isinstance(entry["frame"], str):
            raise ValueError("Invalid fixture fields")
        frame_path = (root / entry["frame"]).resolve()
        if not frame_path.is_relative_to(root):
            raise ValueError("Fixture frame must be inside manifest directory")
        keys = checked_keys(entry["keys"])
        expected = parse_proposal(canonical({"key": entry["expected"]}), keys)
        fixtures.append(Fixture(load_frame(frame_path), keys, expected.key if expected else None))
    return fixtures


def fixture_descriptions(fixtures):
    if not 2 <= len(fixtures) <= 16:
        raise ValueError("Expected 2–16 fixtures")
    descriptions = [f.describe() for f in fixtures]
    if len({d["pixels"] for d in descriptions}) < 2 or len({d["expected"] for d in descriptions}) < 2:
        raise ValueError("Fixtures must include distinct decoded frames and distinct expected outputs")
    if len({(d["pixels"], d["keys"]) for d in descriptions}) != len(descriptions):
        raise ValueError("Duplicate or contradictory fixture inputs")
    return descriptions


def evaluate_fixtures(source, fixtures, sandbox):
    """Return bounded structured results; stop on execution/infrastructure error."""
    results = []
    for fixture in fixtures:
        try:
            action = sandbox.propose(source, fixture.frame, fixture.keys)
            actual = action.key if action else None
            parse_proposal(canonical({"key": actual}), fixture.keys)
            results.append(dict(passed=actual == fixture.expected, actual=actual))
        except CandidateError as exc:
            results.append(dict(passed=False, candidate_error=exc.code))
            break
        except Exception as exc:
            results.append(dict(passed=False, error=type(exc).__name__))
            break
    return results


class ToolRegistry:
    def __init__(self, profile):
        self.profile = profile
        with closing(self.connect()) as db, db:
            db.executescript('''
                CREATE TABLE IF NOT EXISTS tools (
                    id TEXT PRIMARY KEY, name TEXT NOT NULL, source TEXT NOT NULL, created REAL NOT NULL);
                CREATE TABLE IF NOT EXISTS validations (
                    id TEXT PRIMARY KEY, tool TEXT NOT NULL REFERENCES tools(id), image TEXT NOT NULL,
                    report TEXT NOT NULL, passed INTEGER NOT NULL, created REAL NOT NULL);
                CREATE TABLE IF NOT EXISTS approvals (
                    tool TEXT PRIMARY KEY REFERENCES tools(id), validation TEXT NOT NULL REFERENCES validations(id),
                    generation TEXT);
            ''')
            db.execute("BEGIN IMMEDIATE")
            if "generation" not in {row[1] for row in db.execute("PRAGMA table_info(approvals)")}:
                db.execute("ALTER TABLE approvals ADD COLUMN generation TEXT")
            if "contract" not in {row[1] for row in db.execute("PRAGMA table_info(tools)")}:
                db.execute("ALTER TABLE tools ADD COLUMN contract TEXT NOT NULL DEFAULT 'screenshot-key-v1'")
            # Older approvals did not pin the runtime policy or generation.
            db.execute("DELETE FROM approvals WHERE generation IS NULL")
            # Runtime-policy changes invalidate approvals but retain historical reports.
            rows = db.execute("SELECT a.tool,v.report,t.contract FROM approvals a JOIN validations v ON v.id=a.validation JOIN tools t ON t.id=a.tool").fetchall()
            for tool, report, contract in rows:
                details = json.loads(report)
                if (contract not in POLICIES or details.get("runtime_policy") != POLICIES[contract]
                        or contract == ACTION_CONTRACT and not action_report_covers_scope(details)):
                    db.execute("DELETE FROM approvals WHERE tool=?", (tool,))

    def connect(self):
        db = sqlite3.connect(self.profile.root / "tools.sqlite3", timeout=10)
        db.execute("PRAGMA foreign_keys=ON")
        return db

    def stage(self, name, source, *, contract=KEY_CONTRACT):
        if contract not in POLICIES:
            raise ValueError("Unknown tool contract")
        if not isinstance(name, str) or not re.fullmatch(r"[a-z][a-z0-9_-]{0,63}", name):
            raise ValueError("Invalid tool name")
        source = checked_source(source)
        ident = digest(dict(name=name, source=source, contract=contract))
        with closing(self.connect()) as db, db:
            db.execute("INSERT OR IGNORE INTO tools(id,name,source,created,contract) VALUES (?,?,?,?,?)", (ident, name, source, time.time(), contract))
        return ident

    def _artifact(self, ident):
        with closing(self.connect()) as db:
            row = db.execute("SELECT name,source,contract FROM tools WHERE id=?", (ident,)).fetchone()
        if row is None:
            raise ValueError("Unknown tool version")
        if row[2] not in POLICIES or digest(dict(name=row[0], source=row[1], contract=row[2])) != ident:
            raise RuntimeError("Tool integrity check failed")
        return row[1], row[2]

    def get(self, ident):
        return self._artifact(ident)[0]

    def contract(self, ident):
        return self._artifact(ident)[1]

    def list(self):
        with closing(self.connect()) as db:
            rows = db.execute('''SELECT t.id,t.name,a.validation,t.contract FROM tools t
                LEFT JOIN approvals a ON a.tool=t.id ORDER BY t.created,t.id''').fetchall()
        return [dict(id=i, name=n, approved_validation=v, contract=c) for i,n,v,c in rows]

    def reports(self, ident):
        self.get(ident)
        with closing(self.connect()) as db:
            rows = db.execute("SELECT id,image,report FROM validations WHERE tool=? ORDER BY rowid DESC LIMIT 100", (ident,)).fetchall()
        return [dict(id=i, image=image, **json.loads(report)) for i,image,report in rows]

    def validate(self, ident, fixtures, sandbox, *, require_unapproved=False, capabilities=None):
        source, contract = self._artifact(ident)
        if (contract == ACTION_CONTRACT) != (capabilities is not None):
            raise ValueError("Tool contract and validation scope must match")
        if not IMAGE_ID.fullmatch(sandbox.image):
            raise ValueError("Invalid validation configuration")
        fixtures = tuple(fixtures)
        scope = scope_dict(capabilities) if capabilities is not None else None
        descriptions = describe_fixtures(fixtures, capabilities) if scope is not None else fixture_descriptions(fixtures)
        # Register a pending validation atomically before running any code. An
        # old approval cannot be recreated while this is the latest report.
        validation = uuid.uuid4().hex
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            if require_unapproved and db.execute("SELECT 1 FROM approvals WHERE tool=?", (ident,)).fetchone():
                raise ValueError("Refinement cannot invalidate an existing approval")
            db.execute("INSERT INTO validations VALUES (?,?,?,?,?,?)",
                       (validation, ident, sandbox.image, canonical({"pending": True}), 0, time.time()))
            db.execute("DELETE FROM approvals WHERE tool=?", (ident,))
        results = (evaluate_action_fixtures(source, fixtures, sandbox, capabilities) if scope is not None
                   else evaluate_fixtures(source, fixtures, sandbox))
        report = dict(contract=contract, runtime_policy=POLICIES[contract], fixtures=descriptions, results=results,
                      passed=len(results) == len(fixtures) and all(r["passed"] for r in results))
        if scope is not None:
            report["scope"] = scope
        with closing(self.connect()) as db, db:
            db.execute("UPDATE validations SET report=?,passed=? WHERE id=?",
                       (canonical(report), int(report["passed"]), validation))
        return dict(id=validation, tool=ident, image=sandbox.image, **report)

    def approve(self, ident, validation):
        contract = self.contract(ident)
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT id,passed,report FROM validations WHERE tool=? ORDER BY rowid DESC LIMIT 1", (ident,)).fetchone()
            if not row or row[:2] != (validation, 1) or json.loads(row[2]).get("runtime_policy") != POLICIES[contract]:
                raise ValueError("Approval requires latest successful validation under current runtime policy")
            if contract == ACTION_CONTRACT and not action_report_covers_scope(json.loads(row[2])):
                raise ValueError("Approval requires complete extended action fixture coverage")
            db.execute("INSERT OR REPLACE INTO approvals VALUES (?,?,?)", (ident, validation, uuid.uuid4().hex))

    def revoke(self, ident):
        self.get(ident)
        with closing(self.connect()) as db, db:
            db.execute("DELETE FROM approvals WHERE tool=?", (ident,))

    def approval(self, ident, image, capabilities=None):
        contract = self.contract(ident)
        if (contract == ACTION_CONTRACT) != (capabilities is not None):
            raise ValueError("Tool contract and invocation scope must match")
        scope = scope_dict(capabilities) if capabilities is not None else None
        with closing(self.connect()) as db:
            row = db.execute('''SELECT v.image,v.passed,v.report,v.id,a.generation FROM approvals a JOIN validations v ON v.id=a.validation
                                WHERE a.tool=? AND v.tool=a.tool AND v.id=(SELECT id FROM validations WHERE tool=a.tool ORDER BY rowid DESC LIMIT 1)''', (ident,)).fetchone()
        if not row or row[:2] != (image, 1) or not row[4] or json.loads(row[2]).get("runtime_policy") != POLICIES[contract]:
            raise ValueError("Tool is not approved for this immutable image and runtime policy")
        report = json.loads(row[2])
        if report.get("scope") != scope:
            raise ValueError("Tool is not approved for this action scope")
        if contract == ACTION_CONTRACT and not action_report_covers_scope(report):
            raise ValueError("Tool is not approved for this action scope: incomplete fixture coverage")
        return row[3], row[4]

    def approved_source(self, ident, image):
        self.approval(ident, image)
        return self.get(ident)

    def require_approval(self, ident, image, expected, capabilities=None):
        if self.approval(ident, image, capabilities) != expected:
            raise ValueError("Tool approval changed; start a new invocation or session")

    def propose(self, ident, sandbox, frame, keys, *, approval=None):
        expected = self.approval(ident, sandbox.image) if approval is None else approval
        self.require_approval(ident, sandbox.image, expected)
        action = sandbox.propose(self.get(ident), frame, keys)
        self.require_approval(ident, sandbox.image, expected)
        return action


@dataclass(frozen=True)
class ApprovedTool:
    registry: ToolRegistry
    ident: str
    sandbox: object
    approval: tuple[str, str] = field(init=False)

    def __post_init__(self):
        object.__setattr__(self, "approval", self.registry.approval(self.ident, self.sandbox.image))

    def describe(self):
        return dict(id=self.ident, image=self.sandbox.image, validation=self.approval[0],
                    approval_generation=self.approval[1], runtime_policy=RUNTIME_POLICY)

    def check_approval(self):
        self.registry.require_approval(self.ident, self.sandbox.image, self.approval)

    def propose(self, frame, keys):
        return self.registry.propose(self.ident, self.sandbox, frame, keys, approval=self.approval)
