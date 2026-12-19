"""Private bounded ledger and snapshot validation for the owned appearance domain."""
from collections import Counter
import json
import math

from .live_learning import DIGEST, MAX_CONTEXTS, MAX_EPISODE_ACTIONS, MIN_POSITIVE, SESSION, _counts, _validate_rule
from .mixed_live_context import MAX_CONTEXT_BYTES, validate_context
from .moving import APPEARANCES, APPEARANCE_DOMAIN, MovingPuzzle
from .storage import canonical

CAPS = MovingPuzzle.action_capabilities
LOW_SEED, END_SEED = 320000000, 340000000
TICKETS = 1024
MAX_ROWS = 256
MAX_BYTES = 131_072
MAX_RULE_BYTES = 4096
VARIANT = "mixed-v2"
SCOPE = canonical(dict(version=3, game="moving", appearance_domain=APPEARANCE_DOMAIN,
                       capabilities=CAPS.describe()))

_SCHEMA = """
CREATE TABLE IF NOT EXISTS moving_appearance_episodes_v1 (
    scope TEXT NOT NULL, seed INTEGER NOT NULL, batch TEXT NOT NULL,
    ordinal INTEGER NOT NULL, appearance TEXT NOT NULL, session TEXT,
    PRIMARY KEY (scope,seed), UNIQUE (scope,batch,ordinal), UNIQUE (session),
    FOREIGN KEY(session) REFERENCES live_learning_episodes(session)
)
"""


def selection(domain, appearance, *, freeze=False):
    if domain is None and appearance is None:
        return False
    if domain != APPEARANCE_DOMAIN or (not freeze and (type(appearance) is not str or appearance not in APPEARANCES)):
        raise ValueError("Select the explicit Moving appearance domain and a named appearance")
    return True


def _text(column, size, minimum=1):
    """Project bytes, never implicit UTF-8 TEXT, from a checked column."""
    value = f"CAST({column} AS BLOB)"
    return (f"CASE WHEN typeof({column})='text' AND length({value}) BETWEEN {minimum} AND {size} "
            f"AND instr({value},X'00')=0 THEN {value} END")


def _utf8(value):
    if type(value) is bytes:
        try:
            return value.decode("utf-8", errors="strict")
        except UnicodeDecodeError:
            pass
    raise ValueError("Invalid bounded Moving appearance ledger text") from None


def bind(db, *, create=False):
    if db.execute("PRAGMA encoding").fetchone() != ("UTF-8",):
        raise ValueError("Moving appearance requires a standard UTF-8 ledger")
    bound = db.execute("""
        SELECT CASE WHEN typeof(value)='text' AND length(CAST(value AS BLOB))=6
                    AND CAST(value AS BLOB)=? THEN 1 ELSE 0 END
        FROM metadata WHERE typeof(key)='text' AND key COLLATE BINARY='environment' LIMIT 2
    """, (b"moving",)).fetchall()
    if bound == [] and create:
        db.execute("INSERT INTO metadata VALUES ('environment','moving')")
    elif bound != [(1,)]:
        raise ValueError("Profile must be bound to the owned Moving simulator")


def initialize(db, *, read_only):
    db.execute("PRAGMA trusted_schema=OFF")
    db.execute("BEGIN" if read_only else "BEGIN IMMEDIATE")
    bind(db, create=not read_only)
    if not read_only:
        db.execute(_SCHEMA)


def _cursor(db):
    result = db.execute("""
        SELECT CASE WHEN typeof(next_seed)='integer' AND next_seed BETWEEN ? AND ?
                    THEN next_seed END FROM live_learning_cursor
        WHERE typeof(scope)='text' AND scope COLLATE BINARY=? LIMIT 2
    """, (LOW_SEED, END_SEED, SCOPE)).fetchall()
    if result == []:
        return None
    if len(result) != 1 or result[0][0] is None:
        raise ValueError("Invalid Moving appearance ledger cursor")
    return result[0][0]


def reserve(db, count, initial_seed, batch, appearance):
    if type(batch) is not str or not SESSION.fullmatch(batch) or appearance not in APPEARANCES:
        raise ValueError("Invalid Moving appearance reservation")
    # The caller already holds BEGIN IMMEDIATE. Recheck the bounded committed
    # state here: an earlier read-only summary can predate another writer's commit.
    if snapshot(db)[1]["trials"] >= MAX_ROWS:
        raise ValueError("Moving appearance committed trial capacity exhausted")
    seed = _cursor(db)
    current = db.execute("""
        SELECT count(*), max(CASE WHEN typeof(seed)='integer' AND seed>=? AND seed<? THEN seed END)
        FROM (SELECT seed FROM moving_appearance_episodes_v1
            WHERE typeof(scope)='text' AND scope COLLATE BINARY=? LIMIT ?)
    """, (LOW_SEED, END_SEED, SCOPE, TICKETS + 1)).fetchone()
    if current[0] + count > TICKETS:
        raise ValueError("Moving appearance reservation capacity exceeded")
    if current[0] and (seed is None or current[1] is None or current[1] >= seed):
        raise ValueError("Invalid Moving appearance reservation cursor")
    if initial_seed is not None and (seed is not None or current[0]):
        raise ValueError("Independent learning seed start requires a fresh ledger")
    seed = seed if seed is not None else (LOW_SEED if initial_seed is None else initial_seed)
    if type(seed) is not int or not LOW_SEED <= seed <= END_SEED - count:
        raise ValueError("Moving appearance seed space exhausted")
    db.execute("INSERT OR REPLACE INTO live_learning_cursor VALUES (?,?)", (SCOPE, seed + count))
    db.executemany("INSERT INTO moving_appearance_episodes_v1 VALUES (?,?,?,?,?,NULL)",
                   [(SCOPE, seed + i, batch, i + 1, appearance) for i in range(count)])
    return seed


def consume(db, seed, batch, ordinal, appearance, session):
    cursor = _cursor(db)
    if cursor is None or not LOW_SEED <= seed < cursor:
        raise ValueError("Moving appearance seed was not reserved")
    changed = db.execute("""
        UPDATE moving_appearance_episodes_v1 SET session=?
        WHERE typeof(scope)='text' AND scope COLLATE BINARY=?
            AND typeof(seed)='integer' AND seed=?
            AND typeof(batch)='text' AND batch COLLATE BINARY=?
            AND typeof(ordinal)='integer' AND ordinal=?
            AND typeof(appearance)='text' AND appearance COLLATE BINARY=? AND session IS NULL
    """, (session, SCOPE, seed, batch, ordinal, appearance))
    if changed.rowcount != 1:
        raise ValueError("Moving appearance reservation does not match the recorded episode")


def check_context(value, appearance):
    info = validate_context(value)
    if info["background"] != [c // 32 for c in APPEARANCES[appearance]]:
        raise ValueError("Recorded Moving appearance context does not match the named case")
    return info


def _provenance(seed, batch, ordinal, appearance, steps):
    if (type(seed) is not int or not LOW_SEED <= seed < END_SEED
            or type(batch) is not str or not SESSION.fullmatch(batch)
            or type(ordinal) is not int or not 1 <= ordinal <= 8 or seed - ordinal + 1 < LOW_SEED
            or type(appearance) is not str or appearance not in APPEARANCES
            or type(steps) is not int or not 1 <= steps <= MAX_EPISODE_ACTIONS):
        raise ValueError("Invalid Moving appearance episode provenance")
    return {"seed": seed, "batch": batch, "ordinal": ordinal, "appearance": appearance, "trials": steps}


def snapshot(db, *, frames=False):
    """Return bounded committed policy rows and matching provenance in one transaction."""
    bind(db)
    cursor = _cursor(db)
    items = db.execute(f"""
        SELECT {_text('e.session', 32, 32)},
            CASE WHEN typeof(e.seed)='integer' AND e.seed>=? AND e.seed<? THEN e.seed END,
            CASE WHEN typeof(e.steps)='integer' AND e.steps BETWEEN 1 AND ? THEN e.steps END,
            {_text('p.batch', 32, 32)}, {_text('p.appearance', 5, 4)},
            CASE WHEN typeof(p.ordinal)='integer' AND p.ordinal BETWEEN 1 AND 8 THEN p.ordinal END
        FROM live_learning_episodes e
        LEFT JOIN moving_appearance_episodes_v1 p
            ON p.scope COLLATE BINARY=e.scope AND typeof(p.scope)='text' AND p.session COLLATE BINARY=e.session
            AND typeof(p.session)='text' AND p.seed=e.seed AND typeof(p.seed)='integer'
        WHERE typeof(e.scope)='text' AND e.scope COLLATE BINARY=? LIMIT ?
    """, (LOW_SEED, END_SEED, MAX_EPISODE_ACTIONS, SCOPE, MAX_ROWS + 1)).fetchall()
    if (len(items) > MAX_ROWS or any(None in item for item in items)
            or sum(item[2] for item in items) > MAX_ROWS):
        raise ValueError("Invalid Moving appearance committed episode shape or row budget")
    committed = db.execute("""
        SELECT count(*) FROM (SELECT 1 FROM moving_appearance_episodes_v1
            WHERE typeof(scope)='text' AND scope COLLATE BINARY=? AND session IS NOT NULL LIMIT ?)
    """, (SCOPE, MAX_ROWS + 1)).fetchone()[0]
    if committed != len(items) or (items and (cursor is None or any(i[1] >= cursor for i in items))):
        raise ValueError("Incomplete Moving appearance committed provenance")
    rows, provenance, before = [], [], []
    byte_count = 1024  # Also bound the final artifact envelope and constant scope.
    for raw_id, seed, steps, batch, appearance, ordinal in sorted(items, key=lambda x: x[1]):
        sid = _utf8(raw_id)
        if not SESSION.fullmatch(sid):
            raise ValueError("Invalid Moving appearance session identity")
        case = _utf8(appearance)
        record = _provenance(seed, _utf8(batch), ordinal, case, steps)
        provenance.append(record)
        byte_count += len(canonical(record).encode("utf-8")) + 1
        frame_projection = f", {_text('before_hash', 64, 64)}" if frames else ""
        records = db.execute(f"""
            SELECT CASE WHEN typeof(step)='integer' AND step BETWEEN 0 AND ? THEN step END,
                {_text('context', MAX_CONTEXT_BYTES)}, {_text('rule', MAX_RULE_BYTES)},
                CASE WHEN typeof(reward) IN ('integer','real')
                     AND reward BETWEEN -1000000 AND 1000000 THEN reward END {frame_projection}
            FROM live_learning_trials
            WHERE typeof(session)='text' AND session COLLATE BINARY=? LIMIT ?
        """, (steps - 1, sid, steps + 1)).fetchall()
        if len(records) != steps or any(None in row for row in records):
            raise ValueError("Invalid Moving appearance committed trial shape or byte budget")
        for i, (step, context, rule, reward, *hashes) in enumerate(sorted(records)):
            if step != i:
                raise ValueError("Incomplete Moving appearance trial sequence")
            row = (_utf8(context), _utf8(rule), reward, seed)
            byte_count += len(canonical(row).encode("utf-8")) + 1
            if byte_count > MAX_BYTES:
                raise ValueError("Moving appearance exceeds ledger byte budget")
            rows.append(row)
            if frames:
                digest = _utf8(hashes[0])
                if not DIGEST.fullmatch(digest):
                    raise ValueError("Invalid Moving appearance frame identity")
                before.append((digest, step))
    rows, provenance, _ = validate(rows, provenance)
    counts, seeds = _counts(rows)
    summary = dict(episodes=len(provenance), trials=len(rows), positive=sum(r[2] > 0 for r in rows),
                   nonpositive=sum(r[2] <= 0 for r in rows), contexts=len({r[0] for r in rows}), hypotheses=len(counts),
                   qualified_rules=sum(len(seeds[k]) >= MIN_POSITIVE and not v["nonpositive"] for k, v in counts.items()),
                   conflicting_rules=sum(bool(v["positive"] and v["nonpositive"]) for v in counts.values()),
                   automatic_promotion=False)
    return rows, summary, provenance, before


def validate(rows, provenance, *, frozen=False):
    """Revalidate committed and pinned rows without trusting declared coverage."""
    if (type(rows) not in (list, tuple) or len(rows) > MAX_ROWS
            or type(provenance) not in (list, tuple) or len(provenance) > len(rows)):
        raise ValueError("Invalid Moving appearance evidence budget")
    case_by_seed = {}
    batch_layout = {}
    expected = Counter()
    for ep in provenance:
        if type(ep) is not dict or set(ep) != {"seed", "batch", "ordinal", "appearance", "trials"}:
            raise ValueError("Invalid Moving appearance episode provenance")
        seed, batch, ordinal, case, steps = (ep[k] for k in ("seed", "batch", "ordinal", "appearance", "trials"))
        _provenance(seed, batch, ordinal, case, steps)
        if (case_by_seed and seed <= next(reversed(case_by_seed))
                or batch_layout.setdefault(batch, (seed - ordinal + 1, case)) != (seed - ordinal + 1, case)):
            raise ValueError("Inconsistent Moving appearance episode provenance")
        case_by_seed[seed] = case
        expected[seed] = steps
    checked = []
    observed = Counter()
    for row in rows:
        if type(row) not in (list, tuple) or len(row) != 4:
            raise ValueError("Invalid Moving appearance evidence row")
        context, rule, reward, seed = row
        if (type(seed) is not int or seed not in case_by_seed or (checked and seed < checked[-1][3])
                or type(reward) not in (float, int) or not math.isfinite(reward) or abs(reward) > 1e6):
            raise ValueError("Invalid Moving appearance evidence value")
        try:
            check_context(context, case_by_seed[seed])
            _validate_rule(rule, CAPS, VARIANT)
        except (ValueError, RecursionError, OverflowError, TypeError):
            raise ValueError("Invalid Moving appearance evidence context or rule") from None
        observed[seed] += 1
        checked.append((context, rule, reward, seed))
    if observed != expected or len({r[0] for r in checked}) > MAX_CONTEXTS:
        raise ValueError("Incomplete Moving appearance evidence or context budget")
    counts, positives = _counts(checked)
    qualified = {}
    phases = {case: set() for case in APPEARANCES}
    for (context, rule), tally in counts.items():
        key = context, rule
        if len(positives[key]) < MIN_POSITIVE or tally["nonpositive"]:
            continue
        if context in qualified and frozen:
            raise ValueError("Ambiguous qualified Moving appearance context")
        qualified[context] = rule
        case = case_by_seed[next(iter(positives[key]))]
        phase = json.loads(context)["previous_positive"]
        kind = json.loads(rule)["action"]["kind"]
        if (phase, kind) in ((None, "click"), ("click", "drag")):
            phases[case].add(kind)
    coverage = sorted(case for case, kinds in phases.items() if kinds == {"click", "drag"})
    if frozen and not coverage:
        raise ValueError("No qualified two-stage Moving appearance coverage")
    return tuple(checked), tuple(provenance), coverage
