"""Bounded autonomous scheduling of tests for recorded visual hypotheses."""
from contextlib import closing
import hashlib
import json
import time

from .actions import capabilities_for, action_authorized
from .core import Skill
from .engine import EVALUATION_SEEDS
from .experiments import Experiment, ExperimentStore
from .storage import canonical


class HypothesisScheduler:
    """Discover proposals from evidence, run controlled trials, classify evidence.

    Results are not promotion evidence and do not change the champion.
    """
    def __init__(self, profile):
        self.profile = profile
        self.experiments = ExperimentStore(profile)
        with closing(self.experiments.connect()) as db, db:
            db.execute("""CREATE TABLE IF NOT EXISTS hypotheses (
                experiment TEXT PRIMARY KEY REFERENCES experiments(id),
                statement TEXT NOT NULL, source_row INTEGER NOT NULL, created REAL NOT NULL)""")

    def discover(self, environment, factory, *, limit=20, trials=6):
        if type(limit) is not int or not 1 <= limit <= 100 or type(trials) is not int or not 2 <= trials <= 100:
            raise ValueError("Invalid hypothesis discovery limits")
        self.profile.check_environment(environment)
        caps = capabilities_for(factory)
        with closing(self.profile.connect()) as db:
            rows = db.execute("""SELECT e.rowid,e.hypothesis,e.skill FROM evidence e JOIN
                (SELECT MAX(rowid) AS latest FROM evidence WHERE skill IS NOT NULL AND hypothesis != ''
                 GROUP BY skill ORDER BY MAX(rowid) DESC LIMIT 100) q ON e.rowid=q.latest
                ORDER BY e.rowid DESC""").fetchall()
        if not rows:
            return []
        excluded = set(self.profile.evaluation_seeds(EVALUATION_SEEDS)) | set(EVALUATION_SEEDS)
        seed = 20001
        while any(seed <= n < seed+trials for n in excluded):
            seed = max(n for n in excluded if seed <= n < seed+trials) + 1
        found = []
        with closing(self.experiments.connect()) as db:
            known = {row[0] for row in db.execute("SELECT experiment FROM hypotheses")}
        for source_row, statement, raw in rows:
            if not isinstance(statement, str) or not statement.strip() or len(statement) > 1000:
                continue
            skill = Skill.parse(json.loads(raw))
            if not action_authorized(caps, skill.action):
                continue
            # Canonical statement in the experiment makes paraphrases of the
            # same proposed skill share the same trial identity.
            spec = Experiment(environment, "Candidate visual skill produces positive native reward",
                              skill, "positive_reward", seed, trials)
            expected_id = hashlib.sha256(canonical(spec.describe()).encode()).hexdigest()
            if expected_id in known:
                continue
            ident = self.experiments.enqueue(spec)
            with closing(self.experiments.connect()) as db, db:
                inserted = db.execute("INSERT OR IGNORE INTO hypotheses VALUES (?,?,?,?)",
                                      (ident, statement, source_row, time.time())).rowcount
            if inserted:
                found.append(ident)
            if len(found) == limit:
                break
        return found

    def list(self, *, limit=100):
        if type(limit) is not int or not 1 <= limit <= 1000:
            raise ValueError("Invalid hypothesis listing limit")
        with closing(self.experiments.connect()) as db:
            rows = db.execute("SELECT experiment,statement,source_row FROM hypotheses ORDER BY created DESC,experiment LIMIT ?", (limit,)).fetchall()
        results = []
        for ident, statement, source_row in rows:
            experiment = self.experiments.get(ident)
            counts = experiment["counts"]
            state = experiment["state"]
            if state == "paused":
                status = "paused"
            elif state != "complete":
                status = "testing" if experiment["results"] or state == "running" else "pending"
            elif counts["contradicted"]:
                status = "mixed" if counts["supported"] else "contradicted"
            elif counts["supported"] >= 2:
                status = "supported"
            else:
                status = "inconclusive"
            results.append(dict(id=ident, statement=statement, source_row=source_row, status=status,
                                experiment=experiment))
        return results

    def run(self, environment, factory, *, limit=1):
        if type(limit) is not int or not 1 <= limit <= 100:
            raise ValueError("Invalid hypothesis trial limit")
        self.profile.check_environment(environment)
        executed = 0
        for _ in range(limit):
            with closing(self.experiments.connect()) as db:
                row = db.execute("""SELECT h.experiment FROM hypotheses h JOIN experiments e
                    ON h.experiment=e.id WHERE e.state='queued' ORDER BY h.created,h.experiment LIMIT 1""").fetchone()
            if row is None:
                break
            if self.experiments.run_one(row[0], environment, factory):
                executed += 1
        return dict(executed=executed, hypotheses=self.list())
