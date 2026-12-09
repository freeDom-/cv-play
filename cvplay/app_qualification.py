"""Managed local qualification runs, without arbitrary profile paths."""
import uuid

from .app_profiles import IDENT
from .unified_learning import UnifiedRun

MAX_RUNS = 16


class DashboardQualification:
    def __init__(self, root, jobs):
        self.workspace = root
        self.root = root / "qualification"
        self.jobs = jobs
        if self.root.is_symlink():
            raise ValueError("Invalid qualification directory")
        self.root.mkdir(exist_ok=True)

    def _check(self):
        if (self.root.is_symlink() or not self.root.is_dir() or
                self.root.resolve().parent != self.workspace.resolve()):
            raise ValueError("Invalid qualification directory")

    def _run(self, ident):
        self._check()
        if type(ident) is not str or IDENT.fullmatch(ident) is None:
            raise KeyError("Unknown qualification run")
        path = self.root / ident
        if path.is_symlink() or not path.is_dir() or path.resolve().parent != self.root.resolve():
            raise KeyError("Unknown qualification run")
        return UnifiedRun(path)

    def create(self, body):
        if set(body) != {"games", "episodes", "steps", "repetitions", "neural"}:
            raise ValueError("Invalid qualification request")
        with self.jobs.idle():
            self._check()
            if sum(1 for _ in self.root.iterdir()) >= MAX_RUNS:
                raise ValueError("Qualification run limit reached")
            ident = uuid.uuid4().hex
            run = UnifiedRun.create(self.root / ident, **body)
            return dict(id=ident, **run.status())

    def list(self):
        self._check()
        rows = []
        for path in self.root.iterdir():
            if len(rows) >= MAX_RUNS:
                break
            if IDENT.fullmatch(path.name):
                status = self._run(path.name).status()
                rows.append(dict(id=path.name, state=status["state"],
                                 completed=status["completed"], total=status["total"]))
        return sorted(rows, key=lambda row: row["id"])

    def get(self, ident):
        return dict(id=ident, **self._run(ident).status())

    def advance(self, ident, holdout):
        if type(holdout) is not bool:
            raise ValueError("Explicit holdout authorization required")
        with self.jobs.idle():
            run = self._run(ident)
            status = run.status()
            if status["state"] != ("ready" if holdout else "created"):
                raise ValueError("Qualification phase unavailable")
            def task(stop, progress):
                progress(qualification_run=ident, phase="holdout" if holdout else "training",
                         completed=status["completed"], total=status["total"])
                result = run.advance(holdout=holdout)
                return dict(qualification_run=ident, state=result["state"],
                            completed=result["completed"], total=result["total"],
                            qualified_games=result["qualified_games"])
            return self.jobs.start("qualification-phase", task, cancellable=False)
