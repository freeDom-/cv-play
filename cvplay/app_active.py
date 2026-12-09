"""Managed active training runs through the existing local job queue."""
from importlib.util import find_spec
from itertools import islice
import sqlite3
import uuid

from .app_profiles import IDENT

MAX_RUNS=8


def available():
    return find_spec("torch") is not None


def _implementation():
    if not available():
        raise ValueError("Install cv-play[neural] for active training")
    try:
        from .active_run import ActiveRun
    except (ImportError,OSError) as exc:
        raise ValueError("Optional neural runtime unavailable") from exc
    return ActiveRun


class DashboardActive:
    def __init__(self,root,jobs):
        self.workspace=root
        self.root=root/"active-learning"
        self.jobs=jobs
        if self.root.is_symlink():
            raise ValueError("Invalid active learning directory")
        self.root.mkdir(exist_ok=True)

    def _check(self):
        if self.root.is_symlink() or not self.root.is_dir() or self.root.resolve().parent!=self.workspace.resolve():
            raise ValueError("Invalid active learning directory")

    def _run(self,ident):
        self._check()
        if type(ident) is not str or IDENT.fullmatch(ident) is None:
            raise KeyError("Unknown active run")
        path=self.root/ident
        if path.is_symlink() or not path.is_dir() or path.resolve().parent!=self.root.resolve():
            raise KeyError("Unknown active run")
        return _implementation()(path)

    @staticmethod
    def _budget(spec):
        if (len(spec["games"])>3 or len(spec["stages"])>3
                or any(s["episodes"]>8 or s["updates_per_episode"]>8 for s in spec["stages"])):
            raise ValueError("Dashboard active training budget exceeded; use CLI for larger runs")

    def list(self):
        self._check()
        if not available():
            return dict(available=False,runs=[])
        rows=[]
        for path in islice(self.root.iterdir(),MAX_RUNS+1):
            if len(rows)>=MAX_RUNS:
                break
            if not IDENT.fullmatch(path.name):
                continue
            try:
                status=self._run(path.name).overview()
                rows.append(dict(id=path.name,**status))
            except (ValueError,RuntimeError,sqlite3.Error,KeyError) as exc:
                rows.append(dict(id=path.name,state="unavailable",completed=None,total=None,error=type(exc).__name__))
        return dict(available=True,runs=sorted(rows,key=lambda r:r["id"]))

    def create(self,body):
        if type(body) is not dict or set(body)!={"games","horizons","episodes","updates","seed"}:
            raise ValueError("Invalid active training request")
        with self.jobs.idle():
            self._check()
            cls=_implementation()
            from .active_experiment import scope
            spec=scope(**body)
            self._budget(spec)
            if sum(1 for _ in islice(self.root.iterdir(),MAX_RUNS))>=MAX_RUNS:
                raise ValueError("Active run limit reached")
            ident=uuid.uuid4().hex
            run=cls.create(self.root/ident,**body)
            return dict(id=ident,**run.status())

    def get(self,ident):
        return dict(id=ident,**self._run(ident).status())

    def recover(self,ident):
        with self.jobs.idle():
            return dict(id=ident,**self._run(ident).recover())

    def advance(self,ident,body):
        if (type(body) is not dict or set(body)!={"holdout"} or type(body["holdout"]) is not bool):
            raise ValueError("Explicit active phase authorization required")
        holdout=body["holdout"]
        with self.jobs.idle():
            run=self._run(ident)
            status=run.status()
            self._budget(status["spec"])
            if status["state"]!=("ready" if holdout else "created"):
                raise ValueError("Active run phase unavailable")
            def task(stop,progress):
                phase="holdout" if holdout else "training"
                def update(**values):
                    progress(active_run=ident,phase=phase,completed=status["completed"],
                             total=status["total"],**values)
                update()
                result=run.advance(holdout=holdout,cancelled=None if holdout else stop.is_set,
                                   progress=update)
                return dict(active_run=ident,state=result["state"],completed=result["completed"],
                            total=result["total"],cancelled=result["cancelled"],
                            allocation=result["allocation"])
            return self.jobs.start("active-holdout" if holdout else "active-training",task,cancellable=not holdout)
