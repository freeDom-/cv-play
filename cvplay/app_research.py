"""Managed research runs using the local application's existing job queue."""
from importlib.util import find_spec
from itertools import islice
import sqlite3
import uuid

from .app_profiles import IDENT

MAX_RUNS=8
FIELDS={"game","algorithm","checkpoints","steps","updates","repetitions","evaluation_episodes","seed"}


def available():
    return find_spec("torch") is not None


def _implementation():
    if not available():
        raise ValueError("Install cv-play[neural] for research experiments")
    try:
        from .research_run import ResearchRun, scope
    except (ImportError,OSError) as exc:
        raise ValueError("Optional neural runtime unavailable") from exc
    return ResearchRun,scope


def compact(status):
    """No checkpoint tensors or individual screenshot hashes on HTTP polls."""
    held={r["repetition"]:r["stages"] for r in status["holdout"] or []}
    repetitions=[]
    for row in status["training"]:
        index=row["repetition"]
        stages=[]
        for i,s in enumerate(row["stages"]):
            stage={k:s[k] for k in ("episode","optimizer_steps","sampled_windows",
                "candidate_native_window_steps","candidate_clipped_mass","collected_actions",
                "collected_bytes","replay_transitions","replay_bytes","policy_sha256")}
            stage["development"]=s["development"]["summary"]
            if index in held:
                h=held[index][i]
                stage.update(holdout=h["holdout"]["summary"],train_overlap=h["train_overlap"],
                             development_overlap=h["development_overlap"])
            stages.append(stage)
        repetitions.append(dict(repetition=index,seed=row["training_seed"],
                                seconds=status["seconds"][index],stages=stages))
    return dict(spec=status["spec"],state=status["state"],completed=status["completed"],
                total=status["total"],repetitions=repetitions,aggregate=status["aggregate"],
                holdout_evaluated=status["holdout_evaluated"],promotion=False,
                recovery_boundary=status["recovery_boundary"])


class DashboardResearch:
    def __init__(self,root,jobs):
        self.workspace=root
        self.root=root/"research"
        self.jobs=jobs
        if self.root.is_symlink():
            raise ValueError("Invalid research directory")
        self.root.mkdir(exist_ok=True)

    def _check(self):
        if self.root.is_symlink() or not self.root.is_dir() or self.root.resolve().parent!=self.workspace.resolve():
            raise ValueError("Invalid research directory")

    def _run(self,ident):
        self._check()
        if type(ident) is not str or IDENT.fullmatch(ident) is None:
            raise KeyError("Unknown research run")
        path=self.root/ident
        if path.is_symlink() or not path.is_dir() or path.resolve().parent!=self.root.resolve():
            raise KeyError("Unknown research run")
        return _implementation()[0](path)

    @staticmethod
    def _budget(spec):
        if (spec["checkpoints"][-1]>256 or spec["steps"]>128 or spec["updates"]>8
                or spec["repetitions"]>5 or spec["evaluation_episodes"]>20):
            raise ValueError("Dashboard research budget exceeded; use CLI for larger runs")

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
                rows.append(dict(id=path.name,**self._run(path.name).overview()))
            except (ValueError,RuntimeError,sqlite3.Error,KeyError) as exc:
                rows.append(dict(id=path.name,state="unavailable",completed=None,total=None,error=type(exc).__name__))
        return dict(available=True,runs=sorted(rows,key=lambda r:r["id"]))

    def create(self,body):
        if type(body) is not dict or set(body)!=FIELDS:
            raise ValueError("Invalid research configuration")
        with self.jobs.idle():
            self._check()
            cls,scope=_implementation()
            self._budget(scope(**body))
            if sum(1 for _ in islice(self.root.iterdir(),MAX_RUNS))>=MAX_RUNS:
                raise ValueError("Research run limit reached")
            ident=uuid.uuid4().hex
            run=cls.create(self.root/ident,**body)
            return dict(id=ident,**compact(run.status()))

    def get(self,ident):
        return dict(id=ident,**compact(self._run(ident).status()))

    def recover(self,ident):
        with self.jobs.idle():
            return dict(id=ident,**compact(self._run(ident).recover()))

    def advance(self,ident,body):
        if (type(body) is not dict or not {"holdout","all"}<=body.keys()
                or set(body)-{"holdout","all","memory_mib"}
                or type(body["holdout"]) is not bool or type(body["all"]) is not bool
                or body["holdout"] and body["all"]):
            raise ValueError("Explicit research phase authorization required")
        holdout,all_remaining=body["holdout"],body["all"]
        memory=body.get("memory_mib")
        if memory is not None and (type(memory) is not int or not 1024<=memory<=65536):
            raise ValueError("Invalid research memory budget")
        with self.jobs.idle():
            run=self._run(ident)
            status=run.status()
            self._budget(status["spec"])
            if status["state"]!=("ready" if holdout else "created"):
                raise ValueError("Research phase unavailable")
            def task(stop,progress):
                current=status
                phase="holdout" if holdout else "training"
                def update(**values):
                    progress(research_run=ident,phase=phase,completed=current["completed"],
                             total=current["total"],**values)
                while True:
                    update()
                    current=run.advance(holdout=holdout,memory_mib=memory,
                                        cancelled=None if holdout else stop.is_set,progress=update)
                    if holdout or not all_remaining or current["state"]!="created" or current["cancelled"]:
                        break
                return dict(research_run=ident,state=current["state"],completed=current["completed"],
                            total=current["total"],cancelled=current["cancelled"],
                            allocation=current["allocation"])
            return self.jobs.start("research-holdout" if holdout else "research-training",task,cancellable=not holdout)
