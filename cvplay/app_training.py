"""Dashboard adapters for persistent reference training and learning runs."""
from contextlib import closing
import json
import uuid
from types import SimpleNamespace

from .app_profiles import GOALS,IDENT
from .knowledge_library import environments
from .learning_run import LearningRun,LearningSpec
from .training import TrainingJobs,TrainingSpec

MAX_RUNS=64
MAX_TRAINING_JOBS=64


def ident(value):
    if type(value) is not str or IDENT.fullmatch(value) is None:
        raise KeyError("Unknown ID")
    return value


class DashboardTraining:
    def __init__(self,profiles,jobs):
        self.profiles=profiles
        self.jobs=jobs
        self.root=profiles.root/"learning"
        if self.root.is_symlink():
            raise ValueError("Invalid learning directory")
        self.root.mkdir(exist_ok=True)

    def store(self,profile_id,*,read_only=False):
        if read_only:
            info=self.profiles.get(profile_id)
            profile=SimpleNamespace(root=self.profiles._path(profile_id))
        else:
            info,profile=self.profiles.open(profile_id)
        if info["game"] not in environments():
            raise ValueError("Native desktop training is not supported")
        return info,TrainingJobs(profile,read_only=read_only)

    def create(self,profile_id,body):
        if set(body)!={"iterations","episodes","max_steps","explorer","autonomous"}:
            raise ValueError("Invalid training request")
        with self.jobs.idle():
            info,store=self.store(profile_id)
            game=info["game"]
            spec=TrainingSpec(environment=game,goal=GOALS[game],allow_efficient_ties=False,**body)
            if spec.iterations>10 or spec.episodes>16 or spec.max_steps>64:
                raise ValueError("Dashboard training budget exceeded")
            with closing(store.connect()) as db:
                if db.execute("SELECT COUNT(*) FROM jobs").fetchone()[0]>=MAX_TRAINING_JOBS:
                    raise ValueError("Training job limit reached")
            return store.get(store.create(spec,environments()[game]))

    def list(self,profile_id):
        info=self.profiles.get(profile_id)
        if info["game"] not in environments():
            raise ValueError("Native desktop training is not supported")
        if not (self.profiles._path(profile_id)/"training.sqlite3").is_file():
            return []
        _,store=self.store(profile_id,read_only=True)
        with closing(store.connect()) as db:
            rows=db.execute("""SELECT j.id,j.state,j.request,j.error,j.spec,
                         (SELECT COUNT(*) FROM iterations i WHERE i.job=j.id)
                         FROM jobs j ORDER BY j.created DESC LIMIT ?""",(MAX_TRAINING_JOBS,)).fetchall()
        return [dict(id=i,state=s,request=r,error=e,spec=json.loads(spec),completed=c)
                for i,s,r,e,spec,c in rows]

    def get(self,profile_id,job_id):
        if not (self.profiles._path(profile_id)/"training.sqlite3").is_file():
            raise KeyError("Unknown training job")
        _,store=self.store(profile_id,read_only=True)
        try:
            return store.get(ident(job_id))
        except ValueError as exc:
            raise KeyError("Unknown training job") from exc

    def request(self,profile_id,job_id,request):
        _,store=self.store(profile_id)
        ident(job_id)
        store.request(job_id,request)
        return store.get(job_id)

    def start(self,profile_id,job_id):
        with self.jobs.idle():
            info,store=self.store(profile_id)
            ident(job_id)
            row=store.get(job_id)
            spec=TrainingSpec.parse(row["spec"])
            if (row["state"] not in ("queued","paused") or spec.iterations>10 or
                    spec.episodes>16 or spec.max_steps>64 or spec.environment!=info["game"]):
                raise ValueError("Training job cannot be started in this dashboard")
            game=info["game"]
            factory=environments()[game]
            if row["state"]=="paused":
                store.resume_queued(job_id)
            def task(stop,progress):
                while True:
                    current=store.get(job_id)
                    progress(profile=profile_id,training_job=job_id,completed=current["completed"],
                             total=spec.iterations,state=current["state"])
                    if current["state"]!="queued":
                        break
                    if stop.is_set():
                        try:
                            store.request(job_id,"pause")
                        except ValueError:
                            if store.get(job_id)["state"] not in ("complete","cancelled"):
                                raise
                        break
                    if not store.run_one(job_id,game,factory,resume=False):
                        break
                final=store.get(job_id)
                return dict(profile=profile_id,training_job=job_id,state=final["state"],
                            completed=final["completed"],total=spec.iterations)
            return self.jobs.start("training",task)

    def _learning(self,run_id):
        ident(run_id)
        if self.root.is_symlink() or self.root.resolve().parent!=self.profiles.root.resolve():
            raise ValueError("Invalid learning directory")
        path=self.root/run_id
        if not path.is_dir() or path.is_symlink() or path.resolve().parent!=self.root.resolve():
            raise KeyError("Unknown learning run")
        return LearningRun(path)

    def create_learning(self,body):
        if set(body)!={"algorithm","episodes","seed","device"}:
            raise ValueError("Invalid learning specification")
        spec=LearningSpec(**body)
        if spec.device!="cpu" or spec.episodes>32:
            raise ValueError("Dashboard supports bounded CPU learning only")
        with self.jobs.idle():
            if self.root.is_symlink() or self.root.resolve().parent!=self.profiles.root.resolve():
                raise ValueError("Invalid learning directory")
            if sum(1 for _ in self.root.iterdir())>=MAX_RUNS:
                raise ValueError("Learning run limit reached")
            run_id=uuid.uuid4().hex
            run=LearningRun.create(self.root/run_id,spec)
            return dict(id=run_id,**run.status())

    def list_learning(self):
        if self.root.is_symlink() or self.root.resolve().parent!=self.profiles.root.resolve():
            raise ValueError("Invalid learning directory")
        result=[]
        for path in self.root.iterdir():
            if len(result)>=MAX_RUNS:
                break
            if IDENT.fullmatch(path.name):
                run=self._learning(path.name)
                with closing(run.connect()) as db:
                    row=db.execute("SELECT spec,state,error FROM run WHERE id=1").fetchone()
                if row is not None:
                    result.append(dict(id=path.name,spec=json.loads(row[0]),state=row[1],error=row[2]))
        return sorted(result,key=lambda r:r["id"])

    def get_learning(self,run_id):
        return dict(id=run_id,**self._learning(run_id).status())

    def advance_learning(self,run_id,holdout):
        if type(holdout) is not bool:
            raise ValueError("Explicit holdout authorization required")
        with self.jobs.idle():
            run=self._learning(run_id)
            state=run.status()
            phase={"created":"train","trained":"development","accepted":"holdout"}.get(state["state"])
            if phase is None or holdout!=(phase=="holdout"):
                raise ValueError("Learning phase unavailable")
            def task(stop,progress):
                progress(learning_run=run_id,phase=phase)
                row=run.advance(holdout=holdout)
                return dict(learning_run=run_id,state=row["state"])
            return self.jobs.start("learning-phase",task,cancellable=False)
