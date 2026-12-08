"""Bounded spawned offline rollout workers with separate persistent profiles."""
from multiprocessing import get_context
from multiprocessing.connection import wait
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import random
import time

from .benchmark_games import SPLIT_SEEDS
from .core import Action,Decision
from .engine import run_episode
from .neural_benchmark import NeuralChain
from .replay import _episode,SESSION
from .storage import Profile,canonical

MAX_WORKERS=4
MAX_EPISODES=64
MAX_SECONDS=120
GAME="neural-chain"
CAPS=NeuralChain.action_capabilities


class RandomPolicy:
    def __init__(self,seed):
        self.rng=random.Random(seed)

    def decide(self,obs,allowed_keys,history,goal):
        if tuple(allowed_keys)!=CAPS.keys:
            raise ValueError("Worker action scope differs")
        return Decision(Action(self.rng.choice(allowed_keys)))


def _episode_path(root,index):
    return Path(root)/f"episode-{index:04d}"


def _collect(root,index,seed,policy_seed,*,model=None):
    path=_episode_path(root,index)
    path.mkdir(exist_ok=False)
    profile=Profile(path)
    profile.bind_environment(GAME)
    env=NeuralChain()
    try:
        env.reset(seed)
    except BaseException:
        env.close()
        raise
    result=run_episode(env,profile,RandomPolicy(policy_seed) if model is None else model,"Explore the visible game",learn=True,
                       mode="train",max_steps=2,expected_capabilities=CAPS)
    if not result.terminal or result.unknown_rewards or result.http_requests:
        raise ValueError("Incomplete native worker trajectory")
    return dict(index=index,seed=seed,policy_seed=policy_seed,session=result.session)


def _worker(root,tasks,send):
    try:
        for index,seed,policy_seed in tasks:
            send.send(("row",_collect(root,index,seed,policy_seed)))
        send.send(("done",len(tasks)))
    except BaseException as exc:
        # Never pass exception objects or untrusted arbitrary payloads.
        try:
            send.send(("error",type(exc).__name__))
        except (OSError,EOFError):
            pass
        raise
    finally:
        send.close()


class _ReadOnlyProfile:
    def __init__(self,root):
        self.root=Path(root)

    def connect(self):
        import sqlite3
        path=self.root/"knowledge.sqlite3"
        if path.is_symlink() or self.root.is_symlink() or not path.is_file():
            raise ValueError("Invalid worker profile")
        db=sqlite3.connect(path.resolve().as_uri()+"?mode=ro",uri=True,timeout=10)
        db.execute("PRAGMA query_only=ON")
        return db


def _verify(root,row,expected,*,served=None):
    index,seed,policy_seed=expected
    if not isinstance(row,dict) or set(row)!={"index","seed","policy_seed","session"} or any(type(row[k]) is not int for k in ("index","seed","policy_seed")) or (row["index"],row["seed"],row["policy_seed"])!=expected or not isinstance(row["session"],str) or not SESSION.fullmatch(row["session"]):
        raise ValueError("Worker identity differs")
    profile=_ReadOnlyProfile(_episode_path(root,index))
    scope,transitions,_=_episode(profile,row["session"])
    if (scope["environment"]!=GAME or scope["capabilities"]!=CAPS.describe() or not 1<=len(transitions)<=2 or
            not transitions[-1].terminal or any(t.reward_source!="native" or t.reward is None for t in transitions)):
        raise ValueError("Worker native trajectory differs")
    env=NeuralChain()
    try:
        env.reset(seed)
        if env.observe().png!=transitions[0].before:
            raise ValueError("Worker initial frame differs from assigned seed")
        rng=random.Random(policy_seed)
        if served is not None and len(served)!=len(transitions):
            raise ValueError("Worker inference count differs")
        for step,t in enumerate(transitions):
            expected_key=rng.choice(CAPS.keys) if served is None else served[step][1]
            if served is not None and served[step][0]!=t.describe()["before"]:
                raise ValueError("Worker inference frame differs")
            if t.action!=expected_key or env.observe().png!=t.before:
                raise ValueError("Worker action or frame differs from seeded policy")
            outcome=env.act(Action(t.action))
            if outcome.reward!=t.reward or outcome.terminal is not t.terminal or env.observe().png!=t.after:
                raise ValueError("Worker native outcome differs from deterministic reference")
    finally:
        env.close()
    return dict(row,transitions=[t.describe() for t in transitions],reward=sum(t.reward for t in transitions),
                terminal=True,profile=f"episode-{index:04d}")


def collect_parallel(root,*,workers=2,episodes=8,seed=0,timeout=MAX_SECONDS):
    if (type(workers) is not int or not 1<=workers<=MAX_WORKERS or type(episodes) is not int or
            not 1<=episodes<=MAX_EPISODES or workers>episodes or type(seed) is not int or not 0<=seed<=10**9 or
            type(timeout) not in (int,float) or not 0<timeout<=MAX_SECONDS):
        raise ValueError("Invalid parallel rollout limits")
    root=Path(root).absolute()
    root.mkdir(parents=True,exist_ok=False)
    rng=random.Random(seed)
    tasks=[(i,SPLIT_SEEDS["train"][i%len(SPLIT_SEEDS["train"])],rng.randrange(10**9)) for i in range(episodes)]
    ctx=get_context("spawn")
    processes=[]
    pending={}
    rows={}
    start=time.monotonic()
    deadline=start+timeout
    try:
        for i in range(workers):
            chunk=tasks[i::workers]
            receive,send=ctx.Pipe(duplex=False)
            proc=ctx.Process(target=_worker,args=(str(root),chunk,send))
            try:
                proc.start()
            except BaseException:
                receive.close()
                raise
            finally:
                send.close()
            processes.append(proc)
            pending[receive]=(proc,{task[0]:task for task in chunk},len(chunk))
        while pending:
            remaining=deadline-time.monotonic()
            if remaining<=0:
                raise TimeoutError("Parallel rollout deadline exceeded")
            ready=wait(list(pending),timeout=remaining)
            if not ready:
                raise TimeoutError("Parallel rollout deadline exceeded")
            for conn in ready:
                proc,expected,count=pending[conn]
                try:
                    kind,value=conn.recv()
                except EOFError as exc:
                    raise RuntimeError("Parallel worker exited without completion") from exc
                if kind=="error":
                    raise RuntimeError("Parallel worker failed: "+str(value)[:80])
                if kind=="done":
                    if expected or type(value) is not int or value!=count:
                        raise ValueError("Incomplete parallel worker results")
                    conn.close()
                    del pending[conn]
                elif kind=="row":
                    index=value.get("index") if isinstance(value,dict) else None
                    if type(index) is not int or index not in expected or index in rows:
                        raise ValueError("Unexpected parallel worker result")
                    rows[index]=_verify(root,value,expected.pop(index))
                    if time.monotonic()>deadline:
                        raise TimeoutError("Parallel verification deadline exceeded")
                else:
                    raise ValueError("Unexpected worker message")
        for proc in processes:
            proc.join(max(0.,deadline-time.monotonic()))
            if proc.exitcode!=0:
                raise RuntimeError("Parallel worker did not exit successfully")
        if len(rows)!=episodes:
            raise ValueError("Incomplete parallel rollout")
    finally:
        for conn in pending:
            conn.close()
        for proc in processes:
            if proc.is_alive():
                proc.terminate()
        for proc in processes:
            proc.join(2)
            if proc.is_alive():
                proc.kill()
                proc.join(2)
            if not proc.is_alive():
                proc.close()
    elapsed=time.monotonic()-start
    if elapsed>timeout:
        raise TimeoutError("Parallel rollout deadline exceeded")
    report=dict(schema_version=1,game=GAME,split="train",workers=workers,seed=seed,
                episodes=[rows[i] for i in range(episodes)],seconds=elapsed,episodes_per_second=episodes/max(elapsed,1e-9),
                promotion=False,shared_profile=False)
    temporary=root/"manifest.tmp"
    with temporary.open("x",encoding="utf-8") as file:
        file.write(canonical(report))
        file.flush()
    temporary.replace(root/"manifest.json")
    return report


def _comparable(report):
    return [dict(index=r["index"],seed=r["seed"],policy_seed=r["policy_seed"],reward=r["reward"],
                 transitions=[{k:v for k,v in t.items() if k!="session"} for t in r["transitions"]])
            for r in report["episodes"]]


def benchmark_parallel(*,workers=2,episodes=8,seed=0):
    with TemporaryDirectory(prefix="cv-play-parallel-") as root:
        serial=collect_parallel(Path(root)/"serial",workers=1,episodes=episodes,seed=seed)
        parallel=collect_parallel(Path(root)/"parallel",workers=workers,episodes=episodes,seed=seed)
    if _comparable(serial)!=_comparable(parallel):
        raise ValueError("Parallel rollout differs from seeded serial execution")
    return dict(episodes=episodes,workers=workers,serial_seconds=serial["seconds"],parallel_seconds=parallel["seconds"],
                serial_episodes_per_second=serial["episodes_per_second"],parallel_episodes_per_second=parallel["episodes_per_second"],
                speedup=serial["seconds"]/max(parallel["seconds"],1e-9),equivalent=True,promotion=False)
