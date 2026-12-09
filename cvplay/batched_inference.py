"""Single frozen neural model serving bounded spawned offline workers."""
from hashlib import sha256
from multiprocessing import get_context
from multiprocessing.connection import wait
from pathlib import Path
from tempfile import TemporaryDirectory
import random
import time

from .benchmark_games import SPLIT_SEEDS
from .core import Action,Decision,MAX_FRAME_BYTES
from .parallel import CAPS,GAME,MAX_WORKERS,MAX_EPISODES,MAX_SECONDS,_collect,_verify,_comparable
from .storage import canonical

MAX_WAIT=.01
MAX_QUEUED_BYTES=MAX_WORKERS*MAX_FRAME_BYTES


class RemotePolicy:
    def __init__(self,conn,index):
        self.conn,self.index=conn,index
        self.step=0

    def decide(self,obs,allowed_keys,history,goal):
        if tuple(allowed_keys)!=CAPS.keys or self.step>=2:
            raise ValueError("Invalid worker inference scope")
        self.conn.send(("infer",(self.index,self.step,obs.png)))
        key=self.conn.recv()
        if key not in CAPS.keys:
            raise ValueError("Invalid inference response")
        self.step+=1
        return Decision(Action(key),"Frozen shared neural policy")


def _batch_worker(root,tasks,conn):
    try:
        for index,seed,policy_seed in tasks:
            row=_collect(root,index,seed,policy_seed,model=RemotePolicy(conn,index))
            conn.send(("row",row))
        conn.send(("done",len(tasks)))
    except BaseException as exc:
        try:
            conn.send(("error",type(exc).__name__))
        except (OSError,EOFError):
            pass
        raise
    finally:
        conn.close()


def infer_batch(policy,frames):
    import torch
    from .neural import encode_png,NeuralPolicy
    if not isinstance(policy,NeuralPolicy) or policy.keys!=CAPS.keys or policy.network.training:
        raise ValueError("Inference requires a frozen scoped neural policy")
    if not isinstance(frames,(list,tuple)) or not 1<=len(frames)<=MAX_WORKERS or any(not isinstance(p,bytes) or not 1<=len(p)<=MAX_FRAME_BYTES for p in frames):
        raise ValueError("Invalid inference batch")
    with torch.inference_mode():
        scores=policy.logits(torch.stack([encode_png(p) for p in frames]))
        if scores.shape!=(len(frames),len(CAPS.keys)) or not torch.isfinite(scores).all().item():
            raise ValueError("Invalid batched neural output")
        return [CAPS.keys[i] for i in scores.argmax(1).cpu().tolist()]


def validate_request(value,expected,served,queued_bytes):
    if (not isinstance(value,tuple) or len(value)!=3 or type(value[0]) is not int or
            not expected or value[0]!=next(iter(expected)) or type(value[1]) is not int or
            value[1]!=len(served.get(value[0],[])) or not 0<=value[1]<2 or
            not isinstance(value[2],bytes) or not 1<=len(value[2])<=MAX_FRAME_BYTES or
            queued_bytes+len(value[2])>MAX_QUEUED_BYTES):
        raise ValueError("Invalid inference request")


def collect_batched(root,source,checkpoint,*,workers=2,episodes=8,batch_size=2,device="cpu",timeout=MAX_SECONDS):
    from .neural_training import NeuralCheckpoints,ReadOnlyNeuralProfile
    if (type(workers) is not int or not 1<=workers<=MAX_WORKERS or type(episodes) is not int or
            not workers<=episodes<=MAX_EPISODES or type(batch_size) is not int or not 1<=batch_size<=workers or
            type(timeout) not in (int,float) or not 0<timeout<=MAX_SECONDS):
        raise ValueError("Invalid batched collection limits")
    root,source=Path(root).absolute(),Path(source).absolute()
    if root.resolve()==source.resolve() or source.resolve() in root.resolve().parents:
        raise ValueError("Batched rollout root must be separate from checkpoint source")
    policy,_=NeuralCheckpoints(ReadOnlyNeuralProfile(source),GAME).load(checkpoint,device=device)
    policy.network.requires_grad_(False).eval()
    return _collect_model(root,policy,checkpoint,workers=workers,episodes=episodes,
                          batch_size=batch_size,device=device,timeout=timeout)


def collect_training_batch(root,policy,*,workers,episodes,batch_size,seed,offset,epsilon,timeout=MAX_SECONDS):
    from .neural import NeuralPolicy,validate_seed
    validate_seed(seed)
    if (type(policy) is not NeuralPolicy or policy.keys!=CAPS.keys or policy.network.training
            or any(p.requires_grad for p in policy.network.parameters())
            or type(workers) is not int or not 1<=workers<=MAX_WORKERS
            or type(episodes) is not int or not workers<=episodes<=MAX_EPISODES
            or type(batch_size) is not int or not 1<=batch_size<=workers
            or type(offset) is not int or not 0<=offset<=MAX_EPISODES-episodes
            or type(epsilon) not in (int,float) or not 0<=epsilon<=1
            or type(timeout) not in (int,float) or not 0<timeout<=MAX_SECONDS):
        raise ValueError("Invalid frozen training batch scope")
    return _collect_model(Path(root).absolute(),policy,None,workers=workers,episodes=episodes,
                          batch_size=batch_size,device=str(policy.device),timeout=timeout,
                          training_seed=seed,offset=offset,epsilon=epsilon)


def _collect_model(root,policy,checkpoint,*,workers,episodes,batch_size,device,timeout,
                   training_seed=None,offset=0,epsilon=0.):
    from .neural_training import state_digest
    digest=state_digest(policy)
    root.mkdir(parents=True,exist_ok=False)
    rng=random.Random(training_seed) if training_seed is not None else None
    tasks=[(i,SPLIT_SEEDS["train"][(offset+i)%len(SPLIT_SEEDS["train"])],
            rng.randrange(10**9) if rng is not None else 0) for i in range(episodes)]
    exploration={i:random.Random(policy_seed) for i,_,policy_seed in tasks} if rng is not None else {}
    ctx=get_context("spawn")
    processes=[]
    pending={}
    rows={}
    served={}
    queue={}
    sizes=[]
    wait_times=[]
    inference_seconds=0.
    started=time.monotonic()
    deadline=started+timeout
    try:
        for i in range(workers):
            chunk=tasks[i::workers]
            conn,child=ctx.Pipe()
            proc=ctx.Process(target=_batch_worker,args=(str(root),chunk,child))
            try:
                proc.start()
            except BaseException:
                conn.close()
                raise
            finally:
                child.close()
            processes.append(proc)
            pending[conn]=(proc,{task[0]:task for task in chunk},len(chunk))
        while pending:
            now=time.monotonic()
            if now>=deadline:
                raise TimeoutError("Batched collection deadline exceeded")
            if queue and (len(queue)>=batch_size or now-min(row[3] for row in queue.values())>=MAX_WAIT or len(queue)==len(pending)):
                selected=list(queue)[:batch_size]
                requests=[queue.pop(conn) for conn in selected]
                begin=time.monotonic()
                keys=infer_batch(policy,[row[2] for row in requests])
                inference_seconds+=time.monotonic()-begin
                sizes.append(len(keys))
                for conn,(index,step,png,arrived),key in zip(selected,requests,keys):
                    if training_seed is not None and exploration[index].random()<epsilon:
                        key=exploration[index].choice(CAPS.keys)
                    wait_times.append(begin-arrived)
                    served.setdefault(index,[]).append((sha256(png).hexdigest(),key))
                    conn.send(key)
                continue
            active=[conn for conn in pending if conn not in queue]
            delay=deadline-now
            if queue:
                delay=min(delay,max(0.,MAX_WAIT-(now-min(row[3] for row in queue.values()))))
            ready=wait(active,timeout=delay)
            for conn in ready:
                _,expected,count=pending[conn]
                try:
                    kind,value=conn.recv()
                except EOFError as exc:
                    raise RuntimeError("Inference worker exited without completion") from exc
                if kind=="error":
                    raise RuntimeError("Inference worker failed: "+str(value)[:80])
                if kind=="done":
                    if expected or type(value) is not int or value!=count:
                        raise ValueError("Incomplete inference worker")
                    conn.close()
                    del pending[conn]
                elif kind=="infer":
                    validate_request(value,expected,served,sum(len(row[2]) for row in queue.values()))
                    queue[conn]=(*value,time.monotonic())
                elif kind=="row":
                    index=value.get("index") if isinstance(value,dict) else None
                    if type(index) is not int or not expected or index!=next(iter(expected)) or index in rows or index not in served:
                        raise ValueError("Unexpected inference worker result")
                    rows[index]=_verify(root,value,expected.pop(index),served=served.pop(index))
                else:
                    raise ValueError("Unexpected inference worker message")
        for proc in processes:
            proc.join(max(0.,deadline-time.monotonic()))
            if proc.exitcode!=0:
                raise RuntimeError("Inference worker did not exit successfully")
        if len(rows)!=episodes or queue or served or state_digest(policy)!=digest:
            raise ValueError("Incomplete collection or frozen model changed")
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
    elapsed=time.monotonic()-started
    if elapsed>timeout:
        raise TimeoutError("Batched collection deadline exceeded")
    report=dict(schema_version=1,game=GAME,split="train",workers=workers,checkpoint=checkpoint,
                model_sha256=digest,device=device,batch_size=batch_size,seed=0,
                episodes=[rows[i] for i in range(episodes)],seconds=elapsed,episodes_per_second=episodes/max(elapsed,1e-9),
                inference_calls=len(sizes),inference_frames=sum(sizes),batch_sizes=sizes,
                mean_batch_size=sum(sizes)/len(sizes),inference_seconds=inference_seconds,
                mean_queue_seconds=sum(wait_times)/len(wait_times),max_queue_seconds=max(wait_times),
                inference_frames_per_second=sum(sizes)/max(inference_seconds,1e-9),
                coalescing_window_seconds=MAX_WAIT,hard_latency_guarantee=False,promotion=False,shared_profile=False)
    if training_seed is not None:
        report.update(training_seed=training_seed,offset=offset,epsilon=epsilon,
                      inference_precision="fp32",seed=training_seed)
    temporary=root/"manifest.tmp"
    with temporary.open("x",encoding="utf-8") as file:
        file.write(canonical(report))
        file.flush()
    temporary.replace(root/"manifest.json")
    return report


def benchmark_batched(source,checkpoint,*,workers=2,episodes=8,batch_size=2,device="cpu"):
    with TemporaryDirectory(prefix="cv-play-batching-") as root:
        single=collect_batched(Path(root)/"single",source,checkpoint,workers=workers,episodes=episodes,batch_size=1,device=device)
        batched=collect_batched(Path(root)/"batched",source,checkpoint,workers=workers,episodes=episodes,batch_size=batch_size,device=device)
    equivalent=_comparable(single)==_comparable(batched) and single["model_sha256"]==batched["model_sha256"]
    return dict(equivalent=equivalent,single=single,batched=batched,
                speedup=single["seconds"]/max(batched["seconds"],1e-9),promotion=False)
