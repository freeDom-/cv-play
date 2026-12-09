"""Explicit offline human demonstrations and abstaining imitation candidates.

No global key hooks, native input injection or automatic reward promotion.
Only actions chosen through the dedicated operator interface are admitted.
"""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import __version__ as pillow_version

from .actions import capabilities_for
from .core import Action, Decision
from .engine import run_episode
from .knowledge_library import environments
from .recorded_objectives import (
    _dataset, _disjoint, _separate, _ids, _unique, _digest, decoded_digest, MAX_MANIFEST,
)
from .replay import _read, DIGEST
from .reasoning_artifacts import ReasoningArtifacts
from .storage import canonical
from .visual_lifecycle import _similarity, _encode

KIND = "operator-imitation-v1"
SEEDS = {split: tuple(range(offset + 30_000, offset + 30_016))
         for split,offset in (("train",0),("development",100_000_000),("holdout",200_000_000))}
MAX_STEPS = 64
MAX_PROTOTYPES = 16


def game_scope(game):
    games = environments()
    if type(game) is not str or game not in games:
        raise ValueError("Operator demonstrations require a registered offline game")
    factory = games[game]
    caps = capabilities_for(factory)
    if caps.extended or not caps.keys:
        raise ValueError("Operator demonstration v1 requires key-only capabilities")
    return factory, caps


def context(game, split, seed):
    if (type(split) is not str or split not in SEEDS or type(seed) is not int
            or seed not in SEEDS[split]):
        raise ValueError("Operator demonstration requires a reserved split seed")
    game_scope(game)
    return dict(schema_version=1,game=game,split=split,seed=seed,
                source="explicit-operator-interface")


class OperatorPolicy:
    def __init__(self, caps, ctx, choose):
        if not callable(choose):
            raise ValueError("Explicit operator callback required")
        self.caps, self.context, self.choose = caps, ctx, choose
        self.step = 0

    def decide(self, obs, allowed_keys, history, goal):
        if tuple(allowed_keys) != self.caps.keys:
            raise ValueError("Operator action scope changed")
        key = self.choose(obs, self.caps.keys, self.step)
        if key is None:
            return Decision(None,"Operator ended demonstration")
        action = Action(key)
        self.caps.authorize(action)
        self.step += 1
        return Decision(action,"Explicit operator-selected action")


def record(profile, game, *, split, seed, choose, steps=32, authorize=False):
    if authorize is not True:
        raise ValueError("Explicit offline demonstration authorization required")
    if type(steps) is not int or not 1<=steps<=MAX_STEPS:
        raise ValueError("Invalid operator demonstration step budget")
    ctx = context(game,split,seed)
    factory, caps = game_scope(game)
    profile.check_environment(game)
    profile.bind_environment(game)
    model = OperatorPolicy(caps,ctx,choose)
    env = factory()
    try:
        env.reset(seed)
    except BaseException:
        env.close()
        raise
    result = run_episode(env,profile,model,"Operator demonstration",mode="operator-visual-demo",
                         learn=False,max_steps=steps,max_age=120,expected_capabilities=caps)
    path=profile.root/"sessions"/result.session/"events.jsonl"
    digest=sha256(_read(path,4*1024*1024)).hexdigest()
    return dict(session=result.session,log_sha256=digest,context=ctx,steps=result.steps,
                reward=result.reward,terminal=result.terminal,
                source="explicit-operator-interface",promotion=False)


def console_record(profile,game,*,split,seed,steps,authorize):
    # The operator explicitly enters a game key in this process. No global
    # keyboard capture. Preview is a temporary local PNG, deleted on exit.
    with TemporaryDirectory(prefix="cv-play-operator-") as directory:
        path=Path(directory)/"frame.png"
        def choose(obs,keys,step):
            pending=path.with_suffix(".tmp")
            pending.write_bytes(obs.png)
            pending.replace(path)
            print(f"Step {step}: open or refresh {path}",flush=True)
            print("Allowed keys: "+", ".join(keys),flush=True)
            try:
                value=input("Enter one key, or blank to stop: ").strip().lower()
            except EOFError:
                return None
            return value or None
        return record(profile,game,split=split,seed=seed,choose=choose,steps=steps,authorize=authorize)


def parse_manifest(raw, split):
    if (type(raw) is not dict or set(raw)!={"schema_version","game","sessions"}
            or type(raw["schema_version"]) is not int or raw["schema_version"]!=1
            or type(raw["sessions"]) is not list):
        raise ValueError("Invalid demonstration manifest")
    game_scope(raw["game"])
    sessions=raw["sessions"]
    if any(type(s) is not dict or set(s)!={"id","log_sha256","seed"}
           or type(s["log_sha256"]) is not str or not DIGEST.fullmatch(s["log_sha256"])
           for s in sessions):
        raise ValueError("Invalid demonstration source record")
    _ids([s["id"] for s in sessions])
    seeds=[]
    for row in sessions:
        context(raw["game"],split,row["seed"])
        seeds.append(row["seed"])
    if len(set(seeds))!=len(seeds):
        raise ValueError("Demonstration seeds must be distinct within a split")
    if len(canonical(raw).encode())>MAX_MANIFEST:
        raise ValueError("Demonstration manifest exceeds budget")
    return raw


def load_manifest(path, split):
    return parse_manifest(json.loads(_read(Path(path),MAX_MANIFEST),object_pairs_hook=_unique),split)


def _collect(root, manifest, split):
    manifest=parse_manifest(manifest,split)
    factory,caps=game_scope(manifest["game"])
    sessions=[dict(id=s["id"],log_sha256=s["log_sha256"],labels=[])
              for s in manifest["sessions"]]
    contexts={s["id"]:context(manifest["game"],split,s["seed"]) for s in manifest["sessions"]}
    rows,meta=_dataset(root,sessions,operator_contexts=contexts)
    if meta["capabilities"]!=caps.describe():
        raise ValueError("Demonstration action scope differs")
    # Reproduce each offline trajectory from its declared seed and actual
    # logged actions. This verifies reproducibility, not human identity.
    # No native return is used as an imitation label.
    for session in manifest["sessions"]:
        env=factory()
        try:
            env.reset(session["seed"])
            terminal=False
            for row in (r for r in rows if r.session==session["id"]):
                if terminal or decoded_digest(env.observe().png)!=row.pair[0]:
                    raise ValueError("Demonstration does not reproduce from declared seed")
                action=Action(row.action)
                caps.authorize(action)
                terminal=env.act(action).terminal
                if decoded_digest(env.observe().png)!=row.pair[1]:
                    raise ValueError("Demonstration action result does not reproduce")
        finally:
            env.close()
    examples={}
    for row in rows:
        digest=row.pair[0]
        if digest in examples and examples[digest]!=(row.before,row.action):
            raise ValueError("Identical visual inputs have contradictory operator actions")
        examples[digest]=(row.before,row.action)
    return examples,dict(meta,unique_examples=len(examples),annotation_sha256=_digest(manifest))


def _prototypes(examples,caps):
    votes={key:Counter() for key in caps.keys}
    for feature,key in examples.values():
        caps.authorize(Action(key))
        if feature:
            votes[key][canonical(_encode(feature))]+=1
    return {key:[json.loads(raw) for raw,_ in sorted(votes[key].items(),
                    key=lambda item:(-item[1],item[0]))[:MAX_PROTOTYPES]]
            for key in caps.keys}


def suggest(features, prototypes):
    """Only a candidate action label; unknown or ambiguous contexts abstain."""
    scores={key:max((_similarity(features,p) for p in items),default=0.)
            for key,items in prototypes.items()}
    ranked=sorted(scores,key=lambda key:(-scores[key],key))
    if not ranked:
        return None
    first=ranked[0]
    second=scores[ranked[1]] if len(ranked)>1 else 0.
    return first if scores[first]>=.8 and scores[first]-second>=.15 else None


def _metrics(examples, prototypes):
    expected=Counter(key for _,key in examples.values())
    correct=Counter()
    abstained=0
    for feature,key in examples.values():
        predicted=suggest(feature,prototypes)
        abstained+=int(predicted is None)
        if predicted==key:
            correct[key]+=1
    count=len(examples)
    return dict(examples=count,actions=dict(expected),correct=sum(correct.values()),
                abstained=abstained,accuracy=sum(correct.values())/count if count else 0.,
                per_action_recall={key:correct[key]/n for key,n in sorted(expected.items())})


def _gate(metrics, sessions):
    return (len(sessions)>=2 and metrics["examples"]>=8 and len(metrics["actions"])>=2
            and min(metrics["actions"].values())>=2 and metrics["accuracy"]>=.9
            and min(metrics["per_action_recall"].values())>=.9)


def _build(source, train, development):
    train,development=parse_manifest(train,"train"),parse_manifest(development,"development")
    if train["game"]!=development["game"]:
        raise ValueError("Demonstration game scope differs")
    if {s["id"] for s in train["sessions"]}&{s["id"] for s in development["sessions"]}:
        raise ValueError("Demonstration session split overlap")
    _,caps=game_scope(train["game"])
    a,am=_collect(source,train,"train")
    b,bm=_collect(source,development,"development")
    _disjoint(am,bm)
    prototypes=_prototypes(a,caps)
    training,dev=_metrics(a,prototypes),_metrics(b,prototypes)
    return dict(schema_version=1,renderer=pillow_version,game=train["game"],
                train_manifest=train,development_manifest=development,training=am,development=bm,
                prototypes=prototypes,training_metrics=training,development_metrics=dev,
                accepted=_gate(training,train["sessions"]) and _gate(dev,development["sessions"])
                         and set(training["actions"])==set(dev["actions"]),
                source="explicit-operator-interface",native_authority=False,
                action_authority=False,promotion=False,holdout_evaluated=False)


def fit(source, root, train, development):
    _separate(source,root)
    payload=_build(source,train,development)
    root=Path(root)
    root.mkdir(parents=True,exist_ok=False)
    ident=ReasoningArtifacts(root).save(KIND,payload)
    return dict(artifact=ident,**payload)


def replay(source,root,ident):
    _separate(source,root)
    payload=ReasoningArtifacts(root).load(KIND,ident)
    if (payload.get("schema_version")!=1 or "train_manifest" not in payload
            or "development_manifest" not in payload):
        raise ValueError("Invalid frozen demonstration artifact")
    rebuilt=_build(source,payload["train_manifest"],payload["development_manifest"])
    if canonical(rebuilt)!=canonical(payload):
        raise ValueError("Frozen demonstration evidence differs")
    return rebuilt


def validate(source,root,ident,holdout):
    payload=replay(source,root,ident)
    holdout=load_manifest(holdout,"holdout") if isinstance(holdout,Path) else parse_manifest(holdout,"holdout")
    if holdout["game"]!=payload["game"]:
        raise ValueError("Demonstration game scope differs")
    prior={r["session"] for key in ("training","development") for r in payload[key]["recordings"]}
    if prior&{s["id"] for s in holdout["sessions"]}:
        raise ValueError("Demonstration session split overlap")
    examples,meta=_collect(source,holdout,"holdout")
    _disjoint(payload["training"],meta)
    _disjoint(payload["development"],meta)
    metrics=_metrics(examples,payload["prototypes"])
    return dict(artifact=ident,game=payload["game"],holdout=meta,metrics=metrics,
                validated=payload["accepted"] and _gate(metrics,holdout["sessions"])
                          and set(metrics["actions"])==set(payload["training_metrics"]["actions"]),
                source="explicit-operator-interface",native_authority=False,
                action_authority=False,promotion=False,holdout_evaluated=True)


class CandidateHints:
    """Development-accepted, replayed operator priors for offline exploration."""
    def __init__(self,source,root,ident,game,caps):
        payload=replay(source,root,ident)
        if not payload["accepted"] or payload["game"]!=game or payload["training"]["capabilities"]!=caps.describe():
            raise ValueError("Operator imitation prior is not accepted for this scope")
        self.game,self.caps,self.prototypes,self.ident=game,caps,payload["prototypes"],ident

    def propose(self,obs):
        from .reasoning_data import features
        key=suggest(features(obs.png),self.prototypes)
        if key is None:
            return None
        action=Action(key)
        self.caps.authorize(action)
        return action
