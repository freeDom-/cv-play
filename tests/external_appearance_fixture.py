"""Private, bounded FrozenLake appearance-transfer benchmark support.

No registration as a cv-play policy: it is only imported by the offline test.
The fixed train views and separately parameterized holdouts are not tuned on
one another. All actions run on the repository-owned in-process provider.
"""
from io import BytesIO
from hashlib import sha256
from time import monotonic, perf_counter_ns
from types import MappingProxyType
import json

import numpy as np
from PIL import Image

from cvplay import learned_catalog_qualification as q
from cvplay.core import Observation, Action, Decision
from cvplay.credit import CreditPolicy
from cvplay.engine import run_episode
from cvplay.external_games import FrozenLake, provider_scope
from cvplay.replay import _read
from cvplay.storage import Profile, canonical
from cvplay.strategy_bundle import StrategyScope

TRAIN = ("identity", "gamma80", "gamma120", "cast-warm", "cast-cool", "shift-left", "shift-right")
TEST = ("identity", "dusk", "screen-film", "inset-cycle")
DISTANCES = (.01, .025, .05, .1, .20, .40)
RATIOS = (.55, .70, .85, .95)


def digest(bs):
    return sha256(bs).hexdigest()

def _training_view(im, v):
    if v=='identity':
        return im
    if v in ('shift-left','shift-right'):
        result=Image.new('RGB',im.size,im.getpixel((0,0)))
        result.paste(im,(-2 if v=='shift-left' else 2,0))
        return result
    settings={
        'gamma80':(.80,(1,1,1),(0,0,0)),
        'gamma120':(1.20,(1,1,1),(0,0,0)),
        'cast-warm':(1.,(1.03,.96,.89),(3,0,0)),
        'cast-cool':(1.,(.90,.96,1.05),(0,0,3)),
    }
    gamma,gain,bias=settings[v]
    amp=np.asarray(im,dtype=np.float32)/255
    return Image.fromarray(np.uint8(np.rint(np.clip(255*amp**gamma*gain+bias,0,255))))

def _holdout_view(im, v):
    if v=='identity':
        return im
    if v=='inset-cycle':
        r,g,b=im.split()
        color=Image.merge('RGB',(b,r,g))
        result=Image.new('RGB',im.size,(12,12,12))
        small=color.resize((im.width*4//5,im.height*4//5),Image.Resampling.NEAREST)
        result.paste(small,(im.width-small.width,im.height-small.height))
        return result
    gamma,gain,bias=(1.27,(.72,.82,.64),(6,4,8)) if v=='dusk' else (.91,(1.11,.96,.77),(4,9,15))
    amp=np.asarray(im,dtype=np.float32)/255
    y,x=np.indices((im.height,im.width))
    if v=='dusk':
        extra=1-.12*((2*y/(im.height-1)-1)**2+(2*x/(im.width-1)-1)**2)
        out=255*amp**gamma*gain*extra[:,:,None]+bias
    elif v=='screen-film':
        checker=((y//4+x//4)%2)*4-2
        out=255*amp**gamma*gain+bias+checker[:,:,None]
    else:
        raise ValueError('bad variant')
    return Image.fromarray(np.uint8(np.rint(np.clip(out,0,255))))

def feature(im):
    x=np.asarray(im.resize((24,24),Image.Resampling.BOX),np.float32)/255
    return ((x-x.mean((0,1)))/np.maximum(x.std((0,1)),.08)).reshape(-1).copy()

def pixels(png):
    with Image.open(BytesIO(png),formats=['PNG']) as im:
        if im.mode!='RGB' or im.size!=q._SIZE or im.is_animated:
            raise ValueError('wrong scope pixels')
        return im.copy()

def rgbhash(im):
    return digest(im.tobytes())

class Bank:
    def __init__(self,frames,vocabulary):
        self.labels=[]
        self.names=[]
        ary=[]
        png_set, rgb_set=set(),set()
        for v in TRAIN:
            for d,raw in sorted(frames.items()):
                im=_training_view(Image.frombytes('RGB',q._SIZE,raw),v)
                self.labels.append(vocabulary[d])
                self.names.append(v)
                ary.append(feature(im))
                png_set.add(Observation.from_image(im).digest)
                rgb_set.add(rgbhash(im))
        assert len(ary)<=7*q._MAX_FRAMES
        self.x=np.stack(ary)
        self.x.flags.writeable=False
        self.labels=tuple(self.labels)
        self.names=np.asarray(self.names)
        self.names.flags.writeable=False
        self.png_set=frozenset(png_set)
        self.rgb_set=frozenset(rgb_set)
        probe=[]
        for i,v in enumerate(self.names):
            mask=self.names!=v
            predicted,d,other=self._score(self.x[i],mask)
            probe.append((self.labels[i],predicted,d,other))
        choices=[]
        for d in DISTANCES:
            for ratio in RATIOS:
                judged=[(expected,accept(predicted,dist,other,d,ratio)) for expected,predicted,dist,other in probe]
                wrong=sum(y is not None and x!=y for x,y in judged)
                right=sum(y is not None and x==y for x,y in judged)
                if wrong==0:
                    choices.append((right,-d,-ratio))
        right,d,ratio=max(choices,default=(0,0.,0.))
        self.distance,self.ratio=-d,-ratio
        self.calibration=dict(probe_count=len(probe),correct_accepted=right,
               positive_label_rows=sum(x is not None for x,*_ in probe),
               d=self.distance,ratio=self.ratio)
    def _score(self,f,mask=None):
        d=np.mean(np.square(self.x-f),axis=1)
        if mask is not None:
            d[~mask]=np.inf
        i=int(d.argmin())
        label=self.labels[i]
        other=min(x for x,y in zip(d,self.labels) if y!=label)
        return label,float(d[i]),float(other)
    def decision(self,im):
        return accept(*self._score(feature(im)),self.distance,self.ratio)
    def content_hash(self):
        return digest(self.x.tobytes()+canonical([self.labels,self.names.tolist(),self.calibration]).encode())

def accept(label,d,other,d_limit,ratio):
    return label if label is not None and other>0 and d<=d_limit and d<ratio*other else None

class OfflineNearest:
    def __init__(self,bank):
        self.bank=bank
        self.keys=[]
        self.ns=[]
    def decide(self,obs,allowed_keys,history,goal):
        if tuple(allowed_keys)!=q._CAPS.keys:
            raise AssertionError('wrong private fixture action scope')
        t=perf_counter_ns()
        key=self.bank.decision(pixels(obs.png))
        self.ns.append(perf_counter_ns()-t)
        self.keys.append(key)
        return Decision(Action(key) if key else None)

def env_factory(name):
    class Observed(FrozenLake):
        def __init__(self):
            super().__init__()
            self.capture={}
            self.delivered=[]
            self.last_outcome=None
            self.first=None
        def observe(self):
            obs=super().observe()
            if name!='identity':
                im=_holdout_view(pixels(obs.png),name)
                obs=Observation.from_image(im)
                hash_rgb=rgbhash(im)
            else:
                hash_rgb=rgbhash(pixels(obs.png))
            self.capture[obs.digest]=hash_rgb
            return obs
        def act(self,action):
            self.last_outcome = super().act(action)
            self.delivered.append(action.key)
            return self.last_outcome
    return Observed

def prepare(env,seed,shifted):
    env.reset(seed)
    if shifted:
        for key in q._SHIFTED_PREFIX:
            assert not env.act(Action(key)).terminal
        assert env.delivered==list(q._SHIFTED_PREFIX)
        env.delivered.clear()
        env.last_outcome=None

def case(factory, seed, shifted, model, root, goal_pngs):
    e=factory()
    try:
        prepare(e, seed, shifted)
    except BaseException:
        e.close()
        raise
    end=run_episode(e,root,model,'Achieve the visible objective',mode='evaluate',learn=False,
                    max_steps=q._STEPS,expected_capabilities=q._CAPS)
    if end.http_requests or end.unknown_rewards:
        raise AssertionError('unknown/native evidence failure')
    p=root.root/'sessions'/end.session
    logs=[json.loads(line) for line in _read(p / 'events.jsonl', q._MAX_LOG).splitlines()]
    steps=[item for item in logs if item['event']=='action_request']
    outcomes=[item for item in logs if item['event']=='action_result']
    assert [s['key'] for s in steps]==e.delivered and len(steps)==len(outcomes)==end.steps
    assert [row["event"] for row in logs[:3]] == ["session_start", "configuration", "initial_observation"]
    assert logs[2]["frame"] == end.initial_frame + ".png"
    assert logs[-1]["event"] == "session_end" and logs[-1]["steps"] == end.steps
    for digest, expected_rgb in e.capture.items():
        raw = _read(p / (digest + '.png'), q._MAX_PNG)
        assert sha256(raw).hexdigest() == digest and rgbhash(pixels(raw)) == expected_rgb
    local_abstentions = 0
    if isinstance(model, OfflineNearest):
        assert [key for key in model.keys if key is not None] == e.delivered
        local_abstentions = model.keys.count(None)
        assert local_abstentions in (0, 1)
        if local_abstentions:
            assert model.keys[-1] is None and not end.terminal
    goal=bool(e.last_outcome and e.last_outcome.terminal and e.last_outcome.reward==1.)
    assert (end.reward==1 and end.terminal)==goal
    if goal:
        last = outcomes[-1]
        assert last['reward'] == 1. and last['terminal'] and last['reward_source'] == 'native'
        # Terminal return and independently transformed positive training goal
        # must agree. Neither the goal pixels nor variant labels reach the chooser.
        assert last['after'] in goal_pngs
    return dict(first=end.initial_frame,goal=goal,actions=end.steps,
                shifted=shifted,sequence=e.delivered,seen=e.capture,
                local_abstentions=local_abstentions,
                local_ns=model.ns if isinstance(model,OfflineNearest) else [])

def qualified_guard(factory, seed, shifted, root, vocabulary, goals, skills, monkeypatch):
    # Inject only the disposable renderer. Keep production's exact digest
    # allowance and fail-closed behavior, even for the new appearances.
    with monkeypatch.context() as override:
        override.setattr(q, "FrozenLake", factory)
        g=q._evaluate(root, vocabulary, goals, skills, seed, shifted=shifted)
    return dict(first=g['initial_png'],goal=g['goal'],actions=g['actions'],
                shifted=shifted,withheld=g['guarded_unknown'])

def summarize(r):
    return dict(goals=sum(x['goal'] for x in r),actions=sum(x['actions'] for x in r),
                standard_goals=sum(x['goal'] and not x['shifted'] for x in r),
                shifted_goals=sum(x['goal'] and x['shifted'] for x in r),
                nonempty_episodes=sum(x['actions']>0 for x in r),
                withheld=sum(x.get('withheld',False) for x in r),
                sequences=[''.join(x['sequence']) for x in r if 'sequence' in x])

def measure(root, monkeypatch):
    t0=monotonic()
    source=Profile(root/'train')
    provider=FrozenLake.scope()
    for _ in range(10):
        q.train_external(source,q._GAME,episodes=10,max_steps=q._STEPS,authorize=True)
        q._workspace_size(source.root)
    frames,values,goals,train_steps,train_pos=q._training_evidence(source,provider)
    vocabulary=MappingProxyType(q._labels(frames,values))
    scope=StrategyScope(q._GAME,digest(canonical(provider).encode())[:48],'offline-gym',q._SIZE,q._CAPS)
    bundle=q._catalog(frames,vocabulary,scope)
    seed_order=tuple(q._HOLDOUT)
    assert not set(seed_order)&set(q._TRAIN)
    source_bytes=q._workspace_size(source.root)
    db_digest=digest(_read(source.root / 'knowledge.sqlite3', q._MAX_BYTES))
    # Freeze all training-only prototypes and selection before first holdout reset.
    # Neither the underlying state nor observation's renderer tag reaches the model.
    bank=Bank(frames,vocabulary)
    bank_digest=bank.content_hash()
    values=MappingProxyType(values)
    i0=monotonic()
    report={}
    for v in TEST:
        x0=monotonic()
        goal_pngs = frozenset(
            Observation.from_image(_holdout_view(Image.frombytes("RGB", q._SIZE, frames[g]), v)).digest + ".png"
            for g in goals
        )
        fac=env_factory(v)
        arms=('exact','cold','augmented')
        result={a:[] for a in (*arms,'exact_guard')}
        scratch=Profile(root/v/'episodes')
        for k,seed in enumerate(seed_order):
            shifted=bool(k%2)
            for a in arms[k%3:]+arms[:k%3]:
                model=OfflineNearest(bank) if a=='augmented' else CreditPolicy(values if a=='exact' else {},seed)
                r=case(fac, seed, shifted, model, scratch, goal_pngs)
                result[a].append(r)
            result['exact_guard'].append(qualified_guard(fac,seed,shifted,root/v/'guard', vocabulary, goals, bundle.skills, monkeypatch))
            if len({r[-1]['first'] for r in result.values()})!=1:
                raise AssertionError('unpaired pixels')
        observed={}
        for arm in arms:
            for r in result[arm]:
                observed.update(r['seen'])
        raw={r['first'] for r in result['cold']}
        rgb={observed[h] for h in raw}
        png_overlap = observed.keys() & bank.png_set
        rgb_overlap = set(observed.values()) & bank.rgb_set
        if v != 'identity':
            assert not png_overlap and not rgb_overlap, "holdout aliases original or augmented training pixels"
        decision_ns=[n for row in result['augmented'] for n in row['local_ns']]
        report[v]=dict(arms={a:summarize(rows) for a,rows in result.items()},
            unique_initial_png=len(raw),augmented_training_start_png_overlap=len(raw&bank.png_set),
            augmented_training_start_rgb_overlap=len(rgb&bank.rgb_set),
            unique_observed_png=len(observed),augmented_training_all_png_overlap=len(png_overlap),
            augmented_training_all_rgb_overlap=len(rgb_overlap),
            augmented_local_decisions=len(decision_ns),
            augmented_abstentions=sum(r['local_abstentions'] for r in result['augmented']),
            augmented_actions=sum(r['actions'] for r in result['augmented']),
            augmented_p95_ms=round(float(np.percentile(decision_ns,95))/1e6,4),
            seconds=round(monotonic()-x0,3))
    assert digest(_read(source.root / 'knowledge.sqlite3', q._MAX_BYTES))==db_digest
    assert bank.content_hash()==bank_digest
    return dict(games=provider_scope(),train_steps=train_steps,train_positive=train_pos,
          training_frames=len(frames),augmentations=list(TRAIN),training_rows=len(bank.labels),
          frozen_bank_bytes=bank.x.nbytes,frozen_bank_sha256=bank_digest,holdout_seeds=list(seed_order),
          calibration=bank.calibration,training_and_freeze_seconds=round(i0-t0,3),
          source_bytes=source_bytes,fixture_storage_bytes=q._workspace_size(root),
          total_seconds=round(monotonic()-t0,3), results=report)
