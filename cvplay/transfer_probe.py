"""Frozen policy stress test on a reserved adapter and visual variants.

'Reserved' means absent from this experiment's training and development,
not unknown to the codebase or unseen in every previous experiment.
No target adaptation, remapped control authority or inferred feedback.
"""
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image,ImageOps

from .actions import capabilities_for
from .active_experiment import KIND,GAMES_ALLOWED,rebuild,_evaluate
from .core import Observation,MAX_FRAME_BYTES
from .neural_training import GAMES
from .reasoning_artifacts import ReasoningArtifacts

VARIANTS=("identity","palette-cycle","inset")
SEEDS=tuple(range(200090000,200090004))


def transform(obs,variant):
    if type(variant) is not str or variant not in VARIANTS:
        raise ValueError("Unknown frozen visual variation")
    if variant=="identity":
        return obs
    with Image.open(BytesIO(obs.png)) as raw:
        if raw.format!="PNG" or raw.mode!="RGB" or not 1<=raw.width<=1280 or not 1<=raw.height<=960:
            raise ValueError("Invalid visual variation source")
        im=raw.copy()
    if variant=="palette-cycle":
        r,g,b=im.split()
        im=Image.merge("RGB",(b,r,g))
    else:
        width,height=im.size
        resized=im.resize((max(1,width*4//5),max(1,height*4//5)),Image.Resampling.NEAREST)
        canvas=Image.new("RGB",(width,height),(12,12,12))
        canvas.paste(resized,(width-resized.width,height-resized.height))
        im=canvas
    data=BytesIO()
    im.save(data,format="PNG")
    if len(data.getvalue())>MAX_FRAME_BYTES:
        raise ValueError("Visual variation exceeds observation budget")
    return Observation(data.getvalue(),obs.captured_at,obs.geometry)


def variant_factory(factory,variant):
    if variant not in VARIANTS:
        raise ValueError("Unknown frozen visual variation")
    caps=capabilities_for(factory)
    if caps.extended:
        raise ValueError("Visual variation requires key-only capabilities")
    class VisualVariant:
        allowed_keys=caps.keys
        action_capabilities=caps
        def __init__(self):
            self._env=factory()
            if capabilities_for(self._env)!=caps:
                self._env.close()
                raise ValueError("Visual variation environment scope changed")
        def reset(self,seed):
            self._env.reset(seed)
        def observe(self):
            return transform(self._env.observe(),variant)
        def act(self,action):
            caps.authorize(action)
            return self._env.act(action)
        def close(self):
            self._env.close()
    return VisualVariant


def _validate_pair(stored,source,target):
    spec=stored.get("scope")
    if (type(spec) is not dict or type(spec.get("games")) is not list
            or type(source) is not str or type(target) is not str
            or source not in GAMES_ALLOWED or target not in GAMES_ALLOWED
            or source not in spec["games"] or target in spec["games"] or source==target):
        raise ValueError("Target adapter must be reserved from all source experiment games")
    caps=capabilities_for(GAMES[source][0])
    if caps.extended or caps!=capabilities_for(GAMES[target][0]):
        raise ValueError("Reserved transfer requires exact matching key-only capabilities")
    return caps


def evaluate(root,ident,*,source,target,authorize=False):
    if authorize is not True:
        raise ValueError("Explicit reserved transfer authorization required")
    artifact=ReasoningArtifacts(root).load(KIND,ident)
    caps=_validate_pair(artifact,source,target)
    output={}
    with TemporaryDirectory(prefix="cv-play-transfer-probe-") as directory:
        scratch=Path(directory)
        stored,policies,frames=rebuild(root,ident,scratch/"reconstruct")
        # No reserved target instance or variation may be constructed before
        # every source experiment game and stage has reconstructed.
        source_policy=policies[source][-1]
        spec=dict(stored["scope"],seeds={"holdout":list(SEEDS)})
        dev_frames={r["initial_frame"] for stage in stored["games"][source]["stages"]
                    for r in stage["development"]["results"]["random"]}
        for game in (source,target):
            results={}
            initial=None
            for variant in VARIANTS:
                factory,goal=GAMES[game]
                report=_evaluate(source,source_policy,spec,"holdout",scratch/f"{game}-{variant}",
                                 factory_goal=(variant_factory(factory,variant),goal),trace_actions=True)
                rows=report["results"]["random"]
                initial_frames=[r["initial_frame"] for r in rows]
                if initial is None:
                    initial=initial_frames
                    baseline=rows
                else:
                    # Same actions and native outcome, only renderer changes.
                    fields=("seed","reward","terminal","steps","unknown_rewards","http_requests",
                            "native_action_trace_sha256")
                    if [tuple(r[k] for k in fields) for r in rows]!=[tuple(r[k] for k in fields) for r in baseline]:
                        raise ValueError("Visual variation altered random control native outcomes")
                results[variant]=dict(report,
                    source_training_initial_overlap=len(frames[source]&set(initial_frames)),
                    source_development_initial_overlap=len(dev_frames&set(initial_frames)),
                    changed_initial_frames=sum(a!=b for a,b in zip(initial,initial_frames)))
            output[game]=results
    return dict(artifact=ident,source=source,target=target,capabilities=caps.describe(),
                source_stage=len(stored["scope"]["stages"]),seeds=list(SEEDS),
                evaluation_steps=spec["evaluation_steps"],results=output,
                target_training_actions=0,target_optimizer_steps=0,
                holdout_evaluated=True,promotion=False,qualification_claim=False,
                unseen_commercial_game_claim=False,cross_game_reward_aggregation=False)


def summary(report):
    return dict(source=report["source"],target=report["target"],source_stage=report["source_stage"],
                seeds=report["seeds"],evaluation_steps=report["evaluation_steps"],
                target_training_actions=0,target_optimizer_steps=0,promotion=False,
                qualification_claim=False,
                results={g:{v:dict(summary=r["summary"],
                    source_training_initial_overlap=r["source_training_initial_overlap"],
                    source_development_initial_overlap=r["source_development_initial_overlap"],
                    changed_initial_frames=r["changed_initial_frames"]) for v,r in variants.items()}
                    for g,variants in report["results"].items()})
