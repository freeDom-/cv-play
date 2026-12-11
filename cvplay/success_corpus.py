"""Bounded native trajectory corpus for success-conversion experiments.

A positive episode is observed evidence, not proof that each action is optimal.
No environment execution, synthetic reward, or policy promotion is performed.
"""
from collections import Counter, defaultdict
from dataclasses import dataclass

from .experience_diagnostics import analyze, _rgb24, MAX_SESSIONS
from .replay import _episode, _caps, SESSION, MAX_TRANSITIONS, MAX_BYTES
from .semantic_memory import ReadOnlySource


@dataclass(frozen=True)
class Trajectory:
    rows: tuple
    identity: str

    @property
    def positive(self):
        return self.rows[-1].terminal and sum(t.reward for t in self.rows)>0


class Corpus:
    def __init__(self, episodes, caps):
        # Shared diagnostics validate native rewards, action capabilities,
        # continuity, episode boundaries, unique session IDs and total bounds.
        report=analyze(episodes,caps)
        distinct={}
        for rows,record in zip(episodes,report["episode_records"]):
            identity=record["trajectory_sha256"]
            distinct.setdefault(identity,Trajectory(tuple(rows),identity))
        self.trajectories=tuple(distinct.values())
        self.keys=caps.keys
        self.report=report

    @property
    def successes(self):
        return tuple(t for t in self.trajectories if t.positive)

    def labels(self, *, success_only=False):
        if type(success_only) is not bool:
            raise ValueError("Invalid corpus filter")
        # No fallback to failed trajectories disguised as demonstrations.
        return tuple(row for t in (self.successes if success_only else self.trajectories)
                     for row in t.rows)

    def summary(self):
        groups={kind:defaultdict(Counter) for kind in ("single","frames","actions","frames-actions")}
        cache={}
        for trajectory in self.successes:
            history=[]
            for row in trajectory.rows:
                if row.before not in cache:
                    cache[row.before]=_rgb24(row.before)
                frame=cache[row.before]
                previous=tuple(history[-2:])
                frames=tuple(f for f,_ in previous)+(frame,)
                frames=(frames[0],)*(3-len(frames))+frames
                actions=(None,)*(2-len(previous))+tuple(a for _,a in previous)
                keys={"single":(frame,),
                      "frames":frames,
                      "actions":(frame,actions),
                      "frames-actions":(frames,actions)}
                for kind,key in keys.items():
                    groups[kind][key][row.action]+=1
                history.append((frame,row.action))
        labels=self.labels(success_only=True)
        return dict(schema_version=1,recorded_episodes=self.report["episodes"],
                    recorded_transitions=self.report["transitions"],
                    logical_bytes=self.report["replay_logical_bytes"],
                    distinct_trajectories=len(self.trajectories),
                    distinct_positive_trajectories=len(self.successes),
                    distinct_transitions=len(self.labels()),
                    positive_labels=len(labels),
                    action_counts={key:sum(r.action==key for r in labels) for key in self.keys},
                    contexts={kind:dict(groups=len(values),
                        conflicting_action_groups=sum(len(c)>1 for c in values.values()),
                        majority_label_ceiling=(sum(max(c.values()) for c in values.values())/len(labels)
                                                if labels else None))
                        for kind,values in groups.items()},
                    trajectory_ids=[t.identity for t in self.trajectories],
                    success_ids=[t.identity for t in self.successes],
                    selection="none",promotion=False,action_authority=False)


def load(root,sessions):
    """Read only explicitly named verified training sessions in one profile."""
    if (type(sessions) not in (list,tuple) or not 1<=len(sessions)<=MAX_SESSIONS
            or any(type(s) is not str or not SESSION.fullmatch(s) for s in sessions)
            or len(set(sessions))!=len(sessions)):
        raise ValueError("Invalid corpus sessions")
    reader=ReadOnlySource(root)
    scope=None
    episodes=[]
    size=count=0
    for session in sessions:
        if (reader.root/"sessions"/session).is_symlink():
            raise ValueError("Corpus session must be local")
        current,rows,used=_episode(reader,session)
        if scope is not None and current!=scope:
            raise ValueError("Corpus source scope differs")
        scope=current
        size+=used
        count+=len(rows)
        if size>MAX_BYTES or count>MAX_TRANSITIONS:
            raise ValueError("Corpus budget exceeded")
        episodes.append(rows)
    return scope,Corpus(episodes,_caps(scope["capabilities"]))
