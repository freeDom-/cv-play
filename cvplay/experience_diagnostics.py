"""Read-only native experience diagnostics; no invented state or reward.

A conflict is an observed difference, not proof of hidden state or causality.
History contexts contain only preceding observations and actions.
"""
from collections import Counter, defaultdict
from hashlib import sha256
from io import BytesIO

from PIL import Image

from .actions import ActionCapabilities
from .long_horizon import _sequence
from .replay import _episode, _action, _caps, SESSION, MAX_TRANSITIONS, MAX_BYTES
from .semantic_memory import ReadOnlySource, digest

MAX_SESSIONS = 128
MAX_EXAMPLES = 16
HISTORY = 2


def _rgb24(png):
    with Image.open(BytesIO(png)) as image:
        if (image.format != "PNG" or image.mode != "RGB"
                or not 1 <= image.width <= 1280 or not 1 <= image.height <= 960):
            raise ValueError("Invalid diagnostic RGB image")
        return sha256(image.resize((24, 24), Image.Resampling.BILINEAR).tobytes()).hexdigest()


def _group_summary(groups):
    reward_conflicts = successor_conflicts = 0
    repeated = cross_episode = 0
    examples = []
    for key, observations in sorted(groups.items()):
        rewards = {(r[0], r[1]) for r in observations}
        successors = {r[2] for r in observations}
        episodes = {r[3] for r in observations}
        repeated += len(observations) > 1
        cross_episode += len(episodes) > 1
        reward_conflicts += len(rewards) > 1
        successor_conflicts += len(successors) > 1
        if (len(rewards) > 1 or len(successors) > 1) and len(examples) < MAX_EXAMPLES:
            examples.append(dict(context_sha256=digest(key), action=key[-1],
                observations=len(observations), distinct_trajectories=len(episodes),
                reward_terminal_outcomes=len(rewards), successor_outcomes=len(successors)))
    return dict(state_action_groups=len(groups), repeated_groups=repeated,
                cross_trajectory_groups=cross_episode,
                reward_terminal_conflicts=reward_conflicts,
                successor_conflicts=successor_conflicts,examples=examples)


def analyze(episodes, caps):
    """Analyze verified single-game episodes in memory.

    Positive terminal means a native terminal and positive total episode
    return, matching existing qualification metrics. Repeated recordings
    are counted but separately identified by content (not session UUID).
    """
    if (type(episodes) not in (tuple,list) or not 1<=len(episodes)<=MAX_SESSIONS
            or not isinstance(caps,ActionCapabilities) or caps.extended or not caps.keys):
        raise ValueError("Invalid native diagnostic scope")
    exact, resized, history = defaultdict(list), defaultdict(list), defaultdict(list)
    unique_raw, unique_rgb, identities, sessions = set(), set(), set(), set()
    raw_by_rgb = defaultdict(set)
    action_counts, success_actions = Counter(), Counter()
    rewards = Counter()
    totals = []
    total = used = success_steps = positives = terminals = 0
    successes = set()
    cache = {}

    def identity(png):
        raw=sha256(png).hexdigest()
        if raw not in cache:
            cache[raw]=_rgb24(png)
        return raw,cache[raw]

    for episode in episodes:
        _sequence(episode)
        session=episode[0].session
        if episode[0].step!=0 or session in sessions:
            raise ValueError("Duplicate or incomplete diagnostic episode")
        sessions.add(session)
        total+=len(episode)
        used+=sum(len(t.before)+len(t.after)+len(t.action)+256 for t in episode)
        if total>MAX_TRANSITIONS or used>MAX_BYTES:
            raise ValueError("Native diagnostic budget exceeded")
        episode_id=digest([{k:v for k,v in t.describe().items() if k!="session"} for t in episode])
        identities.add(episode_id)
        value=sum(t.reward for t in episode)
        terminal=episode[-1].terminal
        success=terminal and value>0
        positives+=success
        terminals+=terminal
        if success:
            success_steps+=len(episode)
            successes.add(episode_id)
        totals.append(dict(session=session,trajectory_sha256=episode_id,steps=len(episode),
                           reward=value,terminal=terminal,positive_terminal=success,
                           nonzero_rewards=sum(t.reward!=0 for t in episode)))
        prefix=[]
        for t in episode:
            _action(t.action,caps)
            raw,rgb=identity(t.before)
            after_raw,after_rgb=identity(t.after)
            unique_raw.add(raw)
            unique_rgb.add(rgb)
            raw_by_rgb[rgb].add(raw)
            action_counts[t.action]+=1
            if success:
                success_actions[t.action]+=1
            rewards["positive" if t.reward>0 else "negative" if t.reward<0 else "zero"]+=1
            exact[(raw,t.action)].append((t.reward,t.terminal,after_raw,episode_id))
            resized[(rgb,t.action)].append((t.reward,t.terminal,after_rgb,episode_id))
            # Include only preceding (frame, action) pairs, not this outcome.
            context=tuple(prefix[-HISTORY:])
            history[(context,rgb,t.action)].append((t.reward,t.terminal,after_rgb,episode_id))
            prefix.append((rgb,t.action))
    return dict(schema_version=1,episodes=len(episodes),distinct_trajectories=len(identities),
                duplicate_trajectories=len(episodes)-len(identities),transitions=total,
                replay_logical_bytes=used,terminal_episodes=terminals,
                truncated_episodes=len(episodes)-terminals,positive_terminals=positives,
                distinct_positive_trajectories=len(successes),positive_episode_transitions=success_steps,
                reward_counts={k:rewards[k] for k in ("negative","zero","positive")},
                actions={k:action_counts[k] for k in caps.keys},
                positive_episode_actions={k:success_actions[k] for k in caps.keys},
                distinct_before_pngs=len(unique_raw),distinct_before_rgb24=len(unique_rgb),
                rgb24_alias_groups=sum(len(v)>1 for v in raw_by_rgb.values()),
                exact=_group_summary(exact),rgb24=_group_summary(resized),
                causal_history=_group_summary(history),history_length=HISTORY,
                episode_records=totals,selection="none",promotion=False,
                native_authority=False,action_authority=False)


def inspect(root,sessions):
    """Explicit completed native training recordings, checksum verified."""
    if (type(sessions) not in (list,tuple) or not 1<=len(sessions)<=MAX_SESSIONS
            or any(type(s) is not str or not SESSION.fullmatch(s) for s in sessions)
            or len(set(sessions))!=len(sessions)):
        raise ValueError("Invalid diagnostic sessions")
    reader=ReadOnlySource(root)
    scope=None
    rows=[]
    total=used=0
    for session in sessions:
        if (reader.root/"sessions"/session).is_symlink():
            raise ValueError("Diagnostic session must be local")
        current,batch,size=_episode(reader,session)
        if scope is not None and current!=scope:
            raise ValueError("Native diagnostic source scope differs")
        scope=current
        total+=len(batch)
        used+=size
        if total>MAX_TRANSITIONS or used>MAX_BYTES:
            raise ValueError("Native diagnostic budget exceeded")
        rows.append(batch)
    report=analyze(rows,_caps(scope["capabilities"]))
    return dict(report,scope=scope)
