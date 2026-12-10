"""Read-only cross-game retrieval from explicit persistent native memory stores.

Visual descriptor equality and action-vocabulary compatibility are not
evidence of shared game mechanics. No proposals are executed or promoted.
"""
from collections import Counter, defaultdict
from pathlib import Path

from .core import Observation, Skill, matching_skills
from .knowledge_library import KnowledgeLibrary, _scope
from .replay import _action
from .semantic_memory import VisualMemory, describe, digest

MAX_STORES = 4
MAX_TRANSITIONS = 4096
MAX_BYTES = 8 * 1024 * 1024
MAX_RESULTS = 32
LEVELS = ("exact", "spatial", "relational")


def retrieve(png, target_game, stores, *, library=None, limit=16):
    """Retrieve candidates and source-local evidence, without target updates.

    Explicit paths are trusted local operator inputs, not model arguments.
    Identical trajectories are deduplicated within each source game; the
    first listed snapshot provides provenance for duplicates.
    """
    if (type(stores) not in (tuple, list) or not 1 <= len(stores) <= MAX_STORES
            or type(limit) is not int or not 1 <= limit <= MAX_RESULTS):
        raise ValueError("Invalid retrieval budget")
    paths = [Path(p) for p in stores]
    if len({p.resolve() for p in paths}) != len(paths):
        raise ValueError("Duplicate retrieval store")
    caps = _scope(target_game)
    observation = describe(png)
    keys = [observation[k] for k in LEVELS]
    grouped = defaultdict(list)
    sources, seen, used, size = [], set(), 0, 0
    for path in paths:
        scope, episodes, steps, nbytes = VisualMemory(path).snapshot()
        used += steps
        size += nbytes
        if used > MAX_TRANSITIONS or size > MAX_BYTES:
            raise ValueError("Combined retrieval capacity exceeded")
        game = scope["game"]
        snapshot = digest(dict(scope=scope, episodes=episodes))
        compatible = scope["capabilities"] == caps.describe()
        eligible = compatible and game != target_game
        sources.append(dict(game=game, snapshot_sha256=snapshot,
                            episodes=len(episodes), transitions=steps,
                            compatible=compatible, eligible=eligible))
        if not eligible:
            continue
        for ep in episodes:
            identity = digest(ep["transitions"])
            if (game, identity) in seen:
                continue
            seen.add((game, identity))
            for step, (before, key, after, reward, terminal) in enumerate(ep["transitions"]):
                matches = [i for i in range(len(LEVELS)) if before[i] == keys[i]]
                if not matches:
                    continue
                _action(key, caps)
                # Retain exactly one strongest match per transition.
                level = min(matches)
                grouped[(game, key)].append((level, identity, ep["session"],
                    step, before[0], after[level], reward, terminal, snapshot))
    candidates = []
    for (game, key), rows in grouped.items():
        level = min(r[0] for r in rows)
        strongest = [r for r in rows if r[0] == level]
        outcomes = Counter((r[6], r[7]) for r in strongest)
        trajectories = len({r[1] for r in strongest})
        ambiguous = len(outcomes) != 1
        successors = len({r[5] for r in strongest})
        # Never suggest a transferred action even if source evidence agrees.
        # This status describes evidence strength, not target applicability.
        status = ("conflicting-source-outcomes" if ambiguous else
                  "ambiguous-source-successors" if successors > 1 else
                  "insufficient-distinct-trajectories" if trajectories < 2 else
                  "approximate-match-only" if level else "consistent-source-evidence")
        candidates.append(dict(source_game=game, action=key, match=LEVELS[level],
            observations=len(strongest), all_matching_observations=len(rows),
            distinct_trajectories=trajectories,
            distinct_exact_inputs=len({r[4] for r in strongest}),
            distinct_successors=successors,
            outcome_counts=[dict(reward=r, terminal=t, count=n)
                            for (r,t),n in sorted(outcomes.items())[:16]],
            omitted_outcomes=max(0,len(outcomes)-16), status=status,
            provenance=[dict(trajectory_sha256=r[1], session=r[2], step=r[3],
                             snapshot_sha256=r[8]) for r in strongest[:16]],
            omitted_provenance=max(0,len(strongest)-16)))
    candidates.sort(key=lambda c:(LEVELS.index(c["match"]),
                    -c["distinct_trajectories"], -c["observations"],
                    c["source_game"], c["action"]))
    skills = []
    if library is not None:
        eligible_games = {s["game"] for s in sources if s["eligible"]}
        entries = [e for e in KnowledgeLibrary(library).entries()
                   if e["game"] in eligible_games
                   and e["capabilities"] == caps.describe()]
        parsed = [Skill.parse(e["skill"]) for e in entries]
        matched = matching_skills(Observation(png, 0.), parsed)
        skills = [dict(entry=e, evidence_link="not-established")
                  for e,s in zip(entries,parsed) if s in matched]
    return dict(schema_version=1, target_game=target_game,
                capabilities=caps.describe(), observation=observation,
                sources=sources, candidates=candidates[:limit],
                total_candidates=len(candidates), skills=skills[:limit],
                total_skills=len(skills), scanned_transitions=used,
                scanned_bytes=size, selection="none", abstained=True,
                native_authority=False, action_authority=False, promotion=False)
