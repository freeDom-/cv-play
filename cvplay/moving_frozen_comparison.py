"""Compare two explicitly pinned scoped MovingPuzzle snapshots without promotion."""
from hashlib import sha256

from PIL import Image

from .core import Observation
from .frozen_mixed_play import (
    PLAY_MAX_ACTIONS, PLAY_MAX_AGE_MS, PLAY_SECONDS, IncompleteFrozenTrajectory,
    _play_validated_rows, _read_appearance,
)
from .moving import APPEARANCES, APPEARANCE_DOMAIN, IMAGE_SIZE
from .moving_appearance_scope import END_SEED, LOW_SEED
from .storage import canonical

# Fixed public evaluation starts, separate from the scoped training reservation
# and the earlier appearance demos. This does not establish unseen PNG content.
SEEDS = (731240200, 731240201, 731240202, 731240203)
ARMS = ("incumbent", "challenger")
_BUDGET_STOPS = ("deadline", "action budget", "tick budget")
_ABSTENTION_STOPS = ("no qualified mixed rule", "no bounded mixed proposal")


def _run(rows, pin, coverage, appearance, seed, goal_frame):
    if appearance not in coverage:
        return dict(outcome="uncovered", reason="appearance_not_qualified", actions=0)
    try:
        result = _play_validated_rows(rows, pin, seed, moving_appearance=appearance)
    except IncompleteFrozenTrajectory:
        # Do not invent a start, action count or outcome from an invalid trace.
        return dict(outcome="incomplete", reason="unverified_trajectory", actions=None)
    if (result["reasoning_requests"] or result["http_requests"] or result["promotion"]
            or result["learning"]["staged_trials"] or result["recording_retained"]):
        raise ValueError("Frozen comparison reported activity outside its offline scope")
    trace = result["trace"]
    final_frame = trace[-1]["after"] if trace else result["initial_frame"]
    if result["terminal"] and result["stop"] == "terminal" and trace and trace[-1]["terminal"] and (
            trace[-1]["reward"] == 1 and final_frame == goal_frame):
        outcome, reason = "goal", None
    elif (not result["terminal"] and result["stop"] in _ABSTENTION_STOPS
          and result["stop"] == result["learning"]["stop_reason"]):
        outcome, reason = "abstained", result["learning"]["abstention_code"]
    else:
        outcome = "incomplete"
        reason = ("unverified_terminal" if result["terminal"] else
                  "budget" if result["stop"] in _BUDGET_STOPS else "unverified_stop")
    return dict(outcome=outcome, reason=reason, actions=result["actions"], stop=result["stop"],
                initial_frame=result["initial_frame"], final_frame=final_frame,
                trajectory_sha256=sha256(canonical(trace).encode("utf-8")).hexdigest(),
                reward=result["reward"], terminal=result["terminal"],
                reasoning_requests=result["reasoning_requests"], http_requests=result["http_requests"])


def _classify(incumbent, challenger):
    old, new = incumbent["outcome"], challenger["outcome"]
    if "incomplete" in (old, new):
        return "incomplete"
    if old == new == "uncovered":
        return "both_uncovered"
    if new == "uncovered":
        return "lost_coverage"
    if old == "uncovered":
        return "new_coverage_goal" if new == "goal" else "new_coverage_unreached"
    if old == "goal":
        return "retained_goal" if new == "goal" else "same_coverage_regressed"
    return "same_coverage_goal_gain" if new == "goal" else "same_coverage_no_goal"


def compare(incumbent, incumbent_sha256, challenger, challenger_sha256, *, moving_domain, authorize=False):
    if authorize is not True:
        raise ValueError("Explicit offline frozen Play authorization required")
    if moving_domain != APPEARANCE_DOMAIN:
        raise ValueError("Select the explicit Moving appearance domain")
    if incumbent_sha256 == challenger_sha256:
        raise ValueError("Supply two distinct frozen Moving snapshot pins")
    if any(LOW_SEED <= seed < END_SEED for seed in SEEDS):
        raise ValueError("Comparison seed overlaps the Moving training reservation")

    # Both files are read, pinned and fully revalidated before the first run.
    # Subsequent executions use these validated values, never reopening the paths.
    old_rows, old_coverage = _read_appearance(incumbent, incumbent_sha256)
    new_rows, new_coverage = _read_appearance(challenger, challenger_sha256)
    frozen = dict(zip(ARMS, ((old_rows, incumbent_sha256, old_coverage),
                            (new_rows, challenger_sha256, new_coverage))))
    pairs = []
    for appearance in APPEARANCES:
        goal = Observation.from_image(Image.new("RGB", IMAGE_SIZE, APPEARANCES[appearance])).digest
        for index, seed in enumerate(SEEDS):
            order = ARMS if index % 2 == 0 else tuple(reversed(ARMS))
            arms = {arm: _run(*frozen[arm], appearance, seed, goal) for arm in order}
            starts = [arms[arm].get("initial_frame") for arm in ARMS]
            starts_match = None
            if all(start is not None for start in starts):
                if starts[0] != starts[1]:
                    raise ValueError("Frozen comparison paired initial frames differ")
                starts_match = True
            pairs.append(dict(appearance=appearance, seed=seed, initial_frames_match=starts_match,
                              classification=_classify(**arms), **arms))

    def cases(classification):
        return [{"appearance": row["appearance"], "seed": row["seed"]}
                for row in pairs if row["classification"] == classification]

    return dict(schema_version=1, game="moving", moving_domain=moving_domain, seeds=SEEDS,
                limits=dict(seconds=PLAY_SECONDS, max_actions=PLAY_MAX_ACTIONS, max_age_ms=PLAY_MAX_AGE_MS),
                policies={arm: dict(snapshot_sha256=pin, coverage=coverage)
                          for arm, (_, pin, coverage) in frozen.items()},
                new_coverage=sorted(set(new_coverage) - set(old_coverage)),
                lost_coverage=sorted(set(old_coverage) - set(new_coverage)),
                regressions=cases("same_coverage_regressed"), same_coverage_gains=cases("same_coverage_goal_gain"),
                new_coverage_goals=cases("new_coverage_goal"), incomplete=cases("incomplete"), pairs=pairs,
                reward_authority="trusted_offline_simulator", start_novelty_checked=False,
                native_desktop=False, network_authorized=False, recording_retained=False, promotion=False)
