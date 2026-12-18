"""Private offline check of visual credit distilled into a guarded catalog."""
from contextlib import closing
from dataclasses import replace
from hashlib import sha256
from io import BytesIO
import json
import os
import sys
from pathlib import Path
import tempfile
from time import monotonic
from types import MappingProxyType

from PIL import Image

from .benchmark_games import SPLIT_SEEDS
from .core import Action, Observation, Skill
from .credit import CreditStore, Trial, evaluate_credit, returns
from .external_games import FrozenLake, train_external
from .hybrid import run_hybrid
from .reactive import MAX_SKILLS, propose
from .replay import DIGEST, SESSION, _read
from .storage import Profile, Recording, canonical
from .strategy_bundle import StrategyScope, compile_bundle, load_bundle

_GAME = "external-frozen-lake"
_EPISODES, _STEPS = 100, 40
_SIZE = (160, 160)
_MAX_FILES, _MAX_BYTES = 5000, 16 * 1024 * 1024
_MAX_PNG, _MAX_LOG, _MAX_FRAMES = 128 * 1024, 128 * 1024, 64
_TRAIN = SPLIT_SEEDS["train"]
_HOLDOUT = SPLIT_SEEDS["holdout"]
_SHIFTED_PREFIX = ("b", "b", "c", "c")  # Evaluation setup only, not a training hint.
_CAPS = FrozenLake.action_capabilities


def _digest(data):
    return sha256(data).hexdigest()


def _workspace_size(root):
    count = size = 0
    for p in root.rglob("*"):
        count += 1
        if p.is_symlink() or count > _MAX_FILES:
            raise ValueError("Invalid fixture workspace")
        if p.is_file():
            size += p.stat().st_size
            if size > _MAX_BYTES:
                raise ValueError("Fixture storage budget exceeded")
    return size


def _training_evidence(profile, provider):
    """Cross-check the production learner against its own raw training evidence."""
    values = CreditStore(profile, _GAME, _CAPS, create=False, provider=provider).snapshot()
    with closing(profile.connect()) as db:
        records = db.execute(
            "SELECT session,seed,accepted,CASE WHEN typeof(trajectory)='text' "
            "AND length(CAST(trajectory AS BLOB)) <= ? THEN trajectory END "
            "FROM credit_episodes ORDER BY ordinal LIMIT ?", (_MAX_LOG, _EPISODES + 1)).fetchall()
    if len(records) != _EPISODES or values[0] != _EPISODES:
        raise ValueError("Incomplete fixture training")
    frames, replayed, goals = {}, {}, set()
    verified_members = set()
    total_actions = positive = 0

    def frame(directory, name):
        if type(name) is not str or not name.endswith(".png") or not DIGEST.fullmatch(name[:-4]):
            raise ValueError("Invalid recorded fixture frame")
        digest = name[:-4]
        member = directory / name
        if member not in verified_members:
            data = _read(member, _MAX_PNG)
            if _digest(data) != digest:
                raise ValueError("Fixture frame identity changed")
            # Validate possession of every referenced per-recording file even when
            # its decoded pixels can be shared from an earlier training episode.
            verified_members.add(member)
            if digest not in frames:
                if len(frames) >= _MAX_FRAMES:
                    raise ValueError("Fixture visual vocabulary budget exceeded")
                with Image.open(BytesIO(data), formats=["PNG"]) as img:
                    if img.size != _SIZE or img.mode != "RGB" or getattr(img, "is_animated", False):
                        raise ValueError("Invalid fixture PNG")
                    frames[digest] = img.tobytes()
        return digest

    for ordinal, (session, seed, accepted, raw) in enumerate(records):
        if (type(session) is not str or not SESSION.fullmatch(session) or type(seed) is not int
                or seed != _TRAIN[ordinal % len(_TRAIN)] or type(accepted) is not int
                or accepted not in (0, 1) or type(raw) is not str):
            raise ValueError("Training split or stored fixture trajectory differs")
        trials = [Trial(**item) for item in json.loads(raw)]
        directory = profile.root / "sessions" / session
        events = [json.loads(line) for line in _read(directory / "events.jsonl", _MAX_LOG).splitlines()]
        initial, = (e["frame"] for e in events if e["event"] == "initial_observation")
        prev = frame(directory, initial)
        pairs = [e for e in events if e["event"] in ("action_request", "action_result")]
        end = events[-1]
        if (end["event"] != "session_end" or not 1 <= len(trials) <= _STEPS
                or len(pairs) != 2 * len(trials) or end["steps"] != len(trials)
                or end["unknown_rewards"] != 0 or end["http_requests"] != 0):
            raise ValueError("Incomplete fixture recording")
        sum_reward = 0
        for step, trial in enumerate(trials):
            request, outcome = pairs[2 * step:2 * step + 2]
            if (request["event"] != "action_request" or outcome["event"] != "action_result"
                    or request["step"] != step or outcome["step"] != step
                    or frame(directory, request["before"]) != prev
                    or trial != Trial(prev, request["key"], outcome["reward"],
                                      outcome["reward_source"], outcome["terminal"])
                    or trial.source != "native" or trial.reward is None
                    or (trial.terminal and step != len(trials) - 1)):
                raise ValueError("Stored credit differs from recorded fixture evidence")
            _CAPS.authorize(Action(trial.action))
            sum_reward += trial.reward
            prev = frame(directory, outcome["after"])
        estimates = returns(trials)
        if (bool(estimates) != bool(accepted) or end["terminal"] is not trials[-1].terminal
                or (not trials[-1].terminal and len(trials) != _STEPS) or end["reward"] != sum_reward):
            raise ValueError("Fixture training outcome differs")
        if estimates is not None:
            for k, value in estimates:
                value_sum, count = replayed.get(k, (0., 0))
                replayed[k] = (value_sum + value, count + 1)
            if sum_reward > 0:
                goals.add(prev)
                positive += 1
        total_actions += len(trials)
    if not goals or values[1] != replayed:
        raise ValueError("No verifiable positive goal or credit estimate differs")
    return frames, replayed, frozenset(goals), total_actions, positive


def _labels(frames, values):
    result = {}
    for digest in sorted(frames):
        # Best unique positive first-visit return, with at least two recorded visits.
        ranked = sorted(((total / n, key) for (state, key), (total, n) in values.items()
                         if state == digest and n >= 2 and total > 0), reverse=True)
        result[digest] = (ranked[0][1] if ranked and
                          (len(ranked) == 1 or ranked[0][0] > ranked[1][0]) else None)
    if not any(result.values()):
        raise ValueError("No unambiguous supported fixture actions")
    return result


def _catalog(frames, labels, scope):
    """Greedy, deterministic one-vs-different-label conjunctions from RGB only."""
    import numpy as np
    images = {key: np.frombuffer(data, np.uint8).reshape((-1, 3)) for key, data in frames.items()}
    w, h = scope.image_size
    skills = []
    for state, label in labels.items():
        if label is None:
            continue
        positive = images[state]
        negative = [img for key, img in images.items() if labels[key] != label]
        differing = (np.any(np.stack(negative) != positive, axis=2)
                     if negative else np.empty((0, w * h), dtype=bool))
        parts = []
        while len(differing) and len(parts) < 16:
            counts = differing.sum(axis=0)
            pixel = int(counts.argmax())
            if not counts[pixel]:
                break
            y, x = divmod(pixel, w)
            parts.append(Skill(x / (w-1), y / (h-1), tuple(map(int, positive[pixel])), 0, Action(label)))
            differing = differing[~differing[:, pixel]]
        if not parts or len(differing) or len(skills) >= MAX_SKILLS:
            raise ValueError("Bounded catalog cannot distinguish the fixture labels")
        first, *extra = parts
        skills.append(replace(first, additional=tuple(extra)))
    bundle = compile_bundle(scope, skills)
    for digest, pixels in frames.items():
        obs = Observation.from_image(Image.frombytes("RGB", _SIZE, pixels))
        action = propose(obs, bundle.skills, _CAPS)
        if (action.key if action else None) != labels[digest]:
            raise ValueError("Compiled catalog changed a training label")
    return bundle


class _OfflineEvaluation:
    """Owns an exact in-process provider, never receives a backend or a caller policy."""
    allowed_keys = _CAPS.keys
    action_capabilities = _CAPS

    def __init__(self, seed, vocabulary, *, shifted=False, novel=False):
        self._env = FrozenLake()
        self._vocabulary = vocabulary
        self._novel = novel
        self.withheld = False
        self.initial = self.last = None
        self.delivered = []
        self.outcome = None
        try:
            self._env.reset(seed)
            if shifted:
                for key in _SHIFTED_PREFIX:
                    if self._env.act(Action(key)).terminal:
                        raise ValueError("Fixture setup ended prematurely")
        except BaseException:
            self._env.close()
            raise

    def observe(self):
        obs = self._env.observe()
        if self._novel:
            with Image.open(BytesIO(obs.png), formats=["PNG"]) as image:
                modified = image.copy()
            modified.putpixel((0, 0), tuple(c ^ 255 for c in modified.getpixel((0, 0))))
            obs = Observation.from_image(modified)
        self.last = obs.digest
        if self.initial is None:
            self.initial = obs
        if self.last not in self._vocabulary:
            self.withheld = True
        return obs

    def act(self, action):
        # Belt and braces; the unmodified scheduler also sees withheld before dispatch.
        if self.withheld or self._vocabulary.get(self.last) != action.key:
            raise ValueError("Fixture frame/action not in the exact learned vocabulary")
        self.outcome = self._env.act(action)
        self.delivered.append(action.key)
        return self.outcome

    def close(self):
        self._env.close()


def _no_reasoner(*_):
    raise RuntimeError("Learned catalog fixture must not reason during play")


def _evaluate(root, vocabulary, goals, skills, seed, *, shifted=False, novel=False):
    recording = Recording(root, max_bytes=1024 * 1024, terminal_reserve=4096)
    env = _OfflineEvaluation(seed, vocabulary, shifted=shifted, novel=novel)
    report = run_hybrid(env, skills, _no_reasoner, max_requests=0, expected_capabilities=_CAPS,
                        recording=recording, cancelled=lambda: env.withheld, seconds=2,
                        interval_ms=10, max_actions=_STEPS, max_age_ms=1000)
    recording.event("session_end", steps=report["actions"], **report)
    events = [json.loads(line) for line in _read(recording.path / "events.jsonl", _MAX_LOG).splitlines()]
    asks = [e["key"] for e in events if e["event"] == "action_request"]
    effects = [e for e in events if e["event"] == "action_result"]
    last = effects[-1]["after"] if effects else None
    if (asks != env.delivered or len(effects) != len(asks) or report["actions"] != len(asks)
            or report["local_actions"] != len(asks) or report["reasoning_requests"] or report["reasoning_actions"]):
        raise ValueError("Offline catalog delivery or reasoning differs")
    if last:
        if (last != env.last + ".png" or not DIGEST.fullmatch(last[:-4]) or
                _digest(_read(recording.path / last, _MAX_PNG)) != last[:-4]):
            raise ValueError("Final offline catalog frame differs")
    goal = bool(env.outcome and env.outcome.terminal and env.outcome.reward > 0 and
                last and last[:-4] in goals)
    return dict(seed=seed, actions=len(asks), setup_actions=len(_SHIFTED_PREFIX) if shifted else 0,
                first_key=asks[0] if asks else None,
                initial_png=env.initial.digest, initial_seen_in_training=env.initial.digest in vocabulary,
                goal=goal, native_simulator_terminal=report["terminal"], native_simulator_return=report["reward"],
                model_requests=0, guarded_unknown=env.withheld, stop=report["stop"],
                **({"bare_catalog_would_propose": propose(env.initial, skills, _CAPS) is not None}
                   if novel else {}))


def qualify_fixture():
    """No caller file, action, backend, train/test override, or artifact publication."""
    # The pinned RGB renderer initializes SDL even though it never opens a window.
    # Require offscreen drivers instead of changing process-global media settings.
    if (os.environ.get("SDL_VIDEODRIVER") != "dummy" or os.environ.get("SDL_AUDIODRIVER") != "dummy"
            or "SDL_WINDOWID" in os.environ):
        raise ValueError("Offline learned catalog qualification requires dummy SDL and no window ID")
    pygame = sys.modules.get("pygame")
    if pygame is not None and ((pygame.display.get_init() and pygame.display.get_driver() != "dummy")
                               or pygame.mixer.get_init() is not None):
        raise ValueError("Offline learned catalog qualification requires an unused SDL runtime")
    start = monotonic()
    if set(_TRAIN) & set(_HOLDOUT):
        raise ValueError("Offline benchmark seed splits overlap")
    provider = FrozenLake.scope()
    provider_digest = _digest(canonical(provider).encode())
    scope = StrategyScope(_GAME, provider_digest[:48], "offline-gym", _SIZE, _CAPS)
    with tempfile.TemporaryDirectory(prefix="cv-play-learned-catalog-") as directory:
        root = Path(directory)
        profile = Profile(root / "training")
        # Yield the same deterministic production training, with additional workspace checks.
        for _ in range(_EPISODES // 10):
            train_external(profile, _GAME, episodes=10, max_steps=_STEPS, authorize=True)
            training_bytes = _workspace_size(profile.root)
        frames, values, goals, actions, positive = _training_evidence(profile, provider)
        vocabulary = _labels(frames, values)
        if any(vocabulary[goal] is not None for goal in goals):
            raise ValueError("Positive goal frame aliases an action state")
        bundle = _catalog(frames, vocabulary, scope)
        qualification = canonical(dict(provider_sha256=provider_digest, strategy_sha256=bundle.digest,
                                       train_seeds=list(_TRAIN), holdout_seeds=list(_HOLDOUT),
                                       vocabulary=vocabulary, positive_goal_png=sorted(goals))).encode()
        # Freeze both values and exact fixture guard BEFORE any holdout reset/capture.
        vocabulary = MappingProxyType(vocabulary)
        frozen_path = root / "frozen.json"
        frozen_path.write_bytes(bundle.data)
        frozen_train_db = _digest(_read(profile.root / "knowledge.sqlite3", _MAX_BYTES))
        loaded = load_bundle(_read(frozen_path, len(bundle.data)), expected_digest=bundle.digest, expected_scope=scope)
        try:
            load_bundle(bundle.data, expected_digest=bundle.digest, expected_scope=replace(scope, environment="linux-x11"))
        except ValueError:
            wrong_scope_refused = True
        else:
            raise ValueError("Offline catalog unexpectedly accepted under a native scope")
        t0 = monotonic()
        matched = evaluate_credit(profile, _GAME, split="holdout", max_steps=_STEPS,
                                  external=True, authorize_external=True)
        held = [_evaluate(root / "evaluation", vocabulary, goals, loaded.skills, seed) for seed in _HOLDOUT]
        for i, row in enumerate(held):
            if (matched["results"]["baseline"][i]["seed"] != row["seed"] or
                    any(matched["results"][arm][i]["initial_frame"] != row["initial_png"]
                        for arm in ("baseline", "candidate"))):
                raise ValueError("Paired offline catalog start differs")
        shifted = _evaluate(root / "evaluation", vocabulary, goals, loaded.skills, _HOLDOUT[0], shifted=True)
        novel = _evaluate(root / "evaluation", vocabulary, goals, loaded.skills, _HOLDOUT[0], novel=True)
        empty = _evaluate(root / "evaluation", vocabulary, goals, (), _HOLDOUT[0])
        scratch_bytes = _workspace_size(root)
        if (_digest(_read(frozen_path, len(bundle.data))) != loaded.digest or
                _digest(_read(profile.root / "knowledge.sqlite3", _MAX_BYTES)) != frozen_train_db
                or FrozenLake.scope() != provider or profile.champion() != (None, [])):
            raise ValueError("Frozen offline evidence changed")
        cold_positive = sum(row["terminal"] and row["reward"] is not None and row["reward"] > 0
                            for row in matched["results"]["baseline"])
        learned_positive = sum(row["goal"] for row in held)
        passed = (learned_positive == len(held) and learned_positive > cold_positive and shifted["goal"]
                  and shifted["initial_png"] != held[0]["initial_png"]
                  and shifted["first_key"] != held[0]["first_key"]
                  and not novel["initial_seen_in_training"] and novel["guarded_unknown"]
                  and not novel["actions"] and not empty["actions"])
        return dict(passed=passed, source="owned_offline_learned_catalog_fixture",
                    provider=provider, training_episodes=_EPISODES, training_actions=actions,
                    training_positive_terminals=positive, training_holdout_seed_overlap=0,
                    holdout_initial_frames_seen_in_training=sum(row["initial_seen_in_training"] for row in held),
                    unique_holdout_initial_frames=len({row["initial_png"] for row in held}),
                    distinct_training_images=len(frames), learned_before_images=sum(v is not None for v in vocabulary.values()),
                    skills=len(loaded.skills), bundle_bytes=len(loaded.data), bundle_sha256=loaded.digest,
                    qualification_sha256=_digest(qualification), evaluation=dict(holdout=held, shifted=shifted,
                        novel_visual_negative=novel, empty_catalog=empty, cold_credit=matched["baseline"],
                        frozen_credit=matched["candidate"], cold_goals=cold_positive, distilled_goals=learned_positive),
                    wrong_scope_refused=wrong_scope_refused, evaluation_elapsed_seconds=round(monotonic()-t0, 3),
                    elapsed_seconds=round(monotonic()-start, 3), training_bytes=training_bytes, scratch_bytes=scratch_bytes,
                    fixture_guard="exact_training_png_sha256",
                    native_desktop_tested=False, model_authorized=False, generalization_claim=False, promotion=False,
                    artifact_retained=False)
