"""Bounded supervised gameplay; network reasoning requires separate authorization."""
import base64
from io import BytesIO
import re
import time

from PIL import Image

from .app_profiles import parse_caps,GOALS
from . import app_discovery
from .core import Skill
from .hybrid import run_hybrid
from .knowledge_library import environments
from .native_hybrid import run_native_hybrid,supported
from .reactive import freeze
from .storage import Recording
from .windows import list_windows,window_identity
from .live_revalidation import MAX_REQUEST_TIMEOUT
from .native_backend import NATIVE_ENVIRONMENTS,get_native_backend
from .live_diagnostics import context,record_failure

FOCUS_DELAY=5
MAX_PREVIEW_BYTES=128*1024
MAX_WINDOWS=100


def _window(raw):
    if (type(raw) is not dict or set(raw)!={"hwnd","tid","pid"} or
            type(raw["hwnd"]) is not str or re.fullmatch(r"[1-9][0-9]{0,19}",raw["hwnd"]) is None or
            int(raw["hwnd"])>2**64-1 or
            any(type(raw[k]) is not int or not 1<=raw[k]<=2**32-1 for k in ("tid","pid"))):
        raise ValueError("Invalid authorized window")
    return int(raw["hwnd"]),(raw["tid"],raw["pid"])


def _linux_window(raw):
    # Process start ticks cross JSON/JavaScript as decimal strings, never floats.
    if (type(raw) is not dict or set(raw)!={"xid","pid","process_start_ticks"} or
            any(type(raw[k]) is not str or re.fullmatch(r"[1-9][0-9]{0,19}",raw[k]) is None
                for k in ("xid","process_start_ticks")) or int(raw["xid"])>2**32-1):
        raise ValueError("Invalid authorized window")
    target=int(raw["xid"])
    identity=(raw["pid"],int(raw["process_start_ticks"]))
    if not get_native_backend("linux-x11").valid_identity(identity):
        raise ValueError("Invalid authorized window")
    return target,identity


def catalog_report(mode,report):
    if mode=="play" and report.get("actions")==0 and report.get("stop")=="deadline":
        report["diagnostic"]="No catalog action was dispatched. Check that the visible game state matches a reviewed skill and remains fresh."
    if mode=="model" and report.get("stop")=="model abstained":
        report["diagnostic"]="Model abstained; the visible goal may be reached or the next action uncertain. Gameplay entry is not independently verified."
    if mode=="model" and report.get("actions")==0 and report.get("stop") in ("deadline","reasoning budget","insufficient time for model request"):
        report["diagnostic"]="No model or catalog action was dispatched. Check model response status, request budget, remaining session time and frame freshness."
    return report


class Preview:
    """A throttled, derived JPEG for human inspection only."""
    def __init__(self,progress,model=None):
        self.progress=progress
        self.model=model
        self.execution={}
        self.capture=None
        self.last=float("-inf")
        self.sequence=0

    def status(self,**values):
        self.execution=values

    def capture_status(self,diagnostics):
        self.capture=diagnostics

    def __call__(self,obs,actions):
        now=time.monotonic()
        if now-self.last<.25 or not 0<=now-obs.captured_at<=1:
            return
        self.last=now
        with Image.open(BytesIO(obs.png)) as frame:
            frame=frame.convert("RGB")
            frame.thumbnail((480,360))
            buffer=BytesIO()
            frame.save(buffer,format="JPEG",quality=65)
        data=buffer.getvalue()
        if len(data)>MAX_PREVIEW_BYTES:
            return
        self.sequence+=1
        self.progress(stage="observing",sequence=self.sequence,actions=actions,
                      capture_age_ms=round((time.monotonic()-obs.captured_at)*1000,1),
                      preview_jpeg=base64.b64encode(data).decode("ascii"),
                      execution=self.execution,capture=self.capture,
                      **({"reasoning":{"http_requests":self.model.calls,"budget":self.model.max_calls,
                                        "decisions":self.model.decisions}} if self.model is not None else {}))


class LiveDashboard:
    def __init__(self,profiles,jobs,enabled=False,*,recording_quota_mib=0,min_free_mib=256):
        if type(enabled) is not bool:
            raise ValueError("Invalid native enable flag")
        self.profiles=profiles
        self.jobs=jobs
        self.enabled=enabled
        from .live_storage_admission import LiveRecordingAdmission
        self.storage_admission=LiveRecordingAdmission(profiles.root,quota_mib=recording_quota_mib,min_free_mib=min_free_mib)

    def native_enabled(self):
        # Legacy Windows-only capability flag retained for old clients.
        return self.enabled and supported()

    def native_backends(self):
        return {name:(self.native_enabled() if name=="windows" else
                      self.enabled and get_native_backend(name).supported())
                for name in NATIVE_ENVIRONMENTS}

    def targets(self,environment):
        if environment=="windows":
            return self.windows()
        if environment not in NATIVE_ENVIRONMENTS or not self.native_backends().get(environment):
            raise ValueError("Selected native backend is unavailable")
        if self.jobs.active is not None:
            raise ValueError("List windows before starting a session")
        backend=get_native_backend(environment)
        rows=[]
        for target,title in backend.list_targets()[:MAX_WINDOWS]:
            try:
                pid,ticks=backend.identity(target)
            except RuntimeError:
                continue
            rows.append(dict(xid=str(target),title=title[:250],pid=pid,process_start_ticks=str(ticks)))
        return rows

    def windows(self):
        if not self.native_enabled():
            raise ValueError("Native Windows supervision is not enabled")
        if self.jobs.active is not None:
            raise ValueError("List windows before starting a session")
        rows=[]
        for hwnd,title in list_windows()[:MAX_WINDOWS]:
            try:
                tid,pid=window_identity(hwnd)
            except RuntimeError:
                continue
            rows.append(dict(hwnd=str(hwnd),title=title[:250],tid=tid,pid=pid))
        return rows

    def start(self,body):
        required={"profile","mode","seconds","window","authorize","catalog"}
        model_fields={"authorize_model","max_requests","model_target"}
        learn_fields={"episodes","actions","authorize_learning"}
        evaluation_fields={"episodes","steps","authorize_evaluation"}
        if type(body) is not dict:
            raise ValueError("Invalid supervised session")
        options=body.get("exploration_options")
        fields=set(body)-{"turn_region","exploration_options","model_intent","reasoning_options","learning_variant","capture_region","remember_controls","discovery_checkpoint"}
        if fields not in (required,required|{"episodes","actions"},required|model_fields,required|learn_fields,required|evaluation_fields):
            raise ValueError("Invalid supervised session")
        mode=body["mode"]
        continuous=mode=="continuous"
        learning=mode=="learn"
        evaluating=mode=="evaluate"
        variant=body.get("learning_variant","relative-v1")
        if ("learning_variant" in body and not (learning or evaluating)) or type(variant) is not str or variant not in ("relative-v1","mixed-v2"):
            raise ValueError("Invalid live learning variant")
        if learning!=(fields==required|learn_fields) or evaluating!=(fields==required|evaluation_fields):
            raise ValueError("Invalid live learning fields")
        if learning and body["authorize_learning"] is not True:
            raise ValueError("Explicit offline learning authorization required")
        if evaluating and body["authorize_evaluation"] is not True:
            raise ValueError("Explicit frozen holdout authorization required")
        if (learning or evaluating) and body.get("catalog")!=[]:
            raise ValueError("Learning and holdout do not accept playable catalogs")
        assisted=mode=="model"
        intent=body.get("model_intent","play")
        if ("model_intent" in body and not assisted) or type(intent) is not str or intent not in ("play","menu","turns"):
            raise ValueError("Invalid live model intent")
        reasoning_options=body.get("reasoning_options")
        timeout=8
        revalidation="exact"
        if "reasoning_options" in body:
            if (not assisted or type(reasoning_options) is not dict or set(reasoning_options)!={"timeout","revalidation"} or
                    type(reasoning_options["timeout"]) is not int or not 5<=reasoning_options["timeout"]<=MAX_REQUEST_TIMEOUT or
                    reasoning_options["revalidation"] not in (
                        ("guarded_turn",) if intent=="turns" else
                        ("exact","guarded_menu_edges","guarded_menu_dialog") if intent=="menu" else ("exact",))):
                raise ValueError("Invalid live reasoning options")
            timeout=reasoning_options["timeout"]
            revalidation=reasoning_options["revalidation"]
        turns = intent == "turns"
        if turns:
            from .live_revalidation import turn_bounds
            turn_region = turn_bounds(body.get("turn_region"))
            if (body.get("catalog") != [] or "capture_region" in body or revalidation != "guarded_turn"
                    or type(body.get("max_requests")) is not int or not 1 <= body["max_requests"] <= 3):
                raise ValueError("Invalid turn control scope")
        elif "turn_region" in body:
            raise ValueError("Invalid turn control scope")
        if intent=="menu" and body.get("catalog")!=[]:
            raise ValueError("Menu navigation uses model proposals, not a catalog")
        if assisted!=(fields==required|model_fields):
            raise ValueError("Invalid model-assisted session fields")
        if assisted and (body["authorize_model"] is not True or type(body["max_requests"]) is not int
                         or not 1<=body["max_requests"]<=16):
            raise ValueError("Explicit screenshot/model authorization and a request budget of 1–16 required")
        if continuous!=(fields==required|{"episodes","actions"}):
            raise ValueError("Invalid continuous session fields")
        seconds=body["seconds"]
        if (type(mode) is not str or mode not in ("preview","play","explore","continuous","model","learn","evaluate") or
                type(seconds) is not int or not 1<=seconds<=(120 if continuous or learning else 90 if intent in ("menu","turns") else 30) or
                type(body["authorize"]) is not bool or not body["authorize"] or
                type(body["catalog"]) is not list or len(body["catalog"])>32):
            raise ValueError("Explicit supervised session authorization and limits required")
        if reasoning_options is not None and seconds<timeout+3:
            raise ValueError("Session duration is too short for the selected model wait budget")
        if evaluating and (seconds!=10 or type(body["episodes"]) is not int or not 1<=body["episodes"]<=8 or
                type(body["steps"]) is not int or not 1<=body["steps"]<=32):
            raise ValueError("Invalid live holdout budget")
        if continuous or learning:
            from .continuous_play import validate_limits
            validate_limits(seconds,body["episodes"],body["actions"])
        # Admission is checked under the same lock as reservation and
        # start: an idle queue with full history cannot spend checkpoint budget.
        with self.jobs.idle(admit_job=True):
            info,profile=self.profiles.open(body["profile"])
            caps=parse_caps({key:info["capabilities"][key] for key in ("keys","extended","buttons")})
            left_click="click" in caps.extended and "left" in caps.buttons
            if intent=="menu" and not (caps.keys or left_click):
                raise ValueError("Menu navigation requires authorized keys or left click")
            if revalidation in ("guarded_menu_edges","guarded_menu_dialog") and not left_click:
                raise ValueError("Guarded menu revalidation requires authorized left click")
            environment=info["game"]
            native=environment in NATIVE_ENVIRONMENTS
            if turns and (not native or caps.keys or caps.extended != ("click",) or caps.buttons != ("left",)):
                raise ValueError("Invalid turn control scope")
            discovery=None
            if "discovery_checkpoint" in body:
                if not native or mode!="explore":
                    raise ValueError("Discovery checkpoints require native exploration")
                discovery=app_discovery.request(body["discovery_checkpoint"])
            remember_controls=body.get("remember_controls",False)
            if "remember_controls" in body and (not native or mode!="explore" or type(remember_controls) is not bool):
                raise ValueError("Persistent native control observations require adaptive exploration")
            from .capture_region import validate_region
            region=None
            if "capture_region" in body:
                if not native or mode not in ("preview","explore","model") or body["capture_region"] is None or body["catalog"]:
                    raise ValueError("Capture region requires native preview, exploration or model-only play")
                region=validate_region(body["capture_region"])
            if (learning or evaluating) and (native or not set(caps.extended)&{"click","drag"}):
                raise ValueError("Live learning requires a registered offline pointer game")
            if evaluating:
                from .live_learning import LearningLedger
                if not LearningLedger(profile,info["game"],caps,read_only=True,variant=variant).rows():
                    raise ValueError("No committed live learning evidence")
            if "exploration_options" in body and (not native or mode!="explore" or type(options) is not dict or
                    set(options)!={"stagnation_limit","settle_ms"} or type(options["stagnation_limit"]) is not int or
                    not 1<=options["stagnation_limit"]<=32 or type(options["settle_ms"]) is not int or not 0<=options["settle_ms"]<=1000):
                raise ValueError("Invalid adaptive exploration settings")
            if native:
                if continuous:
                    raise ValueError("Continuous reset is offline-only")
                if not self.native_backends().get(environment):
                    raise ValueError("Native Windows supervision is not enabled" if environment=="windows" else "Selected native backend is unavailable")
                hwnd,identity=(_window(body["window"]) if environment=="windows" else _linux_window(body["window"]))
                identify=window_identity if environment=="windows" else get_native_backend(environment).identity
                if identify(hwnd)!=identity:
                    raise ValueError("Authorized window identity changed")
            elif body["window"] is not None:
                raise ValueError("Offline sessions do not accept native windows")
            skills=()
            if mode in ("preview","explore","learn","evaluate"):
                if body["catalog"]:
                    raise ValueError("Preview/exploration does not accept a playable catalog")
                if mode=="explore" and native and (set(caps.extended)-{"hold"} or caps.buttons or not caps.keys or "f12" in caps.keys):
                    raise ValueError("Native exploration requires keys and optional authorized holds, without F12")
            elif intent not in ("menu","turns"):
                if body["catalog"]:
                    skills=freeze([Skill.parse(raw) for raw in body["catalog"]],caps)
                elif not continuous and region is None:
                    champion=profile.champion()[1]
                    if not champion and not assisted:
                        raise ValueError("No reviewed catalog or champion for this profile. Validate a catalog in Knowledge & replay, or select a different mode.")
                    skills=freeze(champion,caps) if champion else ()
                if not skills and not continuous and not assisted:
                    raise ValueError("Play requires an explicitly supplied catalog or existing champion")
            episodes=body["episodes"] if continuous or learning or evaluating else 1
            self.storage_admission.check(profile.root,mode,episodes)
            model=None
            if assisted:
                model=self.profiles.authorized_model(body["profile"],body["model_target"],body["max_requests"],request_timeout=timeout)

            def check_storage():
                try:
                    return self.storage_admission.check(profile.root,mode,episodes)
                except ValueError as exc:
                    exc._cvplay_live_progress=dict(stage="recording_admission",actions=0,recording_complete=False,
                                                   native_delivery_verified=False)
                    raise

            def task(stop,progress):
                if stop.is_set():
                    return dict(stop="cancelled before capture",actions=0)
                admission=check_storage()
                progress(stage="recording-admission",storage_admission=admission,actions=0)
                preview=Preview(progress,model)
                extra={"status":preview.status}
                max_requests=body["max_requests"] if assisted else 0
                if assisted:
                    extra.update(max_reasoning_age_ms=(timeout+4)*1000,reasoning_join_timeout=timeout+4,settle_ms=950 if turns else 150 if intent=="menu" else 0,
                                 model_history=True,fallback_after=2 if intent=="play" else 0,
                                 revalidation=revalidation,request_window_ms=(timeout+2)*1000 if reasoning_options is not None else 0)
                def decide(obs,history=None):
                    if model is None or model.calls>=model.max_calls:
                        return None
                    if intent=="menu":
                        return model.decide_menu(obs,caps,history or []).action
                    return (model.decide_action(obs,caps,history or [],GOALS[info["game"]]) if caps.extended else
                            model.decide(obs,caps.keys,history or [],GOALS[info["game"]])).action
                def remaining_admission(count):
                    return self.storage_admission.check_recordings(profile.root,count)
                if learning:
                    from .live_learning_run import run
                    current={"episode":1,"learning":None}
                    def learning_progress(**values):
                        current.update(episode=values["episode"],learning=values["learning"])
                        progress(learning_variant=variant,**values)
                    preview=Preview(lambda **values:progress(episode=current["episode"],learning=current["learning"],learning_variant=variant,**values))
                    return run(profile,info["game"],authorize=True,authorize_learning=True,seconds=seconds,
                               episodes=body["episodes"],actions=body["actions"],cancelled=stop.is_set,
                               preview=preview,progress=learning_progress,workflow="dashboard",admission=remaining_admission,variant=variant)
                if evaluating:
                    from .live_learning_evaluation import evaluate
                    return evaluate(profile,info["game"],authorize=True,episodes=body["episodes"],steps=body["steps"],
                                    cancelled=stop.is_set,progress=lambda **values:progress(learning_variant=variant,**values),workflow="dashboard",admission=remaining_admission,variant=variant)
                if continuous:
                    from .continuous_play import run
                    current={"episode":1}
                    def continuous_progress(**values):
                        current["episode"]=values["episode"]
                        progress(**values)
                    preview=Preview(lambda **values:progress(episode=current["episode"],**values))
                    return run(profile,info["game"],authorize=True,seconds=seconds,
                               episodes=body["episodes"],actions=body["actions"],
                               skills=skills,cancelled=stop.is_set,preview=preview,progress=continuous_progress,workflow="dashboard",admission=remaining_admission)
                if mode=="explore":
                    from .visual_exploration import VisualExplorer
                    if native:
                        settings=options or {"stagnation_limit":4,"settle_ms":150}
                        extra["local_policy"]=VisualExplorer(caps,adaptive=True,stagnation_limit=settings["stagnation_limit"])
                        extra["settle_ms"]=settings["settle_ms"]
                    else:
                        extra["local_policy"]=VisualExplorer(caps)
                if native:
                    progress(stage="focus-countdown",seconds=FOCUS_DELAY,actions=0)
                    if stop.wait(FOCUS_DELAY):
                        return dict(stop="cancelled before capture",actions=0,native_delivery_verified=False)
                    if identify(hwnd)!=identity:
                        raise ValueError("Authorized window identity changed")
                    check_storage()
                    if region is not None:
                        extra["capture_region"]=region
                    if turns:
                        extra["turn_region"]=turn_region
                    if remember_controls:
                        extra["remember_controls"]=True
                    try:
                        if environment!="windows":
                            extra["environment"]=environment
                        report=run_native_hybrid(profile,hwnd,caps,skills,goal=GOALS[environment],
                            authorize=True,seconds=seconds,max_requests=max_requests,max_actions=max_requests if turns else app_discovery.MAX_ACTIONS,
                            model=model,authorize_model=assisted,
                            preview_only=mode=="preview",stop_event=stop,preview=preview,
                            expected_identity=identity,workflow="dashboard",session_mode=mode,model_intent=intent,**extra)
                        if assisted:
                            report.update(model_intent=intent,model=model.model,reasoning_effort=model.reasoning_effort,
                                          reasoning_backend=model.reasoning_backend)
                        return catalog_report(mode,report)
                    except InterruptedError as exc:
                        diagnostic=getattr(exc,"_cvplay_session_failure",None)
                        # Only a requested/latched cooperative stop or an exact
                        # deadline refusal is an expected end. Do not mask an
                        # unexpected stale or I/O interruption as success.
                        if not stop.is_set() and not (diagnostic and (
                                diagnostic.get("dispatch_refusal") in ("deadline","cancelled") or
                                diagnostic.get("error_code")=="stopped")):
                            raise
                        if diagnostic is None:
                            diagnostic=dict(stop="interrupted",actions=None,recording_complete=False,
                                            native_delivery_verified=False,http_requests=model.calls if assisted else 0)
                        return diagnostic
                if stop.is_set():
                    return dict(stop="cancelled before capture",actions=0)
                env=environments()[info["game"]]()
                try:
                    env.reset(0)
                except BaseException:
                    env.close()
                    raise
                try:
                    recording=Recording(profile.root,terminal_reserve=8192)
                except BaseException:
                    env.close()
                    raise
                metadata=None
                handed_off=False
                try:
                    metadata=context(environment=info["game"],workflow="dashboard",mode=mode,network_authorized=assisted,model=model)
                    if assisted:
                        metadata["model_intent"]=intent
                        metadata["revalidation"]=revalidation
                        metadata["request_window_ms"]=extra["request_window_ms"]
                    recording.event("session_context",**metadata)
                    handed_off=True
                    from .models import OpenAIModel
                    report=run_hybrid(env,skills,decide,seconds=seconds,max_requests=max_requests,
                                      max_actions=32,max_age_ms=500,cancelled=stop.is_set,
                                      expected_capabilities=caps,preview=preview,recording=recording,
                                      stop_on_abstain=intent=="menu",live_model=model if isinstance(model,OpenAIModel) else None,
                                      session_mode=mode,**extra)
                    if assisted:
                        report.update(model_intent=intent,network_authorized=True,http_requests=model.calls,
                                      model=model.model,reasoning_effort=model.reasoning_effort,
                                      reasoning_backend=model.reasoning_backend)
                    report.update(schema_version=metadata["schema_version"],network_authorized=assisted,
                                  http_requests=model.calls if assisted else 0,native_delivery_verified=False,game_learning_verified=False)
                    if isinstance(model,OpenAIModel):
                        report["model_telemetry"]=model.telemetry()
                    recording.event("session_end",steps=report["actions"],**report)
                    return catalog_report(mode,dict(report,session=recording.id))
                except BaseException as exc:
                    if not handed_off:
                        try:
                            env.close()
                        except Exception as cleanup:
                            exc._cvplay_live_progress={"cleanup_errors":[{"stage":"environment_cleanup","error_type":type(cleanup).__name__}]}
                    record_failure(recording,exc,stage="offline_scheduler",context=metadata,model=model)
                    raise
            checkpoint=None
            if discovery is not None:
                # Validate/charge under the same queue-idle lock before the
                # worker can capture or dispatch any input.
                settings=options or {"stagnation_limit":4,"settle_ms":150}
                scope=app_discovery.scope(info["id"],environment,hwnd,identity,caps,region,settings,seconds)
                checkpoint=app_discovery.ExplorationCheckpoint(info["id"],profile,discovery,scope,seconds)
                task=checkpoint.wrap(task)
                reservation=checkpoint.snapshot
            finish={"finalize":checkpoint.finalize} if checkpoint is not None else {}
            row=self.jobs.start("native-"+mode if native else "offline-"+mode,task,**finish)
            if checkpoint is not None:
                row["discovery_checkpoint"]=reservation
            return row
