"""Local-only HTTP application boundary; no remote input or arbitrary execution."""
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files as resource_files
from pathlib import Path
import hmac
import json
import re
import secrets
import socket
import threading
import time
import uuid

from . import __version__
from .discovery_checkpoints import CheckpointConflict
from .storage import canonical

# Expose only fixed, reviewed validation messages; never echo arbitrary input or provider bodies.
PUBLIC_VALIDATION_ERRORS=frozenset(["Invalid turn control scope","Invalid turn control bounds","Discovery checkpoints require native exploration","Invalid discovery checkpoint request","Discovery checkpoint budget exhausted","Discovery checkpoint is terminal","Discovery checkpoint mode or scope changed","Live Play recording quota would be exceeded; reduce episode count or review storage","Insufficient free space for Live Play recording budget and reserve","Cannot verify Live Play storage","No committed live learning evidence","Invalid live learning fields","Explicit offline learning authorization required","Explicit frozen holdout authorization required","Learning and holdout do not accept playable catalogs","Live learning requires a registered offline pointer game","Invalid live holdout budget","Menu navigation requires authorized keys or left click","Guarded menu revalidation requires authorized left click","Invalid live reasoning options","Session duration is too short for the selected model wait budget","Invalid live model intent","Menu navigation uses model proposals, not a catalog","Invalid adaptive exploration settings","Invalid native control observation scope","Invalid native control memory scope","Native control memory exceeds budget","Native control summary exceeds budget","Explicit synthetic model probe authorization required","Profile has a claimed job; recover or stop it before removal","Confirm the exact profile name before removal","Profile changed; refresh and try again","Cannot verify profile job state","Managed profile contains a symlink","No reviewed catalog or champion for this profile. Validate a catalog in Knowledge & replay, or select a different mode.","Play requires an explicitly supplied catalog or existing champion","Save model settings in Game library before starting model-assisted play","Explicit screenshot/model authorization and a request budget of 1–16 required","Invalid model-assisted session fields","Explicit model discovery authorization required","Invalid API endpoint","Invalid reasoning configuration","Thinking toggle supports off or high (enabled), not graded effort","Refusing to send credentials over non-local HTTP","Credentials must not be embedded in the endpoint","Credentials must not be embedded in the endpoint or model","Invalid model listing response","Model listing request failed","Model listing authorization failed; check the configured API key","Model listing endpoint not found; check the API base URL","Model settings changed; refresh the profile and authorize again","Invalid action scope","Action scope must not be empty","Invalid action capabilities","Invalid authorized window","Authorized window identity changed","Native Windows supervision is not enabled","Selected native backend is unavailable","Invalid skill fields","Invalid reactive skill count","Action outside environment allowlist","Action capability not authorized","At least one input capability is required"])

MAX_BODY=32768
MAX_RESPONSE=2*1024*1024
MAX_JOBS=64
ID=re.compile(r"[a-f0-9]{32}")


def unique_fields(pairs):
    result={}
    for key,value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON field")
        result[key]=value
    return result


class Busy(RuntimeError):
    pass


class JobQueue:
    """One trusted in-process worker; cooperative cancellation, no auto-restart.

    The registry is process-local; persistent learning state belongs to the
    underlying training stores, not to this execution status.
    """
    def __init__(self):
        self.lock=threading.RLock()
        self.jobs={}
        self.active=None
        self.closed=False

    def _check_admission(self):
        # The caller holds self.lock across validation and admission.
        if self.closed or self.active is not None:
            raise Busy("Another application job is active")
        if len(self.jobs)>=MAX_JOBS:
            raise Busy("Job history is full; restart service after saving results")

    def start(self,kind,fn,*,cancellable=True,finalize=None):
        with self.lock:
            self._check_admission()
            ident=uuid.uuid4().hex
            stop=threading.Event()
            row=dict(id=ident,kind=kind,state="running",created=time.time(),
                     progress={},result=None,error=None,cancel_requested=False,cancellable=cancellable)
            def progress(**values):
                # Validate before exposing data to another thread.
                if len(canonical(values).encode())>MAX_RESPONSE//4:
                    raise ValueError("Progress exceeds limit")
                with self.lock:
                    row["progress"]=json.loads(canonical(values))
            def execute():
                try:
                    value=fn(stop,progress)
                    if finalize is not None:
                        # Under the cancel/close lock, latch accepted stops
                        # and seal cancellation once the worker has finished
                        # its active work. Persistence runs outside the lock.
                        with self.lock:
                            stopped=stop.is_set()
                            row["cancellable"]=False
                            row["progress"]=dict(row["progress"],stage="finishing")
                        value=finalize(value,stopped,progress)
                    data=canonical(value)
                    if len(data.encode())>MAX_RESPONSE//2:
                        raise ValueError("Job result exceeds limit")
                    final=dict(result=json.loads(data))
                    # A native safety stop (including F12/watchdog) is not a
                    # successful complete job even without an HTTP cancel call.
                    if (kind.startswith("native-") and isinstance(value,dict) and
                            value.get("recording_complete") is False and
                            (value.get("error_code")=="stopped" or value.get("dispatch_refusal")=="cancelled")):
                        final["state"]="cancelled"
                except BaseException as exc:
                    final=dict(state="failed",error=type(exc).__name__)
                    from .models import ModelRequestError
                    cause=exc if isinstance(exc,ModelRequestError) else exc.__cause__
                    if kind.startswith(("native-","offline-")):
                        from .live_diagnostics import failure
                        diagnostic=getattr(exc,"_cvplay_session_failure",None) or failure(exc)
                        final["failure"]=diagnostic
                        final["error_detail"]=diagnostic["diagnostic"]
                    elif isinstance(cause,ModelRequestError):
                        final["error_detail"]="Model request failed"+(f" (HTTP {cause.status})" if type(cause.status) is int else "")
                finally:
                    with self.lock:
                        if "state" not in final:
                            final["state"]="cancelled" if stop.is_set() else "complete"
                        row.update(final)
                        self.active=None
            worker=threading.Thread(target=execute,name="cv-play-job",daemon=False)
            self.jobs[ident]=(row,stop,worker)
            self.active=ident
            try:
                worker.start()
            except BaseException:
                self.active=None
                del self.jobs[ident]
                raise
            return dict(row)

    def get(self,ident):
        with self.lock:
            if ident not in self.jobs:
                raise KeyError("Unknown job")
            return json.loads(canonical(self.jobs[ident][0]))

    def list(self):
        with self.lock:
            # Summaries only: do not multiply large results by history length.
            return [{k:v for k,v in row.items() if k not in ("result","progress")}
                    for row,_,_ in reversed(tuple(self.jobs.values()))]

    def cancel(self,ident):
        with self.lock:
            row,stop,_=self.jobs[ident]
            if row["state"]!="running" or not row["cancellable"]:
                raise Busy("Job is not running")
            row["cancel_requested"]=True
            stop.set()
            return self.get(ident)

    @contextmanager
    def idle(self,*,admit_job=False):
        """Hold the idle lock, optionally verifying room for a new job."""
        with self.lock:
            if admit_job:
                self._check_admission()
            elif self.closed or self.active is not None:
                raise Busy("Application is busy")
            yield

    def close(self):
        with self.lock:
            self.closed=True
            if self.active is None:
                return
            row,stop,worker=self.jobs[self.active]
            if row["cancellable"]:
                row["cancel_requested"]=True
                stop.set()
        worker.join()
        

class Application:
    def __init__(self,root,*,enable_native=False,live_recording_quota_mib=0,live_min_free_mib=256):
        self.root=Path(root).resolve()
        self.jobs=JobQueue()
        from .app_profiles import ManagedProfiles
        self.profiles=ManagedProfiles(self.root)
        from .app_training import DashboardTraining
        self.training=DashboardTraining(self.profiles,self.jobs)
        from .app_qualification import DashboardQualification
        self.qualification=DashboardQualification(self.root,self.jobs)
        from .app_active import DashboardActive
        self.active_learning=DashboardActive(self.root,self.jobs)
        from .app_research import DashboardResearch
        self.research=DashboardResearch(self.root,self.jobs)
        from .app_reference import DashboardReference
        self.reference=DashboardReference(self.root,self.jobs)
        from .app_transfer import DashboardTransfer
        self.transfer=DashboardTransfer(self.root,self.jobs)
        from .app_learning_validation import DashboardLearningValidation
        self.learning_validation=DashboardLearningValidation(self.root,self.jobs)
        from .app_conversion_validation import DashboardConversionValidation
        self.conversion_validation=DashboardConversionValidation(self.root,self.jobs)
        from .app_live import LiveDashboard
        self.live=LiveDashboard(self.profiles,self.jobs,enable_native,recording_quota_mib=live_recording_quota_mib,min_free_mib=live_min_free_mib)
        from .app_knowledge import KnowledgeDashboard
        self.knowledge=KnowledgeDashboard(self.profiles)

    def api(self,method,path,body):
        if method=="GET" and path==["status"]:
            with self.jobs.lock:
                return dict(api_version=1,version=__version__,local_only=True,
                            active_job=self.jobs.active,job_limit=MAX_JOBS,native_enabled=self.live.native_enabled(),
                            native_backends=self.live.native_backends(),
                            live_storage_admission=self.live.storage_admission.describe())
        if method=="GET" and path==["live","readiness","linux-x11"]:
            from .native_readiness import check,report
            if not self.live.enabled:
                return report("disabled")
            with self.jobs.idle():
                return check()
        if method=="GET" and path==["live","windows"]:
            with self.jobs.idle():
                return self.live.windows()
        if method=="GET" and len(path)==3 and path[:2]==["live","targets"]:
            with self.jobs.idle():
                return self.live.targets(path[2])
        if method=="POST" and path==["live","start"]:
            return self.live.start(body)
        if method=="GET" and path==["storage","usage"]:
            from .workspace_storage import usage
            with self.jobs.idle():
                return dict(usage(self.root),live_storage_admission=self.live.storage_admission.describe())
        if method=="GET" and path==["storage","retention"]:
            from .recording_retention import plan
            with self.jobs.idle():
                return plan(self.root)
        if method=="GET" and path==["resources"]:
            from .resources import discover
            return discover()
        if method=="GET" and path==["games"]:
            from .app_profiles import games
            return games()
        if method=="GET" and path==["profiles","archived"]:
            with self.jobs.lock:
                return self.profiles.list_archived()
        if path==["profiles"]:
            if method=="GET":
                with self.jobs.lock:
                    return self.profiles.list()
            if method=="POST":
                with self.jobs.idle():
                    return self.profiles.create(body)
        if len(path) in (2,3) and path[0]=="profiles" and ID.fullmatch(path[1]):
            if method=="GET" and len(path)==2:
                return self.profiles.get(path[1])
            if method=="POST" and path[2:]==["archive"]:
                with self.jobs.idle():
                    return self.profiles.archive(path[1],body)
            if method=="POST" and path[2:]==["restore"]:
                with self.jobs.idle():
                    return self.profiles.restore(path[1],body)
            if method=="POST" and path[2:]==["native-controls"]:
                from .app_profiles import parse_caps
                from .native_backend import NATIVE_ENVIRONMENTS
                from .native_control_memory import ControlMemory
                if type(body) is not dict or set(body)!={"capture_region"}:
                    raise ValueError("Invalid native control observation scope")
                with self.jobs.idle():
                    info,profile=self.profiles.open(path[1])
                    if info["game"] not in NATIVE_ENVIRONMENTS:
                        raise ValueError("Invalid native control memory scope")
                    caps=parse_caps({key:info["capabilities"][key] for key in ("keys","extended","buttons")})
                    return ControlMemory(profile,caps,body["capture_region"],environment=info["game"]).inspect()
            if method=="POST" and path[2:]==["model-check"]:
                if set(body)!={"authorize","model_target"} or body["authorize"] is not True:
                    raise ValueError("Explicit synthetic model probe authorization required")
                with self.jobs.idle():
                    model=self.profiles.authorized_model(path[1],body["model_target"],5)
                    def probe(stop,progress):
                        progress(stage="synthetic vision probe")
                        return model.check(include_timings=True)
                    return self.jobs.start("model-check",probe,cancellable=False)
            if method=="POST" and path[2:]==["models"]:
                with self.jobs.idle():
                    return self.profiles.discover(path[1],body)
            if method=="POST" and path[2:]==["model"] and set(body)=={"model"}:
                with self.jobs.idle():
                    return self.profiles.configure(path[1],body["model"])
        if (method=="GET" and len(path) in (3,4) and path[0]=="profiles" and ID.fullmatch(path[1])
                and path[2]=="discovery-checkpoints" and (len(path)==3 or ID.fullmatch(path[3]))):
            with self.jobs.lock:
                return self.knowledge.discovery_checkpoint(path[1],path[3] if len(path)==4 else None)
        if len(path)>=3 and path[0]=="profiles" and ID.fullmatch(path[1]) and path[2]=="training":
            profile=path[1]
            if len(path)==3:
                if method=="GET":
                    return self.training.list(profile)
                if method=="POST":
                    return self.training.create(profile,body)
            if len(path) in (4,5) and ID.fullmatch(path[3]):
                ident=path[3]
                if method=="GET" and len(path)==4:
                    return self.training.get(profile,ident)
                if method=="POST" and len(path)==5 and body=={}:
                    if path[4]=="start":
                        return self.training.start(profile,ident)
                    if path[4] in ("pause","cancel"):
                        with self.jobs.lock:
                            return self.training.request(profile,ident,path[4])
        if path==["active-learning"]:
            if method=="GET":
                return self.active_learning.list()
            if method=="POST":
                return self.active_learning.create(body)
        if len(path) in (2,3) and path[0]=="active-learning" and ID.fullmatch(path[1]):
            if method=="GET" and len(path)==2:
                return self.active_learning.get(path[1])
            if method=="POST" and path[2:]==["advance"]:
                return self.active_learning.advance(path[1],body)
            if method=="POST" and path[2:]==["recover"] and body=={}:
                return self.active_learning.recover(path[1])
        if path==["reference-validation"]:
            if method=="GET":
                return self.reference.list()
            if method=="POST":
                return self.reference.create(body)
        if len(path) in (2,3) and path[0]=="reference-validation" and ID.fullmatch(path[1]):
            if method=="GET" and len(path)==2:
                return self.reference.get(path[1])
            if method=="POST" and path[2:]==["advance"]:
                return self.reference.advance(path[1],body)
        if path==["conversion-validation"]:
            if method=="GET":
                return self.conversion_validation.list()
            if method=="POST":
                return self.conversion_validation.create(body)
        if len(path) in (2,3) and path[0]=="conversion-validation" and ID.fullmatch(path[1]):
            if method=="GET" and len(path)==2:
                return self.conversion_validation.get(path[1])
            if method=="POST" and path[2:]==["advance"]:
                return self.conversion_validation.advance(path[1],body)
        if path==["learning-validation"]:
            if method=="GET":
                return self.learning_validation.list()
            if method=="POST":
                return self.learning_validation.create(body)
        if len(path) in (2,3) and path[0]=="learning-validation" and ID.fullmatch(path[1]):
            if method=="GET" and len(path)==2:
                return self.learning_validation.get(path[1])
            if method=="POST" and path[2:]==["advance"]:
                return self.learning_validation.advance(path[1],body)
        if path==["transfer-validation"]:
            if method=="GET":
                return self.transfer.list()
            if method=="POST":
                return self.transfer.create(body)
        if len(path) in (2,3) and path[0]=="transfer-validation" and ID.fullmatch(path[1]):
            if method=="GET" and len(path)==2:
                return self.transfer.get(path[1])
            if method=="POST" and path[2:]==["advance"]:
                return self.transfer.advance(path[1],body)
        if path==["research"]:
            if method=="GET":
                return self.research.list()
            if method=="POST":
                return self.research.create(body)
        if len(path) in (2,3) and path[0]=="research" and ID.fullmatch(path[1]):
            if method=="GET" and len(path)==2:
                return self.research.get(path[1])
            if method=="POST" and path[2:]==["advance"]:
                return self.research.advance(path[1],body)
            if method=="POST" and path[2:]==["recover"] and body=={}:
                return self.research.recover(path[1])
        if path==["qualification"]:
            if method=="GET":
                return self.qualification.list()
            if method=="POST":
                return self.qualification.create(body)
        if len(path) in (2,3) and path[0]=="qualification" and ID.fullmatch(path[1]):
            if method=="GET" and len(path)==2:
                return self.qualification.get(path[1])
            if method=="POST" and path[2:]==["advance"] and set(body)=={"holdout"}:
                return self.qualification.advance(path[1],body["holdout"])
        if path==["learning"]:
            if method=="GET":
                return self.training.list_learning()
            if method=="POST":
                return self.training.create_learning(body)
        if len(path) in (2,3) and path[0]=="learning" and ID.fullmatch(path[1]):
            if method=="GET" and len(path)==2:
                return self.training.get_learning(path[1])
            if method=="POST" and path[2:]==["advance"] and set(body)=={"holdout"}:
                return self.training.advance_learning(path[1],body["holdout"])
        if len(path)>=3 and path[0]=="profiles" and ID.fullmatch(path[1]):
            profile=path[1]
            if method=="GET":
                if path[2:]==["knowledge"]:
                    return self.knowledge.overview(profile)
                if len(path)==4 and path[2]=="versions" and re.fullmatch(r"[1-9][0-9]{0,9}",path[3]):
                    return self.knowledge.version(profile,int(path[3]))
                if path[2:]==["sessions"]:
                    return self.knowledge.sessions(profile)
                if len(path)==6 and path[2]=="sessions" and ID.fullmatch(path[3]):
                    if path[4]=="page" and re.fullmatch(r"[0-9]{1,2}",path[5]):
                        return self.knowledge.timeline(profile,path[3],int(path[5]))
                    if path[4]=="frames" and re.fullmatch(r"[a-f0-9]{64}",path[5]):
                        return self.knowledge.frame(profile,path[3],path[5])
            if method=="POST" and path[2:]==["catalog","validate"]:
                return self.knowledge.validate_catalog(profile,body)
        if method=="GET" and path==["jobs"]:
            return self.jobs.list()
        if len(path) in (2,3) and path[0]=="jobs" and ID.fullmatch(path[1]):
            if method=="GET" and len(path)==2:
                return self.jobs.get(path[1])
            if method=="POST" and path[2:]==["cancel"] and body=={}:
                return self.jobs.cancel(path[1])
        if method=="POST" and path==["diagnostics","capture"]:
            if set(body)!={"frames","interval_ms"}:
                raise ValueError("Expected frames and interval_ms")
            frames,interval=body["frames"],body["interval_ms"]
            if type(frames) is not int or not 1<=frames<=100 or type(interval) is not int or not 10<=interval<=100:
                raise ValueError("Invalid capture diagnostic budget")
            def task(stop,progress):
                from .capture_stream import CaptureStream
                from .realtime_game import RealtimeHurdles
                stream=CaptureStream(RealtimeHurdles,interval_ms=interval,max_frames=frames,seconds=15).start()
                sequence=0
                try:
                    while not stop.is_set():
                        frame=stream.frames.read(sequence,timeout=.1)
                        if frame:
                            sequence=frame.sequence
                            progress(captured=sequence,total=frames)
                        elif stream.frames.stats()["closed"]:
                            break
                finally:
                    stream.stop()
                stats=stream.stats()
                if stats["failed"]:
                    raise RuntimeError("Capture diagnostic failed")
                return stats
            return self.jobs.start("capture-diagnostic",task)
        raise KeyError("Unknown API route")

    def close(self):
        self.jobs.close()


ASSETS={"/":("index.html","text/html; charset=utf-8"),
        "/assets/app.css":("app.css","text/css; charset=utf-8"),
        "/assets/app.js":("app.js","text/javascript; charset=utf-8")}


class Handler(BaseHTTPRequestHandler):
    protocol_version="HTTP/1.0"
    server_version="cv-play"
    sys_version=""

    read_deadline=10.0

    def setup(self):
        super().setup()
        self.connection.settimeout(5)
        self._read_lock=threading.Lock()
        self._read_done=False
        self._read_expired=False
        self._read_until=time.monotonic()+self.read_deadline
        self._read_timer=threading.Timer(self.read_deadline,self._expire_read)
        self._read_timer.daemon=True
        self._read_timer.start()

    def _expire_read(self):
        with self._read_lock:
            if self._read_done:
                return
            self._read_expired=True
            try:
                self.connection.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

    def _complete_read(self):
        with self._read_lock:
            if self._read_expired or time.monotonic()>=self._read_until:
                raise TimeoutError("Request read deadline exceeded")
            self._read_done=True
            self._read_timer.cancel()

    def finish(self):
        self._read_timer.cancel()
        super().finish()

    def send_error(self,code,message=None,explain=None):
        # Do not reflect malformed request text in error responses.
        self.close_connection=True
        try:
            self.reply(code,{"error":"Invalid or unsupported HTTP request"})
        except OSError:
            pass

    def log_message(self,*args):
        # No tokens, query strings, screenshots or request data in logs.
        pass

    def reply(self,status,data,mime="application/json"):
        if mime=="application/json":
            data=canonical(data).encode()
        elif isinstance(data,str):
            data=data.encode()
        if len(data)>MAX_RESPONSE:
            status,data,mime=413,b'{"error":"Response too large"}',"application/json"
        self.send_response(status)
        self.send_header("Content-Type",mime)
        self.send_header("Content-Length",str(len(data)))
        self.send_header("Cache-Control","no-store")
        self.send_header("X-Content-Type-Options","nosniff")
        self.send_header("X-Frame-Options","DENY")
        self.send_header("Referrer-Policy","no-referrer")
        self.send_header("Content-Security-Policy","default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' blob:; connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'")
        try:
            self.end_headers()
            self.wfile.write(data)
        except OSError:
            # A disconnect or expired read must not produce a second response.
            self.close_connection=True

    def reject(self,status,data):
        """Close a denied request without resetting a well-framed peer.

        Reply immediately, then discard only a single bounded, unambiguous
        body under the existing socket timeout and absolute read deadline.
        Never decode, authorize or dispatch denied input. Ambiguous framing,
        Expect handshakes and oversized bodies are not drained.
        """
        self.close_connection=True
        self.reply(status,data)
        lengths=self.headers.get_all("Content-Length",[])
        if (self.headers.get_all("Transfer-Encoding",[]) or
                self.headers.get_all("Expect",[]) or len(lengths)!=1 or
                not re.fullmatch(r"[0-9]{1,6}",lengths[0])):
            return
        size=int(lengths[0])
        if not 0<size<=MAX_BODY:
            return
        try:
            self.rfile.read(size)
            self._complete_read()
        except (OSError,ValueError):
            # The response was already attempted; never send a second one.
            pass

    def dispatch(self,method):
        try:
            if self.headers.get_all("Host")!=[self.server.host_header]:
                self.reject(403,{"error":"Invalid host"});return
            origins=self.headers.get_all("Origin",[])
            if origins and origins!=[self.server.origin]:
                self.reject(403,{"error":"Invalid origin"});return
            if self.headers.get_all("Expect",[]):
                self.reject(417,{"error":"Request expectation unsupported"});return
            if method=="GET" and (self.headers.get_all("Transfer-Encoding",[]) or self.headers.get_all("Content-Length",[]) not in ([],["0"])):
                self.reject(400,{"error":"GET body not supported"});return
            if method=="GET" and self.path in ASSETS:
                self._complete_read()
                name,mime=ASSETS[self.path]
                self.reply(200,resource_files("cvplay").joinpath("webui",name).read_bytes(),mime);return
            if not self.path.startswith("/api/v1/") or len(self.path)>256 or not re.fullmatch(r"/api/v1/[a-z0-9/-]+",self.path):
                self.reject(404,{"error":"Unknown route"});return
            auth=self.headers.get_all("Authorization",[])
            if len(auth)!=1 or not hmac.compare_digest(auth[0].encode(),("Bearer "+self.server.token).encode()):
                self.reject(401,{"error":"Authorization required"});return
            body={}
            if method=="POST":
                if origins!=[self.server.origin] or self.headers.get("Transfer-Encoding") is not None:
                    self.reject(403,{"error":"Same-origin JSON required"});return
                lengths=self.headers.get_all("Content-Length",[])
                if len(lengths)!=1 or not re.fullmatch(r"[0-9]{1,6}",lengths[0]):
                    self.reject(400,{"error":"Invalid request size"});return
                size=int(lengths[0])
                if size>MAX_BODY:
                    self.reject(413,{"error":"Request too large"});return
                if len(self.headers.get_all("Content-Type",[]))!=1 or self.headers.get_content_type()!="application/json":
                    self.reject(415,{"error":"JSON required"});return
                raw=self.rfile.read(size)
                if len(raw)!=size:
                    raise ValueError("Incomplete body")
                body=json.loads(raw,object_pairs_hook=unique_fields)
                if type(body) is not dict:
                    raise ValueError("Expected JSON object")
                canonical(body)
            self._complete_read()
            path=self.path[len("/api/v1/"):].split("/")
            result=self.server.app.api(method,path,body)
            self.reply(200,result)
        except (ValueError,TypeError,RecursionError) as exc:
            message=str(exc) if type(exc) is ValueError else ""
            self.reply(400,{"error":message if message in PUBLIC_VALIDATION_ERRORS else "Invalid request"})
        except KeyError:
            self.reply(404,{"error":"Not found"})
        except CheckpointConflict:
            self.reply(409,{"error":"Discovery checkpoint changed; inspect it again before resuming"})
        except Busy:
            self.reply(409,{"error":"Application busy or job not active"})
        except (BrokenPipeError,ConnectionResetError,TimeoutError):
            return
        except Exception:
            self.reply(500,{"error":"Application operation failed"})

    def do_GET(self):
        self.dispatch("GET")

    def do_POST(self):
        self.dispatch("POST")


class Server(ThreadingHTTPServer):
    daemon_threads=False
    block_on_close=True
    request_queue_size=8

    def __init__(self,app,port=0):
        if type(port) is not int or not 0<=port<=65535:
            raise ValueError("Invalid port")
        self.app=app
        self.token=secrets.token_urlsafe(32)
        self.slots=threading.BoundedSemaphore(8)
        super().__init__(("127.0.0.1",port),Handler)
        self.host_header=f"127.0.0.1:{self.server_port}"
        self.origin="http://"+self.host_header

    def process_request(self,request,address):
        if not self.slots.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request,address)
        except BaseException:
            self.slots.release()
            raise

    def process_request_thread(self,*args):
        try:
            super().process_request_thread(*args)
        finally:
            self.slots.release()


def serve(root,port=8765,*,enable_native=False,live_recording_quota_mib=0,live_min_free_mib=256):
    from .workspace_storage import lease
    root=Path(root)
    root.mkdir(parents=True,exist_ok=True)
    with lease(root):
        app=Application(root,enable_native=enable_native,live_recording_quota_mib=live_recording_quota_mib,live_min_free_mib=live_min_free_mib)
        try:
            with Server(app,port) as server:
                print(f"Open {server.origin}/#token={server.token}",flush=True)
                try:
                    server.serve_forever()
                except KeyboardInterrupt:
                    pass
        finally:
            app.close()
