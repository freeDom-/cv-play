"""Managed workspace profiles with immutable game and action scope."""
from contextlib import closing
from pathlib import Path
import json
import os
import re
import sqlite3
import time
import uuid

from .actions import ActionCapabilities,capabilities_for
from .knowledge_library import environments
from .models import OpenAIModel, ModelRequestError
from .model_config import _build, MODEL_OPTION_DEFAULTS
from .storage import Profile,canonical
from .live_revalidation import MAX_REQUEST_TIMEOUT
from .native_backend import NATIVE_ENVIRONMENTS

IDENT=re.compile(r"[a-f0-9]{32}")
MAX_PROFILES=100
GOALS={"stages":"Complete three stages","gates":"Open four gates",
       "targets":"Complete three extended-action targets","markers":"Complete marker objectives",
       "anchors":"Locate and click the target","moving":"Complete relocated visual objectives",
       "tictactoe":"Achieve positive native outcomes","platformer":"Reach the flag",
       "workshop":"Complete the visible objective","windows":"Play the authorized offline game",
       "linux-x11":"Play the authorized offline game"}


def games():
    rows=[dict(id=name,goal=GOALS[name],capabilities=capabilities_for(factory).describe(),native=False)
          for name,factory in sorted(environments().items())]
    rows.extend(dict(id=name,goal=GOALS[name],capabilities=None,native=True) for name in NATIVE_ENVIRONMENTS)
    return rows


def parse_caps(raw):
    if (type(raw) is not dict or set(raw)!={"keys","extended","buttons"} or
            any(type(v) is not list or len(v)>32 or any(type(x) is not str for x in v)
                for v in raw.values())):
        raise ValueError("Invalid action scope")
    caps=ActionCapabilities(tuple(raw["keys"]),tuple(raw["extended"]),tuple(raw["buttons"]))
    if not caps.keys and not caps.extended:
        raise ValueError("Action scope must not be empty")
    return caps


def model_config(raw,existing=None):
    if raw is None:
        return None
    required={"endpoint","model"}
    optional={"reasoning_effort","reasoning_backend"}
    if (type(raw) is not dict or not required<=set(raw) or set(raw)-required-optional or
            any(type(v) is not str or len(v)>512 for v in raw.values())):
        raise ValueError("Expected endpoint, model and optional reasoning settings, without credentials")
    config=dict(key_env="CV_PLAY_API_KEY",timeout=30,deadline=35,retries=0,structured_json=False,
                **MODEL_OPTION_DEFAULTS)
    if existing is not None:
        _build(existing,1,read_key=False)
        config.update(existing)
        if existing["endpoint"]!=raw["endpoint"]:
            # Do not silently carry a custom credential binding to a new endpoint.
            config["key_env"]="CV_PLAY_API_KEY"
    config.update(raw)
    _build(config,1,read_key=False)
    return config


class ManagedProfiles:
    def __init__(self,root):
        self.root=Path(root)
        self.directory=self.root/"profiles"
        self.path=self.root/"profiles.sqlite3"
        if self.root.is_symlink() or self.directory.is_symlink() or self.path.is_symlink():
            raise ValueError("Invalid workspace path")
        self.root.mkdir(parents=True,exist_ok=True)
        self.directory.mkdir(exist_ok=True)
        self._check()
        with closing(self.connect()) as db,db:
            db.execute("""CREATE TABLE IF NOT EXISTS profiles
                (id TEXT PRIMARY KEY, label TEXT NOT NULL, game TEXT NOT NULL,
                 scope TEXT NOT NULL, created REAL NOT NULL)""")
            db.execute("CREATE TABLE IF NOT EXISTS profile_archive (id TEXT PRIMARY KEY, archived REAL NOT NULL)")

    def _check(self):
        if (self.root.is_symlink() or self.directory.is_symlink() or self.path.is_symlink() or
                not self.directory.is_dir() or self.directory.resolve().parent!=self.root.resolve()):
            raise ValueError("Invalid workspace path")

    def connect(self):
        self._check()
        return sqlite3.connect(self.path,timeout=10)

    def _path(self,ident):
        if type(ident) is not str or IDENT.fullmatch(ident) is None:
            raise ValueError("Invalid profile ID")
        self._check()
        path=self.directory/ident
        if path.is_symlink() or not path.is_dir() or path.resolve().parent!=self.directory.resolve():
            raise KeyError("Unknown managed profile")
        for filename in ("knowledge.sqlite3","knowledge.sqlite3-wal","knowledge.sqlite3-shm","sessions",
                         "training.sqlite3","training.sqlite3-wal","training.sqlite3-shm"):
            if (path/filename).is_symlink():
                raise ValueError("Managed profile contains a symlink")
        if not (path/"knowledge.sqlite3").is_file():
            raise ValueError("Missing profile database")
        return path

    def create(self,raw):
        if type(raw) is not dict or set(raw)!={"label","game","capabilities"}:
            raise ValueError("Invalid profile specification")
        name,game,scope=raw["label"],raw["game"],raw["capabilities"]
        if (type(name) is not str or not 1<=len(name.strip())<=100 or any(ord(c)<32 for c in name) or
                type(game) is not str or game not in GOALS):
            raise ValueError("Invalid game or label")
        if game in NATIVE_ENVIRONMENTS:
            caps=parse_caps(scope)
        else:
            if scope is not None:
                raise ValueError("Offline game scope is fixed")
            caps=capabilities_for(environments()[game])
        ident=uuid.uuid4().hex
        with closing(self.connect()) as db,db:
            db.execute("BEGIN IMMEDIATE")
            if db.execute("SELECT COUNT(*) FROM profiles").fetchone()[0]>=MAX_PROFILES:
                raise ValueError("Profile limit reached")
            path=self.directory/ident
            path.mkdir(exist_ok=False)
            profile=Profile(path)
            profile.bind_environment(game)
            db.execute("INSERT INTO profiles VALUES (?,?,?,?,?)",
                       (ident,name.strip(),game,canonical(caps.describe()),time.time()))
        return self.get(ident)

    def get(self,ident,*,archived=False):
        if type(ident) is not str or IDENT.fullmatch(ident) is None:
            raise KeyError("Unknown profile")
        with closing(self.connect()) as db:
            row=db.execute("""SELECT p.label,p.game,CASE WHEN length(CAST(p.scope AS BLOB))<=16384 THEN p.scope END,p.created
                FROM profiles p LEFT JOIN profile_archive a ON a.id=p.id WHERE p.id=? AND (a.id IS NOT NULL)=?""",
                (ident,int(archived))).fetchone()
        if row is None:
            raise KeyError("Unknown profile")
        name,game,raw,created=row
        if not isinstance(raw,str) or not isinstance(name,str) or not 1<=len(name)<=100:
            raise ValueError("Stored profile metadata exceeds limits")
        scope=json.loads(raw)
        caps=parse_caps({key:scope[key] for key in ("keys","extended","buttons")})
        if caps.describe()!=scope or game not in GOALS or (game not in NATIVE_ENVIRONMENTS and caps!=capabilities_for(environments()[game])):
            raise ValueError("Stored profile scope differs")
        path=self._path(ident)
        with closing(sqlite3.connect((path/"knowledge.sqlite3").resolve().as_uri()+"?mode=ro",uri=True)) as db:
            if db.execute("SELECT value FROM metadata WHERE key='environment'").fetchone()!=(game,):
                raise ValueError("Profile environment differs")
            config=db.execute("SELECT CASE WHEN length(CAST(value AS BLOB))<=4096 THEN value END FROM metadata WHERE key='model_config'").fetchone()
        # Only non-secret display fields are returned. Existing configuration
        # may have been produced by CLI; never expose arbitrary credential fields.
        model=None
        if config:
            if not isinstance(config[0],str):
                raise ValueError("Stored model metadata exceeds limits")
            raw=json.loads(config[0])
            if raw is not None:
                _build(raw,1,read_key=False)
                model={key:raw[key] for key in ("endpoint","model")}
                model.update({key:raw.get(key,"auto") for key in ("reasoning_effort","reasoning_backend")})
        return dict(id=ident,label=name,game=game,capabilities=scope,created=created,model=model)

    def list(self):
        with closing(self.connect()) as db:
            ids=[row[0] for row in db.execute("SELECT p.id FROM profiles p LEFT JOIN profile_archive a ON a.id=p.id WHERE a.id IS NULL ORDER BY p.created DESC LIMIT ?",(MAX_PROFILES,))]
        return [self.get(ident) for ident in ids]

    def list_archived(self):
        with closing(self.connect()) as db:
            rows=db.execute("""SELECT p.id,p.label,p.game,a.archived FROM profiles p
                JOIN profile_archive a ON a.id=p.id ORDER BY a.archived DESC LIMIT ?""",(MAX_PROFILES,)).fetchall()
        return [dict(id=ident,label=label,game=game,archived=when) for ident,label,game,when in rows]

    def _no_claims(self,path):
        # Durable claims can survive an interrupted service process. Check
        # both supported profile-local job stores without opening a writer.
        for filename,table in (("training.sqlite3","jobs"),("experiments.sqlite3","experiments")):
            dbpath=path/filename
            if any((path/(filename+suffix)).is_symlink() for suffix in ("","-wal","-shm","-journal")):
                raise ValueError("Managed profile contains a symlink")
            if not dbpath.exists():
                continue
            if not dbpath.is_file():
                raise ValueError("Invalid profile job database")
            try:
                with closing(sqlite3.connect(dbpath.resolve().as_uri()+"?mode=ro",uri=True,timeout=2)) as db:
                    if db.execute(f"SELECT 1 FROM {table} WHERE state='running' OR token IS NOT NULL LIMIT 1").fetchone():
                        raise ValueError("Profile has a claimed job; recover or stop it before removal")
            except sqlite3.Error:
                raise ValueError("Cannot verify profile job state") from None

    def archive(self,ident,raw):
        info=self.get(ident)
        if type(raw) is not dict or set(raw)!={"label"} or raw["label"]!=info["label"]:
            raise ValueError("Confirm the exact profile name before removal")
        self._no_claims(self._path(ident))
        when=time.time()
        # A single durable metadata transaction; never move or delete files.
        with closing(self.connect()) as db,db:
            db.execute("BEGIN IMMEDIATE")
            if db.execute("SELECT label FROM profiles WHERE id=?",(ident,)).fetchone()!=(info["label"],):
                raise ValueError("Profile changed; refresh and try again")
            db.execute("INSERT INTO profile_archive VALUES (?,?)",(ident,when))
        return dict(id=ident,archived=when)

    def restore(self,ident,raw):
        if raw!={}:
            raise ValueError("Invalid restore request")
        self.get(ident,archived=True)
        self._no_claims(self._path(ident))
        with closing(self.connect()) as db,db:
            if db.execute("DELETE FROM profile_archive WHERE id=?",(ident,)).rowcount!=1:
                raise KeyError("Unknown archived profile")
        return self.get(ident)

    def open(self,ident):
        info=self.get(ident)
        profile=Profile(self._path(ident))
        profile.check_environment(info["game"])
        return info,profile

    def authorized_model(self,ident,target,max_calls,*,request_timeout=8):
        info,profile=self.open(ident)
        config=profile.setting("model_config")
        if not config:
            raise ValueError("Save model settings in Game library before starting model-assisted play")
        if target!=info["model"]:
            raise ValueError("Model settings changed; refresh the profile and authorize again")
        if type(request_timeout) is not int or not 5<=request_timeout<=MAX_REQUEST_TIMEOUT:
            raise ValueError("Invalid live model timeout")
        config=dict(config,timeout=request_timeout,deadline=request_timeout+2,retries=max(1 if config.get("structured_json_mode")=="auto" else 0,min(1,config.get("retries",0))),
                    adaptive_tokens=False,max_tokens=config.get("max_tokens") or min(4096,config.get("max_retry_tokens") or 4096))
        return _build(config,max_calls)

    def discover(self,ident,raw):
        if (type(raw) is not dict or set(raw)!={"endpoint","authorize"} or
                raw["authorize"] is not True or type(raw["endpoint"]) is not str
                or len(raw["endpoint"])>512):
            raise ValueError("Explicit model discovery authorization required")
        _,profile=self.open(ident)
        existing=profile.setting("model_config") or {}
        endpoint=raw["endpoint"]
        key_env=existing.get("key_env","CV_PLAY_API_KEY") if existing.get("endpoint")==endpoint else "CV_PLAY_API_KEY"
        if not isinstance(key_env,str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,127}",key_env):
            raise ValueError("Invalid credential environment variable name")
        key=os.environ.get(key_env,"")
        if key and key in endpoint:
            raise ValueError("Credentials must not be embedded in the endpoint")
        model=OpenAIModel(endpoint,"discovery",key,timeout=3,deadline=5,retries=0,max_calls=1)
        try:
            return dict(models=model.list_models())
        except ModelRequestError as exc:
            message=("Model listing authorization failed; check the configured API key" if exc.status in (401,403) else
                     "Model listing endpoint not found; check the API base URL" if exc.status==404 else
                     "Invalid model listing response" if str(exc)=="Invalid model listing response" else
                     "Model listing request failed")
            raise ValueError(message) from None

    def configure(self,ident,raw):
        info,profile=self.open(ident)
        config=model_config(raw,profile.setting("model_config"))
        profile.set_setting("model_config",config)
        return self.get(ident)
