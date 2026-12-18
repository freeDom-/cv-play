"""Optional v0.27 file-backed synthetic visual lookup benchmark (not a CI timing gate)."""
from contextlib import closing
import argparse
import hashlib
import json
import math
import multiprocessing
import os
from pathlib import Path
import platform
import random
import re
import resource
import secrets
import sqlite3
import stat
import subprocess
import sys
import time
import tempfile
from io import BytesIO

from PIL import Image, ImageDraw, PngImagePlugin
from cvplay.actions import ActionCapabilities
from cvplay.core import MAX_FRAME_BYTES, Observation
from cvplay.discovery_evidence import MAX_IMPORTS, MAX_INDEX_BYTES, MAX_IMPORT_BYTES, import_recording
from cvplay.discovery_states import (_connect, _lookup_png, _query_scope, MAX_STATES, ORIGIN,
                                    index_session, query_image)
from cvplay.storage import Profile, Recording
from cvplay.temporal import MAX_STEPS
import PIL

SIZE = (160, 90)
GEOMETRY = (0, 0, *SIZE)
CAPS = ActionCapabilities(("a", "s"))
SCOPE = "reference-menu"
HARD_POPULATION_SEC = 180
SIZES = (1_000, 10_000, 100_000)
TEMP_PREFIX = "cv-play-lookup-bench-"
WORK_LIMITS = {"warm-snapshot": (8, 200), "query-api": (8, 200), "fresh-cli": (2, 20)}
CASES = {
    "exact-texture": ("exact", True, None),
    "near-texture": ("perceptual", True, None),
    "exact-menu": ("exact", True, None),
    "repetitive-menu-near": ("ambiguous-or-candidate_budget", False, None),
    "unknown-foreign-scope": ("unknown", False, None),
    "ambiguous-same-pixels": ("ambiguous", False, None),
    "context-resolves-alias": ("exact", True, ORIGIN),
}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def work_limit(mode, count):
    if type(mode) is not str or mode not in WORK_LIMITS or type(count) is not int:
        return False
    low, high = WORK_LIMITS[mode]
    return low <= count <= high

def digest(data):
    return hashlib.sha256(data).hexdigest()

def peak_rss():
    # The current executable's Linux HWM (unlike getrusage, not inherited
    # from a previous exec image). It does not include OS file page cache.
    for row in Path("/proc/self/status").read_text().splitlines():
        if row.startswith("VmHWM:"):
            return int(row.split()[1])
    return None

def percentile(values, proportion=.95):
    return round(sorted(values)[math.ceil(len(values)*proportion)-1], 4)

def png(image, info=None):
    with BytesIO() as raw:
        image.save(raw, "PNG", compress_level=1, pnginfo=info)
        return raw.getvalue()

def gallery(n):
    # A finite set of actual-looking menu panel layouts; repeated controls are
    # intentionally clustered. Eight small bars give screen A distinct pixels
    # from screen B without assuming small changes should change the dHash.
    rng=random.Random(n%16)
    bg=tuple(rng.randrange(15,68) for _ in range(3))
    fg=tuple(rng.randrange(80,172) for _ in range(3))
    accent=tuple(rng.randrange(178,251) for _ in range(3))
    with Image.new("RGB", SIZE, bg) as im:
        d=ImageDraw.Draw(im)
        left=6+rng.randrange(8)
        d.rectangle((left,4,150,86),fill=fg)
        d.rectangle((left+3,7,147,19),fill=bg)
        for i in range(5):
            y=23+12*i
            d.rectangle((left+6,y,85+(n%16)*3,y+8),fill=accent if i==n%5 else bg)
            d.rectangle((126,y,142,y+8),outline=bg,width=1)
        for i in range(18):
            if (n >> i)&1:
                d.point((23+3*i,12),fill=accent)
        return png(im)

def scenery(seed):
    # Distinct geometry/texture is a control for the high-repetition menu.
    # This represents an artificially obvious state, not measured CV accuracy.
    rng=random.Random(seed)
    with Image.new("RGB", SIZE) as im:
        d=ImageDraw.Draw(im)
        for y in range(8):
            for x in range(9):
                color=tuple(rng.randrange(15,245) for _ in range(3))
                d.rectangle((x*SIZE[0]//9,y*SIZE[1]//8,(x+1)*SIZE[0]//9-1,(y+1)*SIZE[1]//8-1),fill=color)
        return png(im)

def near(source, name):
    with Image.open(BytesIO(source)) as im:
        im.load()
        old=im.getpixel((0,0))
        im.putpixel((0,0),(old[0]^1,old[1],old[2]))
        info=PngImagePlugin.PngInfo(); info.add_text("Fixture", name)
        return png(im,info)

def record(root, first, windows, game=SCOPE):
    r=Recording(root)
    r.event("session_context", environment="linux-x11", mode="explore")
    r.event("configuration", mode="hybrid", action_capabilities=CAPS.describe())
    frame=lambda data:r.frame(Observation(data,0.0))
    previous=frame(first)
    r.event("initial_observation",frame=previous,geometry=GEOMETRY)
    steps=0
    for step, frames in enumerate(windows):
        key="a" if step%2==0 else "s"
        r.event("action_request",step=step,key=key,action={"kind":"tap","key":key},before=previous,geometry=GEOMETRY)
        for ordinal, data in enumerate(frames):
            previous=frame(data)
            if ordinal==0:
                r.event("action_result",step=step,after=previous,reward=None,terminal=False,geometry=GEOMETRY)
            else:
                r.event("temporal_sample",step=step,frame=previous,geometry=GEOMETRY)
        steps=step+1
    r.event("session_end",steps=steps,stop="action budget",terminal=False)
    ri=import_recording(root,r.id,game)
    require(ri["status"] == "imported", "Fixture recording was not imported")
    ix=index_session(root,r.id)
    require(ix["status"] == "indexed", "Fixture recording was not indexed")
    return r.id, ix["inserted"]

def roundup(root):
    with closing(_connect(root)) as db:
        return dict(entries=db.execute("SELECT COUNT(*) FROM discovery_state_v1").fetchone()[0],
                    imports=db.execute("SELECT COUNT(*) FROM discovery_recordings_v1").fetchone()[0],
                    evidence_bytes=db.execute("SELECT coalesce(sum(evidence_bytes),0) FROM discovery_recordings_v1").fetchone()[0],
                    max_import_bytes=db.execute("SELECT max(evidence_bytes) FROM discovery_recordings_v1").fetchone()[0])

def disk(root):
    files=[f.stat() for f in root.rglob("*") if f.is_file()]
    raw=[f.stat() for f in (root/"sessions").rglob("*") if f.is_file()]
    return dict(sqlite_bytes=(root/"knowledge.sqlite3").stat().st_size,
                recording_files=len(raw), recording_logical_bytes=sum(f.st_size for f in raw),
                recording_allocated_bytes=sum(f.st_blocks*512 for f in raw),
                profile_allocated_file_bytes=sum(f.st_blocks*512 for f in files))

def check_trial(decision, case, stage):
    expected = case["expected"]
    accepted = {"ambiguous", "candidate_budget"} if expected == "ambiguous-or-candidate_budget" else {expected}
    target = case.get("target")
    match = decision["match"]
    result_ok = match is None if target is None else (
        type(match) is dict and match.get("sha256") == target and
        ("context" not in case or match.get("context") == case["context"]))
    require(decision["authority"] == "descriptive_only" and decision["status"] in accepted and result_ok,
            f"Unexpected state decision for {case['name']} at {stage} entries")


def check_worker(root, identity, token, payload, mode, count):
    require(work_limit(mode, count), "Invalid fixture worker workload")
    st = root.lstat()
    require(root.is_absolute() and root.resolve() == root and root.name.startswith(TEMP_PREFIX) and
            stat.S_ISDIR(st.st_mode) and stat.S_IMODE(st.st_mode) == 0o700 and
            st.st_uid == os.geteuid() and (st.st_dev, st.st_ino) == identity,
            "Fixture worker needs its private launcher directory")
    marker = root/".lookup-fixture"
    require(type(token) is bytes and len(token) == 24 and marker.resolve() == marker and
            stat.S_ISREG(marker.lstat().st_mode) and marker.stat().st_nlink == 1,
            "Fixture worker launch marker is invalid")
    with marker.open("rb") as fp:
        require(fp.read(25) == token, "Fixture worker launch marker does not match")
    require(type(payload) is dict and set(payload) == {"stage", "selectors", "cases"} and
            type(payload["stage"]) is int and payload["stage"] in SIZES,
            "Invalid fixture worker stage")
    selectors = payload["selectors"]
    require(type(selectors) is dict and set(selectors) == {"short", "long"} and
            all(type(s) is str and re.fullmatch(r"[a-f0-9]{32}", s) for s in selectors.values()),
            "Invalid fixture worker selectors")
    cases = payload["cases"]
    require(type(cases) is list and len(cases) == len(CASES), "Invalid fixture worker cases")
    names = set()
    for case in cases:
        require(type(case) is dict and type(case.get("name")) is str and case["name"] in CASES,
                "Invalid fixture worker case")
        name = case["name"]
        expected, target, context = CASES[name]
        fields = {"name", "expected"} | ({"target"} if target else set()) | ({"context"} if context else set())
        require(set(case) == fields and name not in names and case["expected"] == expected and
                (not target or type(case["target"]) is str and re.fullmatch(r"[a-f0-9]{64}", case["target"])) and
                case.get("context") == context, "Invalid fixture worker case")
        names.add(name)
    db = root/"profile"/"knowledge.sqlite3"
    require(db.resolve() == db and db.is_file() and db.stat().st_nlink == 1, "Invalid fixture database")
    for name in names:
        path = root/"queries"/(name+".png")
        require(path.resolve() == path and path.is_file() and path.stat().st_nlink == 1 and
                0 < path.stat().st_size <= MAX_FRAME_BYTES, "Invalid fixture query PNG")


def read_query(path):
    with path.open("rb") as fp:
        return fp.read(MAX_FRAME_BYTES+1)


def measure(root, payload, mode, count):
    profile = root/"profile"
    cases=payload["cases"]
    stage=payload["stage"]
    selectors=payload["selectors"]
    workload=[(name,case) for name in selectors for case in cases for _ in range(count)]
    random.Random(747).shuffle(workload)
    session_pins={}
    outcome={}
    samples={}
    baseline=peak_rss()
    m0=time.perf_counter()
    if mode=="warm-snapshot":
        snapshot=_connect(profile); snapshot.execute("BEGIN")
        session_pins={name:_query_scope(snapshot,sid) for name,sid in selectors.items()}
    for name,case in workload:
        path=root/"queries"/(case["name"]+".png")
        k=name+":"+case["name"]
        context=case.get("context")
        if mode=="warm-snapshot":
            data=read_query(path)
            start=time.perf_counter_ns()
            dec=_lookup_png(snapshot,*session_pins[name],data,context)
            time_ms=(time.perf_counter_ns()-start)/1e6
        elif mode=="query-api":
            data=read_query(path)
            start=time.perf_counter_ns()
            dec=query_image(profile,selectors[name],data,context=context)
            time_ms=(time.perf_counter_ns()-start)/1e6
        else:
            require(mode == "fresh-cli", "Unknown fixture measurement mode")
            args=[sys.executable,"-m","cvplay.cli","--profile",str(profile),
                  "discovery-state-query",selectors[name],str(path)]
            if context is not None:
                args.extend(["--context",context])
            start=time.perf_counter_ns()
            proc=subprocess.run(args,cwd=Path(__file__).resolve().parents[1],capture_output=True,check=True,timeout=10)
            time_ms=(time.perf_counter_ns()-start)/1e6
            require(not proc.stderr, "Fresh fixture CLI wrote unexpected diagnostics")
            dec=json.loads(proc.stdout)
        check_trial(dec,case,stage)
        outcome[k]=dec["status"]
        samples.setdefault(k,[]).append(time_ms)
    if mode=="warm-snapshot":
        snapshot.close()
    return dict(mode=mode, records_per_case=count,
                elapsed_seconds=round(time.perf_counter()-m0,3),
                process_peak_rss_kib=peak_rss(), process_initial_peak_rss_kib=baseline,
                fresh_cli_child_peak_rss_kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss if mode=="fresh-cli" else None,
                statuses=outcome,p95_ms={k:percentile(v) for k,v in sorted(samples.items())})

def worker(output, root, identity, token, payload, mode, count):
    with output:
        try:
            check_worker(root, identity, token, payload, mode, count)
            output.send((True, measure(root, payload, mode, count)))
        except Exception as exc:
            output.send((False, str(exc)))


def measure_in_child(root, identity, token, payload, mode, count):
    # There is no CLI worker mode or input manifest. Only the private
    # launcher's typed arguments travel over multiprocessing's local pipe.
    launcher = multiprocessing.get_context("spawn")
    reader, writer = launcher.Pipe(duplex=False)
    with reader, writer:
        process = launcher.Process(target=worker, args=(writer,root,identity,token,payload,mode,count))
        process.start()
        writer.close()
        try:
            require(reader.poll(120), "Fixture measurement process timed out")
            try:
                accepted, report = reader.recv()
            except EOFError as exc:
                raise RuntimeError("Fixture measurement process exited without a report") from exc
        finally:
            process.join(1)
            if process.is_alive():
                process.kill()
                process.join(5)
            if not process.is_alive():
                process.close()
    require(accepted, f"Fixture measurement failed: {report}")
    return report


def run(root, sizes, warm, fresh):
    identity = (root.stat().st_dev, root.stat().st_ino)
    token = secrets.token_bytes(24)
    with (root/".lookup-fixture").open("xb") as marker:
        marker.write(token)
    profile = root/"profile"
    Profile(profile).bind_environment("linux-x11")
    files = root/"queries"; files.mkdir()
    textured, repeated, distinct = (scenery(n) for n in (981,276,593))
    short, nc = record(profile,textured,())
    _, ac = record(profile,repeated,[(repeated,)])
    _, oc = record(profile,distinct,(),game="different-game")
    require((nc,ac,oc) == (1,2,1), "Incorrect fixture control state counts")
    cases = []
    def add(name, content, status, target=None, context=None):
        path=files/(name+".png"); path.write_bytes(content)
        cases.append(dict(name=name,expected=status,
                          **({"target":target} if target else {}),**({"context":context} if context else {})))
    menu=gallery(1)
    add("exact-texture",textured,"exact",digest(textured))
    add("near-texture",near(textured,"near textured scenery"),"perceptual",digest(textured))
    add("exact-menu",menu,"exact",digest(menu))
    add("repetitive-menu-near",near(menu,"near repeated menus"),"ambiguous-or-candidate_budget")
    add("unknown-foreign-scope",distinct,"unknown")
    add("ambiguous-same-pixels",repeated,"ambiguous")
    add("context-resolves-alias",repeated,"exact",digest(repeated),ORIGIN)
    count=nc+ac+oc
    long=None
    next_id=1
    population_time=0.
    result=dict(synthetic=True, capture_or_game_measured=False, image_size=SIZE,
                fresh_process_os_files_cold=False,
                hardware=dict(cpu=next((x.split(": ",1)[1] for x in Path("/proc/cpuinfo").read_text().splitlines()
                                        if x.startswith("model name")),"unknown"),
                              machine=platform.machine(), system=platform.system(), python=platform.python_version(),
                              sqlite=sqlite3.sqlite_version,pillow=PIL.__version__),
                caps=dict(entries=MAX_STATES, imports=MAX_IMPORTS, canonical_total_bytes=MAX_INDEX_BYTES,
                          canonical_per_import_bytes=MAX_IMPORT_BYTES, steps_per_session=MAX_STEPS,
                          population_wall_sec=HARD_POPULATION_SEC),runs=[])
    def gallery_next():
        nonlocal next_id
        img=gallery(next_id); next_id+=1
        return img
    for target in sizes:
        began=time.perf_counter()
        while count<target and population_time+time.perf_counter()-began<HARD_POPULATION_SEC:
            nrows=min(target-count,1+MAX_STEPS*5)
            first=gallery_next()
            def windows():
                remaining=nrows-1
                while remaining:
                    how_many=min(5,remaining)
                    yield tuple(gallery_next() for _ in range(how_many))
                    remaining-=how_many
            sid, inserted=record(profile,first,windows())
            require(inserted == nrows, "Fixture indexed an unexpected number of states")
            if long is None or nrows==1+5*MAX_STEPS:
                long=sid
            count+=inserted
        stage_sec=time.perf_counter()-began
        population_time+=stage_sec
        stats=roundup(profile)
        require(stats["entries"] == count, "Fixture index count changed")
        if count!=target:
            result["population_budget_reached"]=dict(target=target, actual=stats)
            break
        selectors={"short":short,"long":long}
        with closing(_connect(profile)) as read:
            read.execute("BEGIN")
            require(_query_scope(read,short) == _query_scope(read,long), "Fixture selectors differ in scope")
            pin_sizes={name:read.execute("SELECT evidence_bytes FROM discovery_recordings_v1 WHERE session=?",
                                         (sid,)).fetchone()[0] for name,sid in selectors.items()}
        stage=dict(stage=target,**stats,**disk(profile),query_scope_entries=count-oc,
                   population_sec=round(stage_sec,3),builder_peak_rss_kib=peak_rss(),
                   selector_evidence_bytes=pin_sizes,measures=[])
        workload=dict(stage=target,cases=cases,selectors=selectors)
        db=profile/"knowledge.sqlite3"
        def database_hash():
            with db.open("rb") as fp:
                return hashlib.file_digest(fp,"sha256").hexdigest()
        source_sha=database_hash()
        modes=[("warm-snapshot",warm),("query-api",warm),("fresh-cli",fresh)]
        for mode, repeats in modes:
            stage["measures"].append(measure_in_child(root,identity,token,workload,mode,repeats))
        require(source_sha == database_hash(), "Fixture database changed during query measurement")
        stage["database_bytes_unchanged"]=True
        result["runs"].append(stage)
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--entries",nargs="+",type=int,choices=SIZES,default=[1000,10000])
    parser.add_argument("--warm-per-case",type=int,default=80,help="8–200 queries per case (default: 80)")
    parser.add_argument("--fresh-per-case",type=int,default=8,help="2–20 CLI calls per case (default: 8)")
    parser.add_argument("--scratch",type=Path,help="Existing directory; only a new temporary child is used")
    opt=parser.parse_args()
    if not work_limit("query-api",opt.warm_per_case) or not work_limit("fresh-cli",opt.fresh_per_case):
        parser.error("Use 8–200 warm queries and 2–20 fresh CLI calls per case")
    if sys.platform!="linux":
        parser.error("This reference benchmark uses Linux process memory counters")
    if len(set(opt.entries))!=len(opt.entries) or len(opt.entries)>3:
        parser.error("Choose each size at most once")
    with tempfile.TemporaryDirectory(prefix="cv-play-lookup-bench-",dir=opt.scratch) as root:
        print(json.dumps(run(Path(root).resolve(),sorted(opt.entries),opt.warm_per_case,opt.fresh_per_case),indent=2))
