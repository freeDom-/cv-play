"""Build two isolated source/wheel sets and verify installed distribution.

Archive member bytes are compared rather than gzip container timestamps.
Requires pinned build frontend/backend from requirements-build.txt.
"""
from pathlib import Path
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile

ROOT=Path(__file__).resolve().parents[1]
ASSETS={"cvplay/webui/index.html","cvplay/webui/app.css","cvplay/webui/app.js"}
EPOCH="1700000000"


def run(*args,**kwargs):
    subprocess.run(args,check=True,**kwargs)


def members(path):
    if path.suffix==".whl":
        with zipfile.ZipFile(path) as archive:
            names=archive.namelist()
            if len(names)!=len(set(names)):
                raise ValueError("Duplicate wheel members")
            return {n:hashlib.sha256(archive.read(n)).hexdigest() for n in names if not n.endswith("/")}
    with tarfile.open(path,"r:gz") as archive:
        result={}
        for member in archive:
            if member.isdir():
                continue
            if not member.isfile() or member.name in result:
                raise ValueError("Unexpected source member")
            with archive.extractfile(member) as handle:
                result[member.name]=hashlib.sha256(handle.read()).hexdigest()
        return result


SMOKE="""import importlib.metadata as md
from importlib.resources import files
from tempfile import TemporaryDirectory
from pathlib import Path
from cvplay import __version__
from cvplay.app_service import Application, Server, ASSETS
import http.client
import threading
assert md.version("cv-play")==__version__
with TemporaryDirectory() as root:
    app=Application(Path(root))
    with Server(app) as server:
        thread=threading.Thread(target=server.serve_forever)
        thread.start()
        try:
            for path,(name,mime) in ASSETS.items():
                conn=http.client.HTTPConnection("127.0.0.1",server.server_port,timeout=5)
                conn.request("GET",path)
                response=conn.getresponse()
                assert response.status==200
                assert response.read()==files("cvplay").joinpath("webui",name).read_bytes()
                conn.close()
        finally:
            server.shutdown()
            thread.join()
            app.close()
print(__version__)
"""


def verify():
    env=dict(os.environ,SOURCE_DATE_EPOCH=EPOCH,PYTHONHASHSEED="0",PYTHONNOUSERSITE="1")
    env.pop("PYTHONPATH",None)
    with tempfile.TemporaryDirectory(prefix="cv-play-dist-") as work:
        work=Path(work)
        products=[]
        for index in range(2):
            # Independent clean trees, not a second build on stale egg-info.
            checkout=work/f"source-{index}"
            checkout.mkdir()
            for name in ("pyproject.toml","README.md","MANIFEST.in","requirements-build.txt"):
                shutil.copyfile(ROOT/name,checkout/name)
            for name in ("cvplay","tests","scripts"):
                shutil.copytree(ROOT/name,checkout/name,
                                ignore=shutil.ignore_patterns("__pycache__","*.pyc","*.egg-info"))
            out=work/str(index)
            run(sys.executable,"-m","build","--no-isolation","--outdir",str(out),str(checkout),env=env,cwd=work)
            wheel,=out.glob("*.whl")
            source,=out.glob("*.tar.gz")
            products.append((wheel,source))
        for first,second in zip(*products):
            if members(first)!=members(second):
                raise ValueError("Distribution member content is not reproducible")
        wheel,source=products[0]
        if not ASSETS<=members(wheel).keys():
            raise ValueError("Packaged UI assets missing")
        if not all(any(name.endswith("/"+asset) for name in members(source)) for asset in ASSETS):
            raise ValueError("Source UI assets missing")
        for index,artifact in enumerate((wheel,source)):
            venv=work/f"venv-{index}"
            run(sys.executable,"-m","venv",str(venv),env=env,cwd=work)
            bin=venv/("Scripts" if os.name=="nt" else "bin")
            python=bin/("python.exe" if os.name=="nt" else "python")
            cli=bin/("cv-play.exe" if os.name=="nt" else "cv-play")
            run(str(python),"-m","pip","install","--disable-pip-version-check",str(artifact),env=env,cwd=work)
            run(str(cli),"--help",env=env,cwd=work)
            run(str(python),"-I","-c",SMOKE,env=env,cwd=work)
        print(json.dumps({"wheel":wheel.name,"source":source.name,"member_content_reproducible":True,
                          "wheel_sha256":hashlib.sha256(wheel.read_bytes()).hexdigest(),
                          "clean_installs":2,"ui_assets":sorted(ASSETS)}))


if __name__=="__main__":
    verify()
