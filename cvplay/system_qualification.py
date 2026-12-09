"""Bounded local qualification diagnostics, no input or external network."""
import http.client
import json
import math
from statistics import median
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import time

from .app_service import Application,Server
from .capture_stream import capture_demo


def _latency(values):
    ordered=sorted(values)
    return dict(samples=len(ordered),minimum_ms=ordered[0],
                median_ms=median(ordered),
                p95_ms=ordered[math.ceil(.95*len(ordered))-1],
                maximum_ms=ordered[-1])


def qualify_system(*,requests=12,frames=12):
    if (type(requests) is not int or not 1<=requests<=100 or
            type(frames) is not int or not 1<=frames<=100):
        raise ValueError("Invalid system qualification budget")
    timings=[]
    checks={}
    with TemporaryDirectory(prefix="cv-play-system-") as root:
        app=Application(Path(root))
        with Server(app) as server:
            thread=threading.Thread(target=server.serve_forever)
            thread.start()
            def get(path,authorized=True,extra=None):
                connection=http.client.HTTPConnection("127.0.0.1",server.server_port,timeout=5)
                headers={"Authorization":"Bearer "+server.token} if authorized else {}
                headers.update(extra or {})
                started=time.monotonic()
                try:
                    connection.request("GET",path,headers=headers)
                    response=connection.getresponse()
                    raw=response.read()
                    return response.status,raw,response.headers,(time.monotonic()-started)*1000
                finally:
                    connection.close()
            try:
                checks["missing_token_rejected"]=get("/api/v1/status",False)[0]==401
                checks["foreign_host_rejected"]=get("/api/v1/status",extra={"Host":"invalid.example"})[0]==403
                checks["foreign_origin_rejected"]=get("/api/v1/status",extra={"Origin":"http://invalid.example"})[0]==403
                status,_,headers,_=get("/",False)
                checks["local_ui_security_headers"]=(status==200 and headers.get("X-Frame-Options")=="DENY" and
                                                     headers.get("Cache-Control")=="no-store" and
                                                     "frame-ancestors 'none'" in headers.get("Content-Security-Policy",""))
                for _ in range(requests):
                    status,raw,_,elapsed=get("/api/v1/status")
                    if status!=200 or json.loads(raw)["api_version"]!=1:
                        raise RuntimeError("Local API diagnostic failed")
                    timings.append(elapsed)
            finally:
                server.shutdown()
                thread.join()
                app.close()
    capture=capture_demo(interval_ms=20,max_frames=frames,seconds=10)
    checks["bounded_capture"]=(capture["captures"]==frames and capture["retained_frames"]<=1 and
                              capture["closed"] and not capture["failed"] and capture["actions"]==0 and
                              capture["model_calls"]==0)
    return dict(schema_version=1,checks=checks,passed=all(checks.values()),
                api_latency=_latency(timings),capture=capture,
                native_hardware_verified=False,gpu_verified=False,
                performance_thresholds_enforced=False)
