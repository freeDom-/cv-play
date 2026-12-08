"""Linux/WSL Docker isolation for untrusted screenshot-to-key Python tools.

The configured daemon and immutable image are trusted infrastructure. Never
mount the host or Docker socket in the container. No native-process fallback.
"""
from __future__ import annotations

import base64
from io import BytesIO
import json
import os
import re
import selectors
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

from PIL import Image

from .core import Action, MAX_FRAME_BYTES, Observation
from .storage import canonical

MAX_SOURCE = 32 * 1024
MAX_OUTPUT = 16 * 1024
# Increment whenever the isolation or execution contract changes.
RUNTIME_POLICY = "docker-screenshot-key-v3"
IMAGE_ID = re.compile(r"sha256:[0-9a-f]{64}\Z")
RUNNER = '''import json, sys
request = json.load(sys.stdin)
namespace = {"__name__": "cvplay_tool"}
try:
    exec(compile(request["source"], "<tool>", "exec"), namespace)
    key = namespace["decide"](request["frame"], tuple(request["allowed_keys"]))
    response = json.dumps({"key": key}, allow_nan=False)
except (MemoryError, OSError):
    raise
except SyntaxError:
    response = '{"candidate_error":"syntax"}'
except Exception:
    response = '{"candidate_error":"exception"}'
print(response)
'''


class CandidateError(RuntimeError):
    """A bounded candidate failure reported by an exited, cleaned container."""

    def __init__(self, code):
        if code not in ("syntax", "exception", "invalid_proposal"):
            raise ValueError("Invalid candidate error code")
        self.code = code
        super().__init__(code)


def checked_source(source: str) -> str:
    if not isinstance(source, str) or not source.strip() or len(source.encode("utf-8")) > MAX_SOURCE:
        raise ValueError("Invalid tool source size")
    # Parsing is not a security boundary. Do not execute code in the host.
    return source


def checked_keys(keys):
    if not isinstance(keys, (list, tuple)) or not 1 <= len(keys) <= 64:
        raise ValueError("Expected 1–64 authorized keys")
    result = tuple(Action(key).key for key in keys)
    if len(set(result)) != len(result) or "f12" in result:
        raise ValueError("Duplicate or reserved key")
    return result


def load_frame(path: Path) -> Observation:
    with path.open("rb") as fp:
        raw = fp.read(MAX_FRAME_BYTES + 1)
    if len(raw) > MAX_FRAME_BYTES:
        raise ValueError("Frame exceeds size limit")
    with Image.open(BytesIO(raw)) as im:
        if im.format != "PNG" or not 1 <= im.width <= 1280 or not 1 <= im.height <= 960:
            raise ValueError("Expected PNG within 1280×960")
        return Observation.from_image(im)


def frame_data(observation):
    if len(observation.png) > MAX_FRAME_BYTES:
        raise ValueError("Frame exceeds size limit")
    with Image.open(BytesIO(observation.png)) as im:
        if im.format != "PNG" or not 1 <= im.width <= 1280 or not 1 <= im.height <= 960:
            raise ValueError("Invalid frame dimensions")
        rgb = base64.b64encode(im.convert("RGB").tobytes()).decode("ascii")
        return dict(width=im.width, height=im.height, rgb=rgb)


def payload(source, observation, keys):
    return canonical(dict(source=checked_source(source), frame=frame_data(observation), allowed_keys=checked_keys(keys))).encode()


def parse_proposal(output, keys):
    keys = checked_keys(keys)
    obj = json.loads(output)
    if not isinstance(obj, dict) or set(obj) != {"key"}:
        raise ValueError("Invalid tool output")
    if obj["key"] is None:
        return None
    action = Action(obj["key"])
    if action.key not in keys:
        raise ValueError("Tool proposed unauthorized key")
    return action


def bounded_process(command, data, timeout, *, env):
    """Drain both pipes with a single bounded nonblocking Linux event loop."""
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, env=env) as proc, selectors.DefaultSelector() as sel:
        deadline = time.monotonic() + timeout
        outputs = {"stdout": bytearray(), "stderr": bytearray()}
        pos = 0
        for name in ("stdin", "stdout", "stderr"):
            pipe = getattr(proc, name)
            os.set_blocking(pipe.fileno(), False)
            sel.register(pipe, selectors.EVENT_WRITE if name == "stdin" else selectors.EVENT_READ, name)
        try:
            while sel.get_map():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("Tool execution deadline exceeded")
                for key, _ in sel.select(remaining):
                    pipe, name = key.fileobj, key.data
                    if name == "stdin":
                        try:
                            pos += os.write(pipe.fileno(), data[pos:pos + 65536])
                        except BrokenPipeError:
                            pos = len(data)
                        if pos == len(data):
                            sel.unregister(pipe)
                            pipe.close()
                    else:
                        chunk = os.read(pipe.fileno(), 4096)
                        if not chunk:
                            sel.unregister(pipe)
                            pipe.close()
                        else:
                            outputs[name].extend(chunk)
                            if sum(map(len, outputs.values())) > MAX_OUTPUT:
                                raise RuntimeError("Tool output limit exceeded")
            if proc.wait(timeout=max(0, deadline - time.monotonic())) != 0:
                raise RuntimeError("Tool process failed")
            if outputs["stderr"]:
                raise RuntimeError("Tool emitted unexpected diagnostic output")
            return bytes(outputs["stdout"])
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()


class DockerSandbox:
    def __init__(self, image: str, *, timeout=10.0):
        if not isinstance(image, str) or not IMAGE_ID.fullmatch(image):
            raise ValueError("Use a trusted local immutable sha256 image ID")
        if not 1 <= timeout <= 30:
            raise ValueError("Invalid tool timeout")
        if sys.platform != "linux" or not Path("/var/run/docker.sock").is_socket():
            raise RuntimeError("Local Linux Docker isolation unavailable; no fallback")
        binary = shutil.which("docker")
        if not binary:
            raise RuntimeError("Docker CLI unavailable; no fallback")
        self.image, self.timeout = image, timeout
        # Docker can otherwise read default client config (including proxy
        # credentials) even with a scrubbed environment. Use a private empty config.
        self._config = tempfile.TemporaryDirectory(prefix="cvplay-docker-")
        self.command = [os.path.abspath(binary), "--config", self._config.name, "--host", "unix:///var/run/docker.sock"]
        self.env = {"PATH": os.defpath, "LANG": "C.UTF-8", "HOME": self._config.name}
        self._poisoned = False
        capabilities = json.loads(self._control("info", "--format", "{{json .}}"))
        if (capabilities.get("OSType") != "linux" or
                not all(capabilities.get(k) is True for k in ("MemoryLimit", "SwapLimit", "CpuCfsQuota", "PidsLimit")) or
                "name=seccomp,profile=builtin" not in capabilities.get("SecurityOptions", [])):
            raise RuntimeError("Docker resource limits or default seccomp unavailable; no fallback")
        info = self._control("image", "inspect", "--format", "{{json .}}", image)
        config = json.loads(info)
        if config.get("Id") != image or config.get("Config", {}).get("Volumes"):
            raise RuntimeError("Unexpected image identity or image-declared volumes")

    def _control(self, *args):
        result = subprocess.run(self.command + list(args), env=self.env, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, timeout=15, check=False)
        if result.returncode:
            raise RuntimeError("Docker control operation failed: " + args[0])
        return result.stdout

    def create_args(self, name):
        return ["create", "--name", name, "--interactive", "--pull=never", "--network=none",
                "--read-only", "--ipc=none", "--cap-drop=ALL", "--security-opt=no-new-privileges:true",
                "--user=65534:65534", "--pids-limit=16", "--memory=128m", "--memory-swap=128m",
                "--cpus=1", "--ulimit=cpu=2:2", "--ulimit=nofile=64:64", "--ulimit=core=0:0",
                "--log-driver=none", "--label=cvplay.sandbox=1", "--no-healthcheck", "--restart=no", "--workdir=/",
                "--entrypoint=python", self.image, "-I", "-S", "-B", "-u", "-c", RUNNER]

    def propose(self, source, observation, keys):
        output = self._execute(payload(source, observation, keys))
        try:
            return parse_proposal(output, keys)
        except (ValueError, RecursionError):
            raise CandidateError("invalid_proposal") from None

    def _execute(self, data):
        if self._poisoned:
            raise RuntimeError("Sandbox cleanup uncertain; inspect abandoned containers before retrying")
        name = "cvplay-tool-" + uuid.uuid4().hex
        # Creation can time out after the daemon has created the container.
        # Attempt cleanup even then; a failed create is never followed by start.
        try:
            self._control(*self.create_args(name))
            output = bounded_process(self.command + ["start", "-a", "-i", name], data, self.timeout, env=self.env)
            # Docker attach status is not a substitute for checking the container exit code.
            if self._control("inspect", "--format", "{{.State.ExitCode}}", name).strip() != b"0":
                raise RuntimeError("Tool container failed")
            try:
                response = json.loads(output)
                if isinstance(response, dict) and set(response) == {"candidate_error"}:
                    if response["candidate_error"] in ("syntax", "exception"):
                        raise CandidateError(response["candidate_error"])
                return output
            except (ValueError, RecursionError):
                raise CandidateError("invalid_proposal") from None
        finally:
            try:
                self._control("rm", "-f", name)
            except BaseException:
                self._poisoned = True
                raise RuntimeError(f"Sandbox cleanup uncertain for {name}; inspect Docker before retrying") from None
