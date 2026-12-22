"""Start one RustingStrata test server in the foreground with a fresh local profile."""

import argparse
import http.client
import json
import os
import secrets
import socket
import subprocess
import sys
import time
from pathlib import Path

from replay import GROUPS, flags


def cap_windows(proc, mib):
    """Set a hard maximum only on this invocation's own server process."""
    import ctypes as ct

    library = ct.WinDLL("kernel32", use_last_error=True)
    size = ct.c_size_t
    word = ct.c_uint32
    handle = ct.c_void_p(int(proc._handle))
    low, high, bits = size(), size(), word()

    def check(rc):
        if not rc:
            raise ct.WinError(ct.get_last_error())

    def inspect():
        check(
            library.GetProcessWorkingSetSizeEx(
                handle, ct.byref(low), ct.byref(high), ct.byref(bits)
            )
        )

    inspect()
    limit = mib * 1024 * 1024
    check(library.SetProcessWorkingSetSizeEx(handle, low, size(limit), word(4)))
    inspect()
    if not bits.value & 4 or high.value != limit:
        raise RuntimeError("working set check failed")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("group", choices=GROUPS)
    for opt in ("engine", "model", "vision", "profile"):
        p.add_argument("--" + opt, type=Path, required=True)
    p.add_argument("--port", type=int, default=18983)
    p.add_argument("--auto", action="store_true")
    p.add_argument("--ple", action="store_true")
    p.add_argument("--split", choices=["80,20", "75,25", "85,15", "92,8"])
    p.add_argument(
        "--start", action="store_true", help="run instead of previewing the flags"
    )
    p.add_argument(
        "--measure", type=Path, help="run the local client, then stop this server"
    )
    p.add_argument("--power", type=Path, help="optional power.py sample file")
    p.add_argument(
        "--bounded",
        action="store_true",
        help="Windows only, use the 11776 MiB working set trial profile",
    )
    a = p.parse_args()
    if a.bounded and (os.name != "nt" or not a.measure):
        p.error("--bounded needs Windows and --measure")
    if not 1024 <= a.port <= 65535:
        p.error("invalid port")
    mods, args = flags(a)
    print("Engine options", args, "Environment", mods, flush=True)
    if not a.start and not a.measure:
        return
    if not a.measure and not os.environ.get("STRATA_API_KEY"):
        p.error("set a fresh STRATA_API_KEY in the environment")
    for path in [a.model, a.engine, a.vision]:
        if not path.is_file():
            p.error("missing engine or weights")
    root = a.profile.resolve()
    root.mkdir(exist_ok=False, parents=True)
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.upper().startswith("STRATA_")
        or k.upper() in ("STRATA_API_KEY", "STRATA_NVRTC")
    }
    env.update({k: v for k, v in mods.items() if v is not None})
    for field in ("APPDATA", "LOCALAPPDATA", "CUDA_CACHE_PATH", "TEMP"):
        target = root / field
        target.mkdir()
        env[field] = str(target)
    env.update(
        STRATA_NO_UPDATE_CHECK="1",
        HOME=str(root),
        USERPROFILE=str(root),
        TMP=env["TEMP"],
        NO_PROXY="127.0.0.1,localhost",
        NO_COLOR="1",
    )
    args[args.index("MODEL.gguf")] = str(a.model.resolve())
    args[args.index("VISION.gguf")] = str(a.vision.resolve())
    cmd = [str(a.engine.resolve()), *args]
    with socket.socket() as s:
        s.bind(("127.0.0.1", a.port))
    if not a.measure:
        raise SystemExit(subprocess.call(cmd, env=env, cwd=root))
    if a.measure.exists():
        p.error("use a new measurement folder")
    env["STRATA_API_KEY"] = secrets.token_urlsafe(32)

    def api(method, path):
        conn = http.client.HTTPConnection(
            "127.0.0.1", a.port, timeout=30 if method == "POST" else 2
        )
        try:
            conn.request(
                method,
                path,
                body=b"{}" if method == "POST" else None,
                headers={
                    "Authorization": "Bearer " + env["STRATA_API_KEY"],
                    "Content-Type": "application/json",
                },
            )
            response = conn.getresponse()
            if response.status != 200:
                raise RuntimeError("server HTTP status " + str(response.status))
            return json.loads(response.read())
        finally:
            conn.close()

    proc = subprocess.Popen(cmd, env=env, cwd=root)
    ready = False
    try:
        if a.bounded:
            cap_windows(proc, 11776)
        deadline = time.monotonic() + 650
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                raise RuntimeError("server exited during startup")
            try:
                state = api("GET", "/health")
                if state.get("status") == "ok" and not state.get("unloaded"):
                    ready = True
                    break
            except (OSError, http.client.HTTPException):
                pass
            time.sleep(0.5)
        if not ready:
            raise TimeoutError("server readiness")
        actual = api("GET", "/api/models")["options"]
        for k in (
            "ctx",
            "threads",
            "chunk",
            "mtp",
            "parallel",
            "cache-ram",
            "auto-unload",
        ):
            if actual[k.replace("-", "_")] != int(args[args.index("--" + k) + 1]):
                raise ValueError("unexpected " + k)
        if (
            actual.get("device") != "0,1"
            or not actual.get("gpu")
            or not actual.get("mmproj_used")
        ):
            raise ValueError("unexpected device or projector")
        client = [
            sys.executable,
            "-B",
            "-X",
            "utf8",
            str(Path(__file__).with_name("replay.py")),
            a.group,
            "--port",
            str(a.port),
            "--run",
            "--out",
            str(a.measure.resolve()),
        ]
        if a.auto:
            client.append("--auto")
        if a.ple:
            client.append("--ple")
        if a.split:
            client.extend(["--split", a.split])
        if a.power:
            client.extend(["--power", str(a.power.resolve())])
        client_env = dict(os.environ, STRATA_API_KEY=env["STRATA_API_KEY"])
        if a.bounded:
            for field in (
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS",
                "RAYON_NUM_THREADS",
            ):
                client_env[field] = "1"
        subprocess.run(client, check=True, env=client_env, cwd=root)
    finally:
        if proc.poll() is None:
            try:
                if ready:
                    api("POST", "/api/unload")
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()


if __name__ == "__main__":
    main()
