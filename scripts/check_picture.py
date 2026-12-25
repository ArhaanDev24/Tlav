"""Does this picture engine really make a picture, and how fast?

    python3 scripts/check_picture.py PATH/TO/sd-server [--size 256] [--out picture.png] [-- more engine options]

Uses SD-Turbo as Tlav does (downloaded into TLAV_HOME) and the same seed every time, so two engines, or two settings, can
be compared. The workflows that build Tlav's engines run it before anything is published."""
import argparse
import base64
import json
import re
import socket
import struct
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def main() -> None:
    own = sys.argv[1:]
    more = own[own.index("--") + 1:] if "--" in own else []
    a = argparse.ArgumentParser()
    a.add_argument("exe")
    a.add_argument("--size", type=int, default=256)
    a.add_argument("--out")
    a.add_argument("--limit", type=float, default=900)
    a = a.parse_args(own[:own.index("--")] if "--" in own else own)
    from tlav import hardware, media
    m = media.by_id("sd-turbo")
    media.download(m)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    with tempfile.TemporaryDirectory() as tmp:
        page, log = Path(tmp) / "page.html", Path(tmp) / "log.txt"
        page.write_text("Tlav's page")
        with open(log, "w") as f:
            p = subprocess.Popen([a.exe] + media.engine_args(m, hardware.detect(), page, "127.0.0.1", port) + more, stdout=f, stderr=f)

        def call(path, body=None):
            r = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=json.dumps(body).encode() if body else None,
                                       headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(r, timeout=60) as f:
                return f.read()
        try:
            began = time.time()
            while True:
                if p.poll() is not None or time.time() - began > 300:
                    raise SystemExit(f"the engine didn't start (code {p.poll()})\n" + log.read_text(errors="replace")[-1500:])
                try:
                    assert b"Tlav's page" in call("/")
                    break
                except OSError:
                    time.sleep(.3)
            job = json.loads(call("/sdcpp/v1/img_gen", {"prompt": "a red fox in the snow", "width": a.size, "height": a.size, "seed": 1,
                                                        "output_format": "png", "sample_params": {"sample_steps": 1, "sample_method": "euler",
                                                                                                  "guidance": {"txt_cfg": 1.0}}}))
            began, png = time.time(), b""
            while not png:
                if time.time() - began > a.limit:
                    raise SystemExit(f"no picture in {a.limit:.0f} s")
                text = call(f"/sdcpp/v1/jobs/{job['id']}").decode()
                if '"failed"' in text or p.poll() is not None:
                    raise SystemExit("it failed: " + text[:400] + log.read_text(errors="replace")[-1500:])
                png = next((base64.b64decode(x) for x in re.findall(r'"([A-Za-z0-9+/=]{2000,})"', text)), b"")
                time.sleep(.1)
            took = time.time() - began
        finally:
            p.kill()
            p.wait()
    if png[:4] != b"\x89PNG" or struct.unpack(">II", png[16:24]) != (a.size, a.size) or len(png) < a.size ** 2 / 4:
        raise SystemExit(f"that isn't a real picture ({len(png)} bytes)")
    if a.out:
        Path(a.out).write_bytes(png)
    print(f"a real {a.size}x{a.size} picture in {took:.1f} s ({len(png) // 1024} KB)")


if __name__ == "__main__":
    main()
