"""Locate or install the llama.cpp runtime.

Search order: $TLAV_LLAMA_BIN, ~/.tlav/runtime (installed by Tlav), $PATH
(e.g. `brew install llama.cpp`). Installing prefers building from source with
flags tuned for *this* CPU (GGML_NATIVE picks up AVX/AVX2/FMA/F16C), which is
also the only reliable option on old macOS versions that prebuilt binaries no
longer support. Linux/Windows can use prebuilt releases instead.
"""

import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import Dict, List, Optional

from . import config
from .hardware import Hardware

TOOLS = ["llama-server", "llama-cli", "llama-quantize", "llama-perplexity", "llama-bench", "llama-imatrix",
         "rpc-server"]
# Upstream renamed some binaries over time; accept every known name.
ALIASES = {"rpc-server": ["rpc-server", "ggml-rpc-server"]}
REPO = "ggml-org/llama.cpp"
EXE = ".exe" if os.name == "nt" else ""
# Every Tlav install uses this exact llama.cpp release, so computers set up on different days can
# still share a model (a cluster needs identical engine builds). Tested with every model Tlav picks.
# TLAV_LLAMA_TAG=latest takes the newest release instead (for a brand-new model architecture).
PINNED_TAG = "b12791"


def llama_tag() -> str:
    return os.environ.get("TLAV_LLAMA_TAG", PINNED_TAG)


class RuntimeMissing(RuntimeError):
    pass


# Set by the setup screen to show what's happening in its step line; plain prints otherwise.
STATUS = None


def _say(text: str) -> None:
    if STATUS:
        STATUS(text)
    else:
        print(text)


def _fetch(url: str, dest: Path, what: str) -> None:
    """Download with a live progress bar in the step line."""
    import time
    from . import ui
    req = urllib.request.Request(url, headers={"User-Agent": "tlav"})
    with urllib.request.urlopen(req, timeout=60) as r, open(dest, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        done, t0, last = 0, time.time(), 0.0
        while True:
            chunk = r.read(1 << 16)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            now = time.time()
            if STATUS and total and now - last > 0.2:
                last = now
                STATUS(ui.bar_line("", done, total, done / max(now - t0, 1e-6)).strip())
    if total and done != total:
        dest.unlink(missing_ok=True)
        raise ConnectionError(f"The download of the {what} stopped part way ({done / 1024 ** 2:.0f} of "
                              f"{total / 1024 ** 2:.0f} MB). Check the connection and run the same command again.")
    if not STATUS:
        print(f"  {what}: {done / 1024 ** 2:.0f} MB")


def _run_build(cmd: List[str], log: Path, step: str) -> None:
    """Run a build command with its output in a log file; show its progress as a percentage."""
    with open(log, "a", encoding="utf-8", errors="replace") as out:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                errors="replace", bufsize=1)
        for line in proc.stdout:
            out.write(line)
            m = re.search(r"\[\s*(\d+)%\]", line)
            if m and STATUS:
                STATUS(f"{step} · {m.group(1)}%  (one time only)")
        proc.wait()
    if proc.returncode != 0:
        tail = log.read_text(encoding="utf-8", errors="replace").splitlines()[-6:]
        raise RuntimeError("Building the AI engine failed:\n  " + "\n  ".join(tail) + f"\n  Full log: {log}")


def _bin_dirs() -> List[Path]:
    dirs = []
    if os.environ.get("TLAV_LLAMA_BIN"):
        dirs.append(Path(os.environ["TLAV_LLAMA_BIN"]))
    saved = config.load_state().get("runtime_bin")
    if saved:
        dirs.append(Path(saved))
    dirs.append(config.runtime_dir() / "bin")
    return dirs


def find(tool: str) -> Optional[str]:
    names = ALIASES.get(tool, [tool])
    for d in _bin_dirs():
        for n in names:
            p = d / (n + EXE)
            if p.exists():
                return str(p)
    for n in names:
        w = shutil.which(n)
        if w:
            return w
    return None


def require(tool: str) -> str:
    p = find(tool)
    if not p:
        raise RuntimeMissing(f"'{tool}' not found. Run `tlav install-runtime` first.")
    return p


_HELP_CACHE: Dict[str, str] = {}


def help_text(tool: str) -> str:
    """`tool --help` output (cached), used to adapt to the installed llama.cpp version."""
    if tool not in _HELP_CACHE:
        exe = find(tool)
        text = ""
        if exe:
            try:
                res = subprocess.run([exe, "--help"], capture_output=True, text=True, timeout=30)
                text = res.stdout + res.stderr
            except (OSError, subprocess.SubprocessError):
                pass
        _HELP_CACHE[tool] = text
    return _HELP_CACHE[tool]


_ENGINE: Optional[str] = None


def engine_version() -> str:
    """The installed llama.cpp build (its git commit), e.g. '8c64180'; '' if unknown.
    Computers in a cluster must run the same build: the network protocol changes between them."""
    global _ENGINE
    if _ENGINE is None:
        _ENGINE = ""
        exe = find("llama-server") or find("llama-cli")
        if exe:
            try:
                out = subprocess.run([exe, "--version"], capture_output=True, text=True, timeout=20)
                m = re.search(r"commit\s+([0-9a-f]{6,})", out.stdout + out.stderr)
                _ENGINE = m.group(1) if m else ""
            except (OSError, subprocess.SubprocessError):
                pass
    return _ENGINE


def status() -> Dict[str, Optional[str]]:
    return {t: find(t) for t in TOOLS}


def cmake_flags(hw: Hardware) -> List[str]:
    flags = ["-DCMAKE_BUILD_TYPE=Release", "-DLLAMA_CURL=OFF", "-DBUILD_SHARED_LIBS=OFF",
             "-DLLAMA_BUILD_TESTS=OFF", "-DLLAMA_BUILD_EXAMPLES=OFF", "-DGGML_NATIVE=ON",
             "-DGGML_RPC=ON"]  # RPC lets several machines share one model (tlav worker / cluster)
    if hw.os_name == "macOS":
        flags.append("-DGGML_METAL=" + ("ON" if hw.arch == "arm64" else "OFF"))
        if hw.arch != "arm64":
            flags.append("-DGGML_BLAS=OFF")  # Accelerate on old macOS is slower than ggml's AVX2 kernels
    if hw.gpu == "cuda" and shutil.which("nvcc"):
        flags.append("-DGGML_CUDA=ON")
    return flags


def _ensure_cmake() -> str:
    c = shutil.which("cmake")
    if c:
        return c
    _say("installing the build tool (cmake)")
    # Tlav runs in its own Python environment, where pip refuses --user (that's what broke this
    # on Windows); outside one, --user avoids needing administrator rights.
    in_venv = sys.prefix != getattr(sys, "base_prefix", sys.prefix)
    cmd = [sys.executable, "-m", "pip", "install", "--quiet", "--disable-pip-version-check"] + \
          ([] if in_venv else ["--user"]) + ["cmake"]
    try:
        subprocess.check_call(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except subprocess.CalledProcessError:
        raise RuntimeError("couldn't install the build tool (cmake). Check the internet connection, "
                           "or install CMake from cmake.org, then run the same command again") from None
    c = shutil.which("cmake")
    if c:
        return c
    return str(Path(sys.executable).parent / "cmake")


def _fetch_source(dest: Path) -> Path:
    tag = llama_tag()
    src = dest / "llama.cpp"
    marker = src / ".tlav-tag"
    if src.exists():
        if marker.exists() and marker.read_text().strip() == tag:
            return src
        shutil.rmtree(src, ignore_errors=True)      # another version (or a half-finished download)
    if shutil.which("git"):
        cmd = ["git", "clone", "--quiet", "--depth", "1"] + ([] if tag == "latest" else ["--branch", tag])
        try:
            subprocess.check_call(cmd + [f"https://github.com/{REPO}", str(src)],
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except subprocess.CalledProcessError:
            shutil.rmtree(src, ignore_errors=True)
            raise ConnectionError("Couldn't download the AI engine (no internet?). Tlav needs the internet once to get "
                                  "it; check the connection and run the same command again.") from None
    else:
        ref = "heads/master" if tag == "latest" else f"tags/{tag}"
        tgz = dest / "llama.tar.gz"
        urllib.request.urlretrieve(f"https://codeload.github.com/{REPO}/tar.gz/refs/{ref}", tgz)
        with tarfile.open(tgz) as t:
            top = t.getnames()[0].split("/")[0]
            _untar(t, dest)
        tgz.unlink()
        (dest / top).rename(src)
    marker.write_text(tag)
    return src


def _untar(t: tarfile.TarFile, dest: Path) -> None:
    """Unpack, refusing entries that point outside the folder (Python's safe filter, where it has one)."""
    if hasattr(tarfile, "data_filter"):
        t.extractall(dest, filter="data")
    else:
        t.extractall(dest)


def _target_name(src: Path, tool: str) -> str:
    """CMake target for a tool in this llama.cpp checkout (handles upstream renames)."""
    if tool == "rpc-server":
        cm = src / "tools" / "rpc" / "CMakeLists.txt"
        if cm.exists():
            m = re.search(r"set\(TARGET\s+([\w-]+)\)", cm.read_text())
            if m:
                return m.group(1)
    return tool


def build_jobs(hw: Hardware) -> int:
    """Parallel compile jobs: one per core, but each needs ~1.5 GB of free memory (the engines have
    some very large source files); more would make the computer run out of memory mid-build."""
    try:
        from .hardware import detect
        free = detect().ram_available_gb or hw.ram_available_gb
    except Exception:  # noqa: BLE001
        free = hw.ram_available_gb
    by_memory = int(free / 1.5) if free else hw.logical_cores
    return max(1, min(hw.logical_cores or 1, by_memory))


def build_from_source(hw: Hardware, jobs: Optional[int] = None) -> Path:
    rt = config.runtime_dir()
    _say("getting the AI engine's source code")
    src = _fetch_source(rt)
    cmake = _ensure_cmake()
    build = src / "build"
    log = rt / "build.log"
    log.write_text("")
    _say("preparing to build it for this processor")
    _run_build([cmake, "-S", str(src), "-B", str(build)] + cmake_flags(hw), log, "preparing")
    jobs = jobs or build_jobs(hw)
    targets = [_target_name(src, t) for t in TOOLS]
    _say("building it for this processor, one time only (5-15 minutes)")
    _run_build([cmake, "--build", str(build), "--config", "Release", "-j", str(jobs), "--target"] + targets,
               log, "building it for this processor")
    out = rt / "bin"
    out.mkdir(exist_ok=True)
    for t in targets:
        for cand in (build / "bin" / (t + EXE), build / "bin" / "Release" / (t + EXE)):
            if cand.exists():
                shutil.copy2(cand, out / cand.name)
    config.save_state(runtime_bin=str(out), runtime_source="source:" + llama_tag(),
                      runtime_gpu="-DGGML_CUDA=ON" in cmake_flags(hw) or (hw.os_name == "macOS" and hw.arch == "arm64"))
    return out


def _asset_keywords(hw: Hardware) -> Optional[List[str]]:
    # With a graphics card in use: the Vulkan build (NVIDIA, AMD and Intel cards; it also runs on the
    # processor alone). Otherwise the plain processor build.
    if hw.os_name == "Linux" and hw.arch == "x86_64":
        return ["bin-ubuntu-vulkan-x64"] if hw.uses_gpu else ["bin-ubuntu-x64"]
    if hw.os_name == "Windows" and hw.arch == "x86_64":
        return ["bin-win-vulkan-x64"] if hw.uses_gpu else ["bin-win-cpu-x64", "bin-win-avx2-x64"]
    if hw.os_name == "macOS" and hw.arch == "arm64":
        return ["bin-macos-arm64"]
    return None  # Intel macOS and others: build from source


def _release_assets(tag: str, keys: List[str]) -> List[tuple]:
    """(name, url) candidates for this platform: straight from the pinned release, no API call."""
    if tag == "latest":
        req = urllib.request.Request(f"https://api.github.com/repos/{REPO}/releases/latest",
                                     headers={"User-Agent": "tlav", "Accept": "application/vnd.github+json"})
        with urllib.request.urlopen(req, timeout=30) as r:
            release = json.load(r)
        return [(a["name"], a["browser_download_url"]) for k in keys for a in release.get("assets", [])
                if k in a["name"] and a["name"].endswith((".zip", ".tar.gz"))]
    return [(f"llama-{tag}-{k}{ext}", f"https://github.com/{REPO}/releases/download/{tag}/llama-{tag}-{k}{ext}")
            for k in keys for ext in (".tar.gz", ".zip")]


def install_prebuilt(hw: Hardware) -> Optional[Path]:
    keys = _asset_keywords(hw)
    if not keys:
        return None
    import urllib.error
    tag = llama_tag()
    rt = config.runtime_dir()
    archive = None
    for name, url in _release_assets(tag, keys):
        dest = rt / name
        try:
            _say("downloading the ready-made AI engine")
            _fetch(url, dest, "AI engine")
            archive = dest
            break
        except urllib.error.HTTPError as e:
            dest.unlink(missing_ok=True)
            if e.code != 404:
                raise
    if not archive:
        return None
    _say("unpacking the AI engine")
    release = {"tag_name": tag}
    target = rt / "prebuilt"
    shutil.rmtree(target, ignore_errors=True)
    if archive.name.endswith(".zip"):
        with zipfile.ZipFile(archive) as z:
            z.extractall(target)
    else:
        with tarfile.open(archive) as t:
            _untar(t, target)
    archive.unlink()
    server = next(target.rglob("llama-server" + EXE), None)
    if not server:
        return None
    for p in server.parent.iterdir():
        if p.is_file() and os.name != "nt":
            p.chmod(p.stat().st_mode | 0o111)
    config.save_state(runtime_bin=str(server.parent), runtime_source="prebuilt:" + release.get("tag_name", ""),
                      runtime_gpu=hw.uses_gpu)
    return server.parent


def install(hw: Hardware, prefer: str = "auto") -> Path:
    if prefer in ("auto", "prebuilt"):
        try:
            p = install_prebuilt(hw)
            if p:
                return p
        except Exception as e:  # network/API problems: fall back to building
            why = "no connection" if isinstance(e, (OSError, urllib.error.URLError)) else str(e)[:60]
            _say(f"couldn't get the ready-made engine ({why}); building it here instead")
        if prefer == "prebuilt":
            raise RuntimeMissing("No prebuilt llama.cpp for this platform.")
    return build_from_source(hw)


def needs_gpu_engine(hw: Hardware) -> bool:
    """The graphics card is to be used, but the installed engine can only use the processor."""
    return hw.uses_gpu and bool(find("llama-server")) and not config.load_state().get("runtime_gpu")


def platform_note(hw: Hardware) -> str:
    if hw.os_name == "macOS" and hw.arch == "x86_64":
        return ("Intel Mac: Tlav builds llama.cpp from source with AVX2 and Metal disabled. "
                "You need Apple's command line tools: run `xcode-select --install` once.")
    return ""
