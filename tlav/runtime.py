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
PINNED_TAG = "b12974"


def llama_tag() -> str:
    return os.environ.get("TLAV_LLAMA_TAG", PINNED_TAG)


class RuntimeMissing(RuntimeError):
    pass


class EngineBlocked(RuntimeError):
    """Windows refused to start one of Tlav's engine programs (they aren't signed)."""


# Windows' own error numbers: App Control / Smart App Control, and AppLocker / Software Restriction
_BLOCK_CODES = (4551, 1260)


def blocked_by_windows(e: BaseException) -> bool:
    """True when Windows refused to start a program because of an app-control policy (Smart App
    Control on Windows 11, or a company's App Control / AppLocker rules), not because it's broken."""
    if not isinstance(e, OSError) or isinstance(e, FileNotFoundError):
        return False
    try:
        code = getattr(e, "winerror", None)
    except Exception:           # noqa: BLE001 - e.g. Python 3.8's HTTPError without a body raises KeyError
        code = None
    if code in _BLOCK_CODES:
        return True
    text = str(e).lower()
    return "application control policy" in text or "blocked by group policy" in text


def blocked_message(program: str) -> str:
    name = Path(str(program)).name if program else ""
    folder = config.runtime_dir()
    return (f"Windows blocked Tlav's AI engine{f' ({name})' if name else ''}. This PC only lets signed programs run (Smart App "
            "Control, or your organisation's app-control policy), and Tlav's engines aren't signed.\n"
            "  On your own PC: Windows Security > App & browser control > Smart App Control settings > Off, "
            "then run  tlav  again. (On some Windows versions it can't be turned back on without resetting "
            "Windows, so decide if that's OK for you.)\n"
            f"  On a work or school PC: ask IT to allow the programs in {folder}.")


def check_not_blocked(e: BaseException, program) -> None:
    """Raise EngineBlocked (plain words, no fallbacks) when `e` is Windows blocking `program`."""
    if blocked_by_windows(e):
        raise EngineBlocked(blocked_message(program)) from e


# Set by the setup screen to show what's happening in its step line; plain prints otherwise.
STATUS = None


def _say(text: str) -> None:
    if STATUS:
        STATUS(text)
    else:
        print(text)


_DIGESTS: Dict[str, Dict[str, str]] = {}


def release_digest(url: str) -> Optional[str]:
    """The SHA-256 GitHub lists for a release file (None when it can't say: offline, rate-limited, an
    older release without one, or not a GitHub release at all)."""
    m = re.match(r"https://github\.com/([^/]+/[^/]+)/releases/download/([^/]+)/([^/?#]+)$", url)
    if not m:
        return None
    repo, tag, name = m.groups()
    key = f"{repo}@{tag}"
    if key not in _DIGESTS:
        try:
            req = urllib.request.Request(f"https://api.github.com/repos/{repo}/releases/tags/{tag}",
                                         headers={"User-Agent": "tlav", "Accept": "application/vnd.github+json"})
            with urllib.request.urlopen(req, timeout=15) as r:
                _DIGESTS[key] = {a["name"]: a.get("digest") or "" for a in json.load(r).get("assets", [])}
        except Exception:  # noqa: BLE001 - the check is a bonus: without it, the download is used as before
            _DIGESTS[key] = {}
    digest = _DIGESTS[key].get(name, "")
    return digest.split(":", 1)[1].lower() if digest.startswith("sha256:") else None


def _fetch(url: str, dest: Path, what: str) -> None:
    """Download, trying again when the connection drops: giving up at the first hiccup made Tlav build the engine
    from source instead, hours of work on an old computer."""
    import http.client
    import time
    for wait in (2, 5, None):
        try:
            return _fetch_once(url, dest, what)
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503, 504) or wait is None:
                raise
        except (OSError, http.client.HTTPException) as e:
            if wait is None or getattr(e, "errno", None) == 28:          # 28: the disk is full
                raise
        _say(f"the download of the {what} stopped; trying again")
        time.sleep(wait)


def _fetch_once(url: str, dest: Path, what: str) -> None:
    """One try, with a live progress bar in the step line, checked against the SHA-256 GitHub lists."""
    import hashlib
    import time
    from . import ui
    req = urllib.request.Request(url, headers={"User-Agent": "tlav"})
    h = hashlib.sha256()
    with urllib.request.urlopen(req, timeout=60) as r, open(dest, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        done, t0, last = 0, time.time(), 0.0
        while True:
            chunk = r.read(1 << 16)
            if not chunk:
                break
            f.write(chunk)
            h.update(chunk)
            done += len(chunk)
            now = time.time()
            if STATUS and total and now - last > 0.2:
                last = now
                STATUS(ui.bar_line("", done, total, done / max(now - t0, 1e-6)).strip())
    if total and done != total:
        dest.unlink(missing_ok=True)
        raise ConnectionError(f"The download of the {what} stopped part way ({done / 1024 ** 2:.0f} of "
                              f"{total / 1024 ** 2:.0f} MB). Check the connection and run the same command again.")
    want = release_digest(url)
    if want and h.hexdigest() != want:
        dest.unlink(missing_ok=True)
        raise ConnectionError(f"The {what} didn't arrive intact (it doesn't match the checksum GitHub lists for it), "
                              "so Tlav deleted it. Run the same command again.")
    if not STATUS:
        print(f"  {what}: {done / 1024 ** 2:.0f} MB")


# ------------------------------------------------------------------ older Macs
# llama.cpp (and the picture engine) use C++17's std::filesystem. Apple's own compiler library only
# offers it from macOS 10.15 (Catalina), so on an older Mac the build stops with "is unavailable:
# introduced in macOS 10.15". Tlav then uses llamafile (below); a modern LLVM with its own library,
# if one is installed (Homebrew on Apple Silicon, MacPorts), builds the faster engine instead.

def mac_version() -> tuple:
    import platform
    try:
        return tuple(int(x) for x in platform.mac_ver()[0].split(".")[:2]) or (0,)
    except ValueError:
        return (0,)


def modern_llvm() -> Optional[Path]:
    """An LLVM with its own C++ library (Homebrew's `llvm`), for Macs whose Apple compiler is too old."""
    import glob
    cands = [os.environ.get("TLAV_LLVM", "")]
    brew = shutil.which("brew")
    if brew:
        try:
            cands.append(subprocess.run([brew, "--prefix", "llvm"], capture_output=True, text=True, errors="replace",
                                        timeout=20).stdout.strip())
        except (OSError, subprocess.SubprocessError):
            pass
    cands += ["/usr/local/opt/llvm", "/opt/homebrew/opt/llvm"]
    cands += sorted(glob.glob("/usr/local/opt/llvm@*") + glob.glob("/opt/homebrew/opt/llvm@*"), reverse=True)
    for c in cands:
        p = Path(c) if c else None
        if p and (p / "bin" / "clang++").exists() and (p / "include" / "c++" / "v1").is_dir():
            return p
    return None


def llvm_flags(prefix: Path) -> List[str]:
    """CMake flags to build with this LLVM and link its own C++ library."""
    lib = prefix / "lib" / "c++" if (prefix / "lib" / "c++").is_dir() else prefix / "lib"
    link = f"-L{lib} -Wl,-rpath,{lib}"
    if (prefix / "lib" / "unwind").is_dir():
        link += f" -L{prefix / 'lib' / 'unwind'} -lunwind"
    return [f"-DCMAKE_C_COMPILER={prefix / 'bin' / 'clang'}", f"-DCMAKE_CXX_COMPILER={prefix / 'bin' / 'clang++'}",
            "-DCMAKE_CXX_FLAGS=-D_LIBCPP_DISABLE_AVAILABILITY",
            f"-DCMAKE_EXE_LINKER_FLAGS={link}", f"-DCMAKE_SHARED_LINKER_FLAGS={link}"]


def old_mac_help(what: str = "the AI engine") -> str:
    """What to do on a Mac whose macOS is too old for Apple's compiler to build an engine. (Not Homebrew:
    it no longer installs on Intel Macs.)"""
    v = ".".join(str(x) for x in mac_version()) or "an older version"
    head = (f"This Mac runs macOS {v}. Apple's compiler on it is too old to build {what}: that needs "
            "macOS 10.15 (Catalina) or newer.\n")
    if what == "the AI engine":
        return head + ("  Chat still works here with the ready-made engine (llamafile), which needs no compiler: "
                       "type  tlav install-runtime  to get it, then  tlav.")
    works = "Chat works" if "picture" in what or mac_version() < OLD_MAC_MIN else "Chat, pictures and videos work"
    return head + (f"  {works} on this Mac, but {'pictures and videos need' if 'picture' in what else 'music needs'} a newer macOS. "
                   "If this Mac can update (Apple menu > About This Mac > Software Update), do that and run "
                   "`tlav` again.")


def needs_llvm_os() -> bool:
    import platform
    return platform.system() == "Darwin" and (0,) < mac_version() < (10, 15)


def needs_llvm(hw: Hardware) -> bool:
    return hw.os_name == "macOS" and (0,) < mac_version() < (10, 15)


def explain_build_failure(log: Path, hw: Hardware, what: str = "the AI engine") -> str:
    """The build log's real reason in plain words (not make's last lines)."""
    try:
        text = log.read_text(encoding="utf-8", errors="replace")
    except OSError:
        text = ""
    if "is unavailable: introduced in macOS" in text or ("filesystem" in text and hw.os_name == "macOS"
                                                         and "error:" in text and needs_llvm(hw)):
        return old_mac_help(what) + f"\n  Full log: {log}"
    errors = [ln.strip() for ln in text.splitlines() if "error:" in ln and "warning" not in ln][:3]
    if errors:
        return (f"Building {what} failed:\n  " + "\n  ".join(e[-220:] for e in errors) + f"\n  Full log: {log}")
    tail = text.splitlines()[-6:]
    return f"Building {what} failed:\n  " + "\n  ".join(tail) + f"\n  Full log: {log}"


# llamafile (Mozilla): llama.cpp as one universal program for Linux and macOS (from 10.11 on), Intel/AMD
# and ARM. It picks the processor's best instructions by itself and needs no compiler or recent system
# library. Tlav uses it where no ready-made engine runs and none can be built: macOS before 10.15, an
# older Linux (the ready-made build needs glibc 2.34), no compiler. No cluster support (no rpc-server).
LLAMAFILE_TAG = "0.10.6"
LLAMAFILE_URL = "https://github.com/mozilla-ai/llamafile/releases/download/{tag}/llamafile-{tag}"
LAUNCHER = """#!/bin/sh
# Tlav: llamafile's server, under the name Tlav uses for its engine
# --gpu disable: Tlav uses this engine on the processor; on a Mac llamafile would otherwise try to build
# its graphics part with the system's compiler (too old on the Macs that need this engine)
exec sh "$(dirname "$0")/../llamafile" --server --nologo --gpu disable "$@"
"""


def install_llamafile() -> Path:
    """Download llamafile and put a `llama-server` launcher next to it (it must be started through
    sh: it's a universal program the system can't start directly)."""
    tag = os.environ.get("TLAV_LLAMAFILE_TAG", LLAMAFILE_TAG)
    root = config.runtime_dir() / "llamafile"
    (root / "bin").mkdir(parents=True, exist_ok=True)
    exe = root / "llamafile"
    if not (exe.exists() and (root / ".tag").exists() and (root / ".tag").read_text().strip() == tag):
        _say("downloading the universal AI engine (llamafile, about 370 MB, one time only)")
        part = root / "llamafile.part"
        _fetch(LLAMAFILE_URL.format(tag=tag), part, "AI engine")
        os.replace(part, exe)
        exe.chmod(0o755)
        (root / ".tag").write_text(tag)
    if needs_llvm_os():
        patch_for_old_mac(exe)
    launcher = root / "bin" / "llama-server"
    launcher.write_text(LAUNCHER)
    launcher.chmod(0o755)
    try:
        out = subprocess.run(["sh", str(exe), "--version"], capture_output=True, text=True, errors="replace", timeout=120)
        ok = "llamafile" in (out.stdout + out.stderr).lower()
    except (OSError, subprocess.SubprocessError):
        ok = False
    if not ok:
        raise RuntimeError("The universal AI engine (llamafile) didn't start on this computer"
                           + (". " + old_mac_help() if needs_llvm_os() else
                              (": " + "; ".join(WHY_NOT) if WHY_NOT else "") + f". Details: run  sh {exe} --version"))
    _use_engine(root / "bin", "llamafile:" + tag, False)
    return root / "bin"


# llamafile's C library (Cosmopolitan) makes threads wait with Apple's ulock_wait call and always adds
# the ULF_WAIT_CANCEL_POINT flag (0x20000), which macOS before 10.14 refuses: the engine then stops at
# once ("mu_semaphore_futex.c:111: unassert(futex_result == ...) failed"). On those Macs the one
# instruction that adds the flag is turned into a no-op, so the plain wait (there since 10.12) is used.
#   mov %rsi,%r12 ; or $0x20000,%edi ; call sys_futex_cp      (in ulock_wait)
ULOCK_FLAG = bytes.fromhex("49 89 f4 81 cf 00 00 02 00 e8".replace(" ", ""))
ULOCK_NOFLAG = bytes.fromhex("49 89 f4 66 0f 1f 44 00 00 e8".replace(" ", ""))   # same, with a 6-byte nop


def patch_for_old_mac(exe: Path) -> str:
    """'patched', 'already' or 'skipped' (the instruction isn't there exactly once: left untouched)."""
    try:
        data = exe.read_bytes()
    except OSError:
        return "skipped"
    if data.count(ULOCK_NOFLAG) == 1 and ULOCK_FLAG not in data:
        return "already"
    if data.count(ULOCK_FLAG) != 1:
        return "skipped"
    tmp = exe.with_name(exe.name + ".patching")
    tmp.write_bytes(data.replace(ULOCK_FLAG, ULOCK_NOFLAG, 1))
    tmp.chmod(0o755)
    os.replace(tmp, exe)
    return "patched"


def _old_mac_engine_fix() -> None:
    if needs_llvm_os():
        exe = Path(config.load_state().get("runtime_bin") or "").parent / "llamafile"
        if exe.exists():
            patch_for_old_mac(exe)


def refresh_launcher() -> None:
    """Keep the universal engine's launcher as this Tlav writes it (an update may change its options)."""
    if not is_llamafile():
        return
    _old_mac_engine_fix()                     # also brings an engine installed by an older Tlav up to date
    launcher = Path(config.load_state().get("runtime_bin") or "") / "llama-server"
    try:
        if launcher.exists() and launcher.read_text() != LAUNCHER:
            launcher.write_text(LAUNCHER)
            launcher.chmod(0o755)
            _HELP_CACHE.clear()
    except OSError:
        pass


def is_llamafile() -> bool:
    return str(config.load_state().get("runtime_source") or "").startswith("llamafile:")


class BuildFailed(RuntimeError):
    pass


def fresh_dir(name: str) -> Path:
    """An empty place for a new engine beside the one in use ("prebuilt", then "prebuilt-2"...). The old one
    stays until the new one has been unpacked and started: a damaged download, or a program holding a file on
    Windows, used to leave a computer with no engine at all."""
    rt, n = config.runtime_dir(), 1
    while (rt / (name if n == 1 else f"{name}-{n}")).exists():
        n += 1
    return rt / (name if n == 1 else f"{name}-{n}")


def drop_old(name: str, keep: Path) -> None:
    """The new engine works and is the one in use: let go of the earlier ones (one still running on Windows
    can't be deleted now; the next change of engine tries again)."""
    for d in config.runtime_dir().glob(name + "*"):
        if d.is_dir() and d != keep and re.fullmatch(re.escape(name) + r"(-\d+)?", d.name):
            shutil.rmtree(d, ignore_errors=True)


def _use_engine(bin_dir: Path, source: str, gpu: bool) -> None:
    global _ENGINE
    _HELP_CACHE.clear()
    _ENGINE = None                   # a cluster compares builds: never the version of the engine before
    config.save_state(runtime_bin=str(bin_dir), runtime_source=source, runtime_gpu=bool(gpu))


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
        raise BuildFailed("Building the AI engine failed:\n  " + "\n  ".join(tail) + f"\n  Full log: {log}")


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
                res = subprocess.run([exe, "--help"], capture_output=True, text=True, errors="replace", timeout=30)
                text = res.stdout + res.stderr
            except (OSError, subprocess.SubprocessError):
                pass
        _HELP_CACHE[tool] = text
    return _HELP_CACHE[tool]


def gpu_devices() -> Optional[List[str]]:
    """The graphics cards the installed engine can really reach (["Vulkan0: GeForce RTX 3060 (12288 MiB...)"]);
    [] when it sees none, None when this engine can't say. Asked directly: its start-up log claims "offloaded
    26/26 layers to GPU" even on a computer without any."""
    exe = find("llama-server")
    if not exe or "--list-devices" not in help_text("llama-server"):
        return None
    try:
        r = subprocess.run([exe, "--list-devices"], capture_output=True, text=True, errors="replace", timeout=60)
    except (OSError, subprocess.SubprocessError):
        return None
    if r.returncode != 0:
        return None
    return parse_devices(r.stdout + "\n" + r.stderr)


def parse_devices(text: str) -> List[str]:
    return [m.group(0).strip() for m in re.finditer(r"^\s*(Vulkan|CUDA|ROCm|SYCL|HIP)\d+: .+$", text, re.M)]


def device_memory(devices: Optional[List[str]], name: str = "") -> Optional[tuple]:
    """(total GB, free GB) of the graphics card among the engine's devices: the one called `name` when there are
    several (a laptop's built-in graphics are listed too, with a share of the RAM). None when it isn't told."""
    from .hardware import classify_gpu
    rows = []
    for d in devices or []:
        m = re.match(r"\w+: (.*) \((\d+) MiB, (\d+) MiB free\)$", d)
        if m:
            total, free = int(m.group(2)) / 1024, int(m.group(3)) / 1024
            rows.append((bool(name) and name.lower() in m.group(1).lower(), classify_gpu(m.group(1), total) == "discrete",
                         total, min(free, total)))
    return max(rows)[2:] if rows else None


def can_lead_cluster() -> bool:
    """This computer's engine can spread a model over other computers: its llama-server knows --rpc.
    The universal engine and some llama.cpp builds found elsewhere on the system don't."""
    if not find("llama-server") or is_llamafile():
        return False
    _HELP_CACHE.pop("llama-server", None)      # the engine may have just been replaced
    return "--rpc" in help_text("llama-server")


def no_cluster_help(hw: Hardware) -> str:
    """What to do when this computer's AI engine has no cluster support."""
    if is_llamafile() and old_mac_build_fits(hw):
        return "Type `tlav install-runtime` to get the AI engine made for this Mac, which can."
    if hw.os_name == "Windows":
        build = ("install Visual Studio Build Tools (free from Microsoft, with \"Desktop development with C++\"), "
                 "then type `tlav install-runtime --source`")
    elif hw.os_name == "macOS":
        build = "type `xcode-select --install`, then `tlav install-runtime --source`"
    else:
        build = ("install a compiler (on Ubuntu/Debian: `sudo apt install build-essential`), "
                 "then type `tlav install-runtime --source`")
    return ("Tlav can build one with cluster support on this computer (about 10 to 30 minutes, one time only): "
            + build + ". Each computer in the cluster needs the same AI engine build.")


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
                out = subprocess.run([exe, "--version"], capture_output=True, text=True, errors="replace", timeout=20)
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


def _rmtree(path: Path) -> None:
    """Delete a folder. On Windows Git marks its own files read-only, and shutil.rmtree gives up on those
    (with ignore_errors it gives up quietly and leaves a half-deleted folder behind, which a new
    download into the same place then trips over)."""
    import stat

    def again(func, p, _exc):
        try:
            os.chmod(p, stat.S_IWRITE)
            func(p)
        except OSError:
            pass
    if sys.version_info >= (3, 12):
        shutil.rmtree(path, onexc=again)
    else:
        shutil.rmtree(path, onerror=again)


# Git's words when it couldn't reach the server (not a problem with the folder or the version)
_NET_WORDS = re.compile(r"could not resolve|unable to access|failed to connect|connection (timed out|refused|reset)|"
                        r"timed out|ssl|certificate|proxy|network is unreachable|early eof|rpc failed|"
                        r"the remote end hung up|could not read from remote", re.I)

SEED_HELP = ("Already have llama.cpp {tag}? Point Tlav at that checkout and run the same command again:\n"
             "    {setter}\n"
             "  (`tlav llib build --llama-source PATH` does the same for one run.)")


def _seed_help(tag: str) -> str:
    setter = ("set TLAV_LLAMA_SOURCE=C:\\path\\to\\llama.cpp" if os.name == "nt"
              else "export TLAV_LLAMA_SOURCE=/path/to/llama.cpp")
    return SEED_HELP.format(tag=tag, setter=setter)


def git_failure(stderr: str, code: int, tag: str, log: Optional[Path] = None) -> Exception:
    """Git's own words, in a message that says what to do: before, every failure read "no internet?",
    whatever Git had really said (a Windows path limit, a folder in the way, a missing version...)."""
    lines = [ln.strip() for ln in (stderr or "").splitlines() if ln.strip()]
    said = ("\n  Git said: " + "\n            ".join(lines[-4:])) if lines else f"\n  Git stopped without saying why (exit code {code})."
    where = f"\n  Full details: {log}" if log else ""
    low = (stderr or "").lower()
    if "filename too long" in low or "file name too long" in low:
        why = ("Git couldn't write the AI engine's source code: a file path is longer than Windows allows. "
               "Turn on long paths for Git with  git config --global core.longpaths true  and run the same command again.")
        return RuntimeError(why + said + where)
    if "already exists and is not an empty directory" in low:
        why = ("Git couldn't download the AI engine's source code: an old copy is in the way and couldn't be "
               "deleted (a program may have one of its files open).")
        return RuntimeError(why + said + where + "\n  " + _seed_help(tag))
    if "remote branch" in low and "not found" in low:
        why = (f"llama.cpp has no version called {tag}. Unset TLAV_LLAMA_TAG (Tlav uses {PINNED_TAG}) and run the "
               "same command again.")
        return RuntimeError(why + said + where)
    if _NET_WORDS.search(low):
        why = ("Couldn't download the AI engine's source code: Git couldn't reach GitHub (no internet, or a proxy "
               "or firewall in the way). Tlav needs the internet once to get it; check the connection and run the "
               "same command again.")
        return ConnectionError(why + said + where + "\n  " + _seed_help(tag))
    why = f"Git couldn't download the AI engine's source code (llama.cpp {tag})."
    return RuntimeError(why + said + where + "\n  " + _seed_help(tag))


def seed_source() -> Optional[Path]:
    """The llama.cpp checkout someone already has (TLAV_LLAMA_SOURCE), when they set one."""
    s = os.environ.get("TLAV_LLAMA_SOURCE", "").strip()
    return Path(s).expanduser() if s else None


def checkout_tag(folder: Path) -> Optional[str]:
    """The release tag a llama.cpp checkout is at (None when Git can't say: no Git, no tag, or not a checkout)."""
    if not shutil.which("git") or not (folder / ".git").exists():
        return None
    try:
        r = subprocess.run(["git", "-C", str(folder), "describe", "--tags", "--exact-match"], capture_output=True,
                           text=True, errors="replace", timeout=20)
    except (OSError, subprocess.SubprocessError):
        return None
    return (r.stdout.strip() or None) if r.returncode == 0 else None


def _use_seed(seed: Path, src: Path, tag: str) -> None:
    """Copy someone's own llama.cpp checkout into Tlav's folder (their folder is only read, never changed)."""
    if not (seed / "CMakeLists.txt").is_file() or not (seed / "convert_hf_to_gguf.py").is_file():
        raise RuntimeError(f"TLAV_LLAMA_SOURCE points to {seed}, which isn't a llama.cpp checkout (it has no "
                           "CMakeLists.txt and convert_hf_to_gguf.py). Point it to the folder Git made, or unset it.")
    have = checkout_tag(seed)
    if have and tag != "latest" and have != tag:
        raise RuntimeError(f"The llama.cpp checkout in {seed} is version {have}; Tlav needs {tag} (every computer "
                           f"uses the same one). In that folder:  git fetch --depth 1 origin tag {tag} && git checkout {tag}"
                           f"  or clone it fresh:  git clone --depth 1 --branch {tag} https://github.com/{REPO}")
    _say(f"using your llama.cpp checkout in {seed}" + ("" if have else f" (Tlav can't see its version; it needs {tag})"))
    tmp = src.with_name(src.name + ".copying")
    if tmp.exists():
        _rmtree(tmp)
    top = str(seed)

    def skip(folder, names):
        # Git's own folder anywhere; build folders and model files only at the top (the source needs the rest)
        return [n for n in names if n == ".git" or (folder == top and (n == "build" or n.startswith("build-")
                                                                       and os.path.isdir(os.path.join(folder, n))
                                                                       or n.endswith(".gguf")))]
    shutil.copytree(top, tmp, ignore=skip)
    tmp.rename(src)


def _fetch_source(dest: Path) -> Path:
    tag = llama_tag()
    src = dest / "llama.cpp"
    marker = src / ".tlav-tag"
    if src.exists():
        if marker.exists() and marker.read_text().strip() == tag:
            return src
        if not marker.exists() and tag != "latest" and checkout_tag(src) == tag and (src / "convert_hf_to_gguf.py").is_file():
            marker.write_text(tag)                  # a checkout of the right version put here by hand: keep it
            return src
        _rmtree(src)                                # another version (or a half-finished download)
    if src.exists():
        raise RuntimeError(f"Tlav couldn't delete the old copy of the AI engine's source code in {src} (a program "
                           "may have one of its files open). Close it, or delete that folder yourself, and run the "
                           "same command again.")
    seed = seed_source()
    if seed:
        _use_seed(seed, src, tag)
    elif shutil.which("git"):
        cmd = ["git", "clone", "--quiet", "--depth", "1"] + ([] if tag == "latest" else ["--branch", tag])
        cmd += [f"https://github.com/{REPO}", str(src)]
        r = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                           text=True, errors="replace")
        if r.returncode:
            log = dest / "llama-download.log"
            try:
                log.write_text("$ " + " ".join(cmd) + f"\nexit code {r.returncode}\n\n" + (r.stderr or ""), encoding="utf-8")
            except OSError:
                log = None
            if src.exists():
                _rmtree(src)
            raise git_failure(r.stderr or "", r.returncode, tag, log)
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


def build_note(hw: Hardware, usual: str) -> str:
    """How long a build takes, said honestly: on an old processor it is hours, not minutes, and with little
    free memory it uses fewer cores than the computer has (each compile job needs ~1.5 GB)."""
    old = hw.simd == "baseline" or (hw.physical_cores or 1) <= 2
    note = f"one time only ({usual}" + ("; on an older computer like this one it can take a couple of hours)" if old else ")")
    jobs, cores = build_jobs(hw), hw.logical_cores or 1
    if jobs < cores:
        note += f" · using {jobs} of {cores} cores: each needs about 1.5 GB of free memory"
    return note


def build_from_source(hw: Hardware, jobs: Optional[int] = None) -> Path:
    rt = config.runtime_dir()
    _say("getting the AI engine's source code")
    src = _fetch_source(rt)
    llvm = modern_llvm() if hw.os_name == "macOS" else None
    if needs_llvm(hw) and not llvm:
        raise RuntimeError(old_mac_help())          # say it now, not after a long build that can't work
    cmake = _ensure_cmake()
    build = src / "build"
    log = rt / "build.log"
    log.write_text("")
    jobs = jobs or build_jobs(hw)
    targets = [_target_name(src, t) for t in TOOLS]
    # an older Mac builds with the modern LLVM straight away; a newer one tries Apple's compiler first
    # and, if that fails and a modern LLVM is here, tries once more with it
    tries = [llvm_flags(llvm)] if (llvm and needs_llvm(hw)) else [[]] + ([llvm_flags(llvm)] if llvm else [])
    for i, extra in enumerate(tries):
        if i:
            shutil.rmtree(build, ignore_errors=True)
            _say("Apple's compiler couldn't build it; trying again with the newer LLVM compiler")
        try:
            _say("preparing to build it for this processor")
            _run_build([cmake, "-S", str(src), "-B", str(build)] + cmake_flags(hw) + extra, log, "preparing")
            _say("building it for this processor, " + build_note(hw, "5-15 minutes"))
            _run_build([cmake, "--build", str(build), "--config", "Release", "-j", str(jobs), "--target"] + targets,
                       log, "building it for this processor")
            break
        except BuildFailed:
            if i == len(tries) - 1:
                raise RuntimeError(explain_build_failure(log, hw)) from None
    out = rt / "bin"
    out.mkdir(exist_ok=True)
    for t in targets:
        for cand in (build / "bin" / (t + EXE), build / "bin" / "Release" / (t + EXE)):
            if cand.exists():
                tmp = out / (cand.name + ".new")       # (a running engine can't be written over, only replaced)
                shutil.copy2(cand, tmp)
                os.replace(tmp, out / cand.name)
    _use_engine(out, "source:" + llama_tag(),
                "-DGGML_CUDA=ON" in cmake_flags(hw) or (hw.os_name == "macOS" and hw.arch == "arm64"))
    return out


def _asset_keywords(hw: Hardware) -> Optional[List[str]]:
    # With a graphics card in use: the Vulkan build (NVIDIA, AMD and Intel cards; it also runs on the
    # processor alone). Otherwise the plain processor build. Every one is checked to start before it's
    # used: the Linux builds need a recent system (glibc 2.34, Ubuntu 22.04 or newer), for example.
    if hw.os_name == "Linux" and hw.arch == "x86_64":
        return ["bin-ubuntu-vulkan-x64", "bin-ubuntu-x64"] if hw.uses_gpu else ["bin-ubuntu-x64"]
    if hw.os_name == "Linux" and hw.arch == "arm64":
        return ["bin-ubuntu-arm64"]                       # Raspberry Pi 4/5 and other 64-bit ARM boards
    if hw.os_name == "Windows" and hw.arch == "x86_64":
        return ["bin-win-vulkan-x64", "bin-win-cpu-x64"] if hw.uses_gpu else ["bin-win-cpu-x64", "bin-win-avx2-x64"]
    if hw.os_name == "Windows" and hw.arch == "arm64":
        return ["bin-win-cpu-arm64"]
    if hw.os_name == "macOS" and hw.arch == "arm64":
        return ["bin-macos-arm64"]
    if hw.os_name == "macOS" and hw.arch == "x86_64" and mac_version() >= (13, 3):
        return ["bin-macos-x64"]                          # made for macOS 13.3 and newer
    return None  # older Intel macOS and others: build here, or the universal engine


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


def engine_starts(server: Path) -> str:
    """'' when this engine runs on this computer, else why not (in plain words). A ready-made build can
    need a newer system than this one (Linux's glibc, an older Windows), and then it can't start at all."""
    try:
        r = subprocess.run([str(server), "--version"], capture_output=True, text=True, errors="replace", timeout=120)
    except (OSError, subprocess.SubprocessError) as e:
        check_not_blocked(e, server)       # a policy, not a bad build: other builds would be blocked too
        return f"it doesn't start on this computer ({str(e)[:80]})"
    out = (r.stdout + r.stderr)
    if r.returncode == 0:
        return ""                    # (a missing-library error also says "version": only the exit code counts)
    m = re.search(r"GLIBC(XX)?_[0-9.]+", out)
    if m:
        return f"it needs a newer Linux than this one ({m.group(0)})"
    last = [ln.strip() for ln in out.splitlines() if ln.strip()][-1:] or [f"exit code {r.returncode}"]
    return f"it doesn't start on this computer ({last[0][:100]})"


WHY_NOT: List[str] = []      # reasons the ready-made engines didn't work here (for the final message)


def install_prebuilt(hw: Hardware) -> Optional[Path]:
    keys = _asset_keywords(hw)
    if not keys:
        return None
    import urllib.error
    tag = llama_tag()
    rt = config.runtime_dir()
    for name, url in _release_assets(tag, keys):
        dest = rt / name
        try:
            _say("downloading the ready-made AI engine")
            _fetch(url, dest, "AI engine")
        except urllib.error.HTTPError as e:
            dest.unlink(missing_ok=True)
            if e.code != 404:
                raise
            continue
        _say("unpacking the AI engine")
        target = fresh_dir("prebuilt")
        try:
            if dest.name.endswith(".zip"):
                with zipfile.ZipFile(dest) as z:
                    z.extractall(target)
            else:
                with tarfile.open(dest) as t:
                    _untar(t, target)
        except BaseException:
            shutil.rmtree(target, ignore_errors=True)
            raise
        finally:
            dest.unlink(missing_ok=True)
        server = next(target.rglob("llama-server" + EXE), None)
        if not server:
            shutil.rmtree(target, ignore_errors=True)
            continue
        for p in server.parent.iterdir():
            if p.is_file() and os.name != "nt":
                p.chmod(p.stat().st_mode | 0o111)
        try:
            why = engine_starts(server)
        except EngineBlocked:
            shutil.rmtree(target, ignore_errors=True)
            raise
        if why:
            WHY_NOT.append(f"the ready-made engine: {why}")
            shutil.rmtree(target, ignore_errors=True)
            continue
        _use_engine(server.parent, "prebuilt:" + tag, hw.uses_gpu and ("vulkan" in name or "cuda" in name))
        drop_old("prebuilt", target)
        return server.parent
    return None


# Tlav's own build of the pinned llama.cpp release for Intel Macs older than the ready-made one (13.3):
# made for macOS 10.12 and newer with its own C++ library inside, so no compiler is needed, and with
# rpc-server, so these Macs join a cluster too (.github/workflows/old-mac-engine.yml). One per
# processor level: avx2 (Macs from 2013 on), avx (2011-2012), sse (older).
OLD_MAC_URL = ("https://github.com/ArhaanDev24/Tlav/releases/download/old-mac-engine-{tag}/"
               "tlav-engine-macos-x64-{level}.tar.gz")
OLD_MAC_MIN = (10, 12)


def old_mac_level(hw: Hardware) -> str:
    flags = set(hw.cpu_flags)
    if {"avx2", "fma", "f16c", "bmi2"} <= flags:
        return "avx2"
    return "avx" if "avx" in flags else "sse"


def old_mac_build_fits(hw: Hardware) -> bool:
    """An Intel Mac the ready-made engine is too new for, but Tlav's own build runs on."""
    return (hw.os_name == "macOS" and hw.arch == "x86_64" and OLD_MAC_MIN <= mac_version() < (13, 3)
            and llama_tag() != "latest" and config.load_state().get("old_mac_engine_failed") != llama_tag())


def install_old_mac(hw: Hardware) -> Optional[Path]:
    """Download Tlav's engine made for this Mac; None (with the reason in WHY_NOT) if it can't be used."""
    import urllib.error
    tag, level = llama_tag(), old_mac_level(hw)
    rt = config.runtime_dir()
    rt.mkdir(parents=True, exist_ok=True)
    dest = rt / f"tlav-engine-macos-x64-{level}.tar.gz"
    try:
        _say("downloading the AI engine made for this Mac (no compiler needed)")
        _fetch(OLD_MAC_URL.format(tag=tag, level=level), dest, "AI engine")
    except urllib.error.HTTPError as e:
        dest.unlink(missing_ok=True)
        if e.code != 404:
            raise
        WHY_NOT.append(f"the engine made for older Macs: there's none for engine build {tag} yet")
        return None
    target = fresh_dir("old-mac")
    try:
        with tarfile.open(dest) as t:
            _untar(t, target)
    except BaseException:
        shutil.rmtree(target, ignore_errors=True)
        raise
    finally:
        dest.unlink(missing_ok=True)
    server = target / "llama-server"
    if not server.exists():
        shutil.rmtree(target, ignore_errors=True)
        WHY_NOT.append("the engine made for older Macs: the download was incomplete")
        return None
    for p in target.iterdir():
        if p.is_file() and not p.name.endswith(".txt"):
            p.chmod(p.stat().st_mode | 0o111)
    why = engine_starts(server)
    if why:
        WHY_NOT.append(f"the engine made for older Macs: {why}")
        shutil.rmtree(target, ignore_errors=True)
        config.save_state(old_mac_engine_failed=tag)      # not tried again for this build
        return None
    _use_engine(target, "old-mac:" + tag, False)
    drop_old("old-mac", target)
    return target


SIXTY_FOUR = ("x86_64", "arm64")


def has_compiler() -> bool:
    names = ("cl",) if os.name == "nt" else ("c++", "g++", "clang++")
    return (any(shutil.which(n) for n in names) or (os.name == "nt" and bool(shutil.which("g++")))
            or (os.name == "nt" and _vs_build_tools()))


def _vs_build_tools() -> bool:
    """Visual Studio (or its Build Tools) with the C++ tools installed. `cl` is only on PATH inside a
    Developer Command Prompt, but CMake finds the installed tools by itself, so a normal window can build."""
    root = os.environ.get("ProgramFiles(x86)") or os.environ.get("ProgramFiles") or r"C:\Program Files (x86)"
    vswhere = Path(root) / "Microsoft Visual Studio" / "Installer" / "vswhere.exe"
    if not vswhere.exists():
        return False
    try:
        out = subprocess.run([str(vswhere), "-latest", "-products", "*", "-requires",
                              "Microsoft.VisualStudio.Component.VC.Tools.x86.x64", "-property", "installationPath"],
                             capture_output=True, text=True, timeout=20, errors="replace").stdout
    except (OSError, subprocess.SubprocessError):
        return False
    return bool(out.strip())


def llamafile_runs_here(hw: Hardware) -> bool:
    """llamafile's universal program: Linux and macOS, Intel/AMD and 64-bit ARM."""
    return hw.os_name in ("Linux", "macOS") and hw.arch in SIXTY_FOUR


def install(hw: Hardware, prefer: str = "auto") -> Path:
    """Get an AI engine that really runs here, best first: the ready-made build for this system (checked
    to start), a build made here, then the universal one (llamafile), which runs where the others can't."""
    if hw.arch not in SIXTY_FOUR:
        raise RuntimeError(f"This computer runs a 32-bit system ({hw.arch}). AI models need a 64-bit system: "
                           "most computers from 2008 on can run one (a 64-bit Windows or Linux).")
    del WHY_NOT[:]
    if prefer in ("auto", "prebuilt") and old_mac_build_fits(hw):
        # an Intel Mac before macOS 13.3: Tlav's own ready-made build, no compiler, cluster included
        try:
            p = install_old_mac(hw)
            if p:
                return p
        except EngineBlocked:
            raise
        except Exception as e:  # noqa: BLE001 - building here or the universal engine may still work
            WHY_NOT.append("the engine made for older Macs: " + ("no connection" if isinstance(e, OSError)
                                                                 else str(e)[:60]))
    if needs_llvm(hw) and prefer != "source" and not modern_llvm():
        # macOS before 10.15: Apple's compiler can't build the engine; the universal one runs as is
        if WHY_NOT:
            _say(WHY_NOT[-1] + "; using the universal engine (llamafile) instead")
        return install_llamafile()
    if prefer in ("auto", "prebuilt"):
        try:
            p = install_prebuilt(hw)
            if p:
                return p
        except EngineBlocked:
            raise                   # building one here or the universal engine would be blocked just the same
        except Exception as e:  # network/API problems: fall back to building
            why = "no connection" if isinstance(e, (OSError, urllib.error.URLError)) else str(e)[:60]
            WHY_NOT.append(f"the ready-made engine: {why}")
        if prefer == "prebuilt":
            raise RuntimeMissing("No ready-made AI engine runs on this computer: " + "; ".join(WHY_NOT))
    if prefer == "source" or (has_compiler() and not (needs_llvm(hw) and not modern_llvm())):
        if WHY_NOT:
            _say(WHY_NOT[-1] + "; building it here instead")
        try:
            return build_from_source(hw)
        except Exception as e:  # noqa: BLE001 - the universal engine may still run here
            if prefer == "source" or not llamafile_runs_here(hw):
                raise
            WHY_NOT.append("building it here: " + str(e).splitlines()[0][:100])
    elif not llamafile_runs_here(hw):
        raise RuntimeError("No AI engine could be set up on this computer: "
                           + "; ".join(WHY_NOT or ["there's no ready-made one for it"])
                           + (". Building one needs Visual Studio Build Tools (free from Microsoft); install them, "
                              "then run `tlav` again." if hw.os_name == "Windows" else
                              ". Building one needs a C++ compiler (on Ubuntu/Debian: sudo apt install build-essential), "
                              "then run `tlav` again."))
    if WHY_NOT:
        _say(WHY_NOT[-1] + "; using the universal engine (llamafile) instead")
    return install_llamafile()


def needs_gpu_engine(hw: Hardware) -> bool:
    """The graphics card is to be used, but the installed engine can only use the processor."""
    return hw.uses_gpu and bool(find("llama-server")) and not config.load_state().get("runtime_gpu")


def platform_note(hw: Hardware) -> str:
    if hw.os_name == "macOS" and hw.arch == "x86_64":
        if old_mac_build_fits(hw):
            v = ".".join(map(str, mac_version()))
            return (f"Intel Mac on macOS {v}: Tlav downloads its ready-made AI engine made for this Mac "
                    "(no compiler needed, and it can join a cluster).")
        if needs_llvm(hw):
            v = ".".join(map(str, mac_version()))
            if modern_llvm():
                return (f"Intel Mac on macOS {v}: Tlav builds the AI engine with the newer compiler (LLVM) it found, "
                        "since Apple's is too old for its code.")
            return (f"Intel Mac on macOS {v}: Tlav uses the ready-made universal AI engine (llamafile), since "
                    "Apple's compiler here is too old to build one.")
        return ("Intel Mac: Tlav builds llama.cpp from source with AVX2 and Metal disabled. "
                "You need Apple's command line tools: run `xcode-select --install` once.")
    return ""
