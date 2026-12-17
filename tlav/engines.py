"""The music engines: acestep.cpp (ACE-Step 1.5) and minimaxmusic.cpp (MiniMax Music 3).

Both only publish source code, so Tlav builds them itself, at fixed versions, for Windows, Linux and
Macs (`.github/workflows/music-engines.yml`) and downloads the ready-made build from its own release.
A computer the ready-made build doesn't suit (a very old Linux, say) builds them here instead when it
has a compiler. Both builds carry one small change (`patch`): when Tlav names its own page in
TLAV_PAGE, the engine serves that page instead of its built-in one, so music looks and works like
the rest of Tlav.
"""

import os
import shutil
import subprocess
import tarfile
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

from . import config, runtime
from .hardware import Hardware

RELEASE = "https://github.com/ArhaanDev24/Tlav/releases/download/music-engines-2"
PAGE_ENV = "TLAV_PAGE"


@dataclass(frozen=True)
class Engine:
    key: str
    repo: str
    commit: str
    exe: str


ENGINES = {
    "ace": Engine("ace", "ServeurpersoCom/acestep.cpp", "973517be024ff8b6bbd50e0adc9e308ab2ed71b3", "ace-server"),
    "mm": Engine("mm", "ServeurpersoCom/minimaxmusic.cpp", "9c7c3b9147821a112a371dc56e6fa09b1f10fc6a", "mm-server"),
}
VERSION = "music-engines-2+" + "+".join(e.commit[:7] for e in ENGINES.values())


_ANCHOR = "    // embedded webui: gzipped single-page app"
_MARK = "// Tlav: its own page"
_PATCH = _MARK + r""" (TLAV_PAGE), served instead of the built-in one; read on every visit
    if (const char * tlav_page = std::getenv("TLAV_PAGE")) {
        std::string tlav_path = tlav_page;
        svr.Get("/", [tlav_path](const httplib::Request &, httplib::Response & res) {
            std::FILE * f = std::fopen(tlav_path.c_str(), "rb");
            if (!f) {
                res.status = 404;
                res.set_content("Tlav's page is missing. Type tlav in a terminal to start it again.", "text/plain");
                return;
            }
            std::string body;
            char        buf[65536];
            size_t      n;
            while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) {
                body.append(buf, n);
            }
            std::fclose(f);
            res.set_header("Cache-Control", "no-cache");
            res.set_content(body, "text/html; charset=utf-8");
        });
    } else
"""


def patch(src: Path) -> None:
    """Teach an engine's server to serve Tlav's page (see the top of this file). Safe to run twice."""
    for f in (src / "tools").glob("*-server.cpp"):
        text = f.read_text(encoding="utf-8")
        if _MARK in text:
            continue
        if text.count(_ANCHOR) != 1:
            raise RuntimeError(f"Can't add Tlav's page to {f.name}: its code changed. Update engines.patch.")
        f.write_text(text.replace(_ANCHOR, "    " + _PATCH + _ANCHOR, 1), encoding="utf-8")


def folder() -> Path:
    return config.runtime_dir() / "music"


def _runs(exe: Path) -> bool:
    try:
        r = subprocess.run([str(exe), "--help"], capture_output=True, timeout=30)
        return r.returncode == 0 or b"usage" in (r.stdout + r.stderr).lower()
    except (OSError, subprocess.TimeoutExpired) as e:
        runtime.check_not_blocked(e, exe)   # Windows policy: say so plainly instead of "not for this PC"
        return False


def find(key: str) -> Optional[str]:
    """The engine's program, if it is installed (at this version) and starts here."""
    if config.load_state().get("music_engines") != VERSION:
        return None
    exe = folder() / "bin" / (ENGINES[key].exe + runtime.EXE)
    return str(exe) if exe.exists() and _runs(exe) else None


def asset(hw: Hardware) -> Optional[str]:
    """The ready-made build for this computer (None: there is none, build it here)."""
    if hw.arch in ("x86_64", "AMD64"):
        if hw.os_name == "Windows":
            return "tlav-music-windows-x64.zip"
        if hw.os_name == "Linux":
            return "tlav-music-linux-x64.tar.gz"
        if hw.os_name == "macOS":
            return "tlav-music-macos-x64.tar.gz"
    if hw.arch == "arm64" and hw.os_name == "macOS":
        return "tlav-music-macos-arm64.tar.gz"
    return None


def _prebuilt(hw: Hardware, why: List[str]) -> bool:
    name = asset(hw)
    if not name:
        why.append(f"no ready-made build for {hw.os_name} on {hw.arch}")
        return False
    out = folder() / "bin"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    archive = folder() / name
    try:
        runtime._say("downloading the ready-made music engines")
        runtime._fetch(f"{RELEASE}/{name}", archive, "music engines")
        if name.endswith(".zip"):
            with zipfile.ZipFile(archive) as z:
                z.extractall(out)
        else:
            with tarfile.open(archive) as t:
                runtime._untar(t, out)
    except Exception as e:  # noqa: BLE001 - offline, not released yet...
        why.append(f"{name}: {str(e)[:80] or type(e).__name__}")
        return False
    finally:
        archive.unlink(missing_ok=True)
    if os.name != "nt":
        for p in out.iterdir():
            if p.is_file():
                p.chmod(p.stat().st_mode | 0o111)
    bad = [e.exe for e in ENGINES.values() if not _runs(out / (e.exe + runtime.EXE))]
    if bad:
        why.append(f"{name}: downloaded, but {', '.join(bad)} doesn't start on this computer")
        return False
    return True


def _source(e: Engine, dest: Path) -> Path:
    src = dest / e.repo.split("/")[1]
    if (src / ".tlav-commit").exists() and (src / ".tlav-commit").read_text().strip() == e.commit:
        return src
    shutil.rmtree(src, ignore_errors=True)
    if not shutil.which("git"):
        raise RuntimeError("Building the music engine needs git. Install git, then run `tlav` again.")
    runtime._say(f"getting {e.repo.split('/')[1]}'s source code")
    quiet = {"stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL}
    try:
        src.mkdir(parents=True)
        subprocess.check_call(["git", "init", "-q", str(src)], **quiet)
        subprocess.check_call(["git", "-C", str(src), "remote", "add", "origin", f"https://github.com/{e.repo}"], **quiet)
        subprocess.check_call(["git", "-C", str(src), "fetch", "-q", "--depth", "1", "origin", e.commit], **quiet)
        subprocess.check_call(["git", "-C", str(src), "checkout", "-q", "FETCH_HEAD"], **quiet)
        subprocess.check_call(["git", "-C", str(src), "submodule", "update", "-q", "--init", "--depth", "1"], **quiet)
    except subprocess.CalledProcessError:
        shutil.rmtree(src, ignore_errors=True)
        raise ConnectionError("Couldn't download the music engine (no internet?). Check the connection and run "
                              "the same command again.") from None
    patch(src)
    (src / ".tlav-commit").write_text(e.commit)
    return src


def _build(hw: Hardware) -> None:
    cmake = runtime._ensure_cmake()
    out = folder() / "bin"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    log = folder() / "build.log"
    log.write_text("")
    flags = ["-DCMAKE_BUILD_TYPE=Release"]
    llvm = runtime.modern_llvm() if hw.os_name == "macOS" else None
    if runtime.needs_llvm(hw):
        if not llvm:
            raise RuntimeError(runtime.old_mac_help("the music engine"))
        flags += runtime.llvm_flags(llvm)
    if hw.uses_gpu and hw.gpu == "cuda" and shutil.which("nvcc"):
        flags.append("-DGGML_CUDA=ON")
    elif hw.uses_gpu and hw.gpu in ("vulkan", "cuda") and shutil.which("glslc"):
        flags.append("-DGGML_VULKAN=ON")
    for e in ENGINES.values():
        src = _source(e, folder())
        build = src / "build"
        runtime._say(f"building {e.exe}, " + runtime.build_note(hw, "5-15 minutes"))
        try:
            runtime._run_build([cmake, "-S", str(src), "-B", str(build)] + flags, log, "preparing")
            runtime._run_build([cmake, "--build", str(build), "--config", "Release", "-j",
                                str(runtime.build_jobs(hw)), "--target", e.exe], log, "building")
        except runtime.BuildFailed:
            raise RuntimeError(runtime.explain_build_failure(log, hw, "the music engine")) from None
        exe = next(build.rglob(e.exe + runtime.EXE), None)
        if not exe:
            raise RuntimeError(f"The music engine didn't build. Details: {log}")
        for p in exe.parent.iterdir():           # the server and the libraries next to it
            if p.is_file():
                shutil.copy2(p, out / p.name)


def install(hw: Hardware) -> None:
    """Make sure both music engines are here, at Tlav's version."""
    if all(find(k) for k in ENGINES):
        return
    why: List[str] = []
    if not _prebuilt(hw, why):
        if not runtime.has_compiler():
            raise RuntimeError(
                "Couldn't get the music engine: " + "; ".join(why) + ".\n  Building it here instead needs a C++ "
                "compiler, and this computer has none. Check the internet connection and run `tlav` again.")
        runtime._say("couldn't get the ready-made music engine (" + "; ".join(why)[:120] + "); building it here")
        _build(hw)
    config.save_state(music_engines=VERSION)
    missing = [e.exe for e in ENGINES.values() if not find(e.key)]
    if missing:
        config.save_state(music_engines=None)
        raise RuntimeError(f"The music engine was installed but {', '.join(missing)} doesn't start on this computer.")
