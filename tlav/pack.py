"""Take Tlav to a computer with no internet (airgapped).

On a computer with internet, `tlav pack FOLDER` puts everything in one folder (a USB stick, say):
Tlav itself as a wheel, the AI engine, and a downloaded model. On the computer with no internet,
`python3 FOLDER/install.py` (Windows: `py FOLDER\\install.py`) installs Tlav from that wheel into
its usual place (~/.tlav/venv), then `tlav unpack FOLDER` puts the engine and the model in place and
fits the model's settings to that computer. Nothing is downloaded there, ever.

The engine is the one this computer uses (same system, same kind of processor) or, with --for, the
ready-made one for another system. A helper for a cluster needs no model: --no-model.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import shutil
import tarfile
import zipfile
from pathlib import Path
from typing import Dict, List, Optional

from . import __version__, config, hub, runtime

MANIFEST = "tlav-pack.json"

# --for: the ready-made engine for another computer, from the release every Tlav pins (CPU builds:
# they run on any computer of that kind). Old Intel Macs get all three of Tlav's own builds; the
# computer picks the one for its processor when it unpacks.
TARGETS: Dict[str, dict] = {
    "windows": {"os": "Windows", "arch": "x86_64", "keys": ["bin-win-cpu-x64"]},
    "windows-arm": {"os": "Windows", "arch": "arm64", "keys": ["bin-win-cpu-arm64"]},
    "linux": {"os": "Linux", "arch": "x86_64", "keys": ["bin-ubuntu-x64"]},
    "linux-arm": {"os": "Linux", "arch": "arm64", "keys": ["bin-ubuntu-arm64"]},
    "mac": {"os": "macOS", "arch": "arm64", "keys": ["bin-macos-arm64"]},
    "mac-intel": {"os": "macOS", "arch": "x86_64", "keys": ["bin-macos-x64"]},
    "old-mac": {"os": "macOS", "arch": "x86_64", "old_mac": ["avx2", "avx", "sse"]},
}


# ------------------------------------------------------------------ Tlav itself

def _b64(digest: bytes) -> str:
    return base64.urlsafe_b64encode(digest).rstrip(b"=").decode()


def make_wheel(dest: Path) -> Path:
    """A wheel of this Tlav, made from its own files: pip installs it with no internet and no build
    step (Tlav is pure Python with no dependencies)."""
    src = Path(__file__).parent
    name = f"tlav-{__version__}-py3-none-any.whl"
    info = f"tlav-{__version__}.dist-info"
    meta = {
        f"{info}/METADATA": (f"Metadata-Version: 2.1\nName: tlav\nVersion: {__version__}\n"
                             "Summary: Local AI on old PCs\nRequires-Python: >=3.8\nLicense: MIT\n"),
        f"{info}/WHEEL": "Wheel-Version: 1.0\nGenerator: tlav-pack\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
        f"{info}/entry_points.txt": "[console_scripts]\ntlav = tlav.cli:main\n",
    }
    files = sorted(p for p in src.rglob("*") if p.is_file() and "__pycache__" not in p.parts
                   and p.suffix in (".py", ".json", ".txt", ".html", ".md", ".bin"))
    record = []
    out = dest / name
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for p in files:
            arc = "tlav/" + p.relative_to(src).as_posix()
            data = p.read_bytes()
            z.writestr(arc, data)
            record.append(f"{arc},sha256={_b64(hashlib.sha256(data).digest())},{len(data)}")
        for arc, text in meta.items():
            data = text.encode()
            z.writestr(arc, data)
            record.append(f"{arc},sha256={_b64(hashlib.sha256(data).digest())},{len(data)}")
        record.append(f"{info}/RECORD,,")
        z.writestr(f"{info}/RECORD", "\n".join(record) + "\n")
    return out


INSTALL_PY = r'''"""Install Tlav on this computer from this folder, with no internet. Run it with Python 3.8 or newer:
    python3 install.py        (Windows: py install.py)
"""
import glob
import os
import subprocess
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
if sys.version_info < (3, 8):
    sys.exit("Tlav needs Python 3.8 or newer (this is %d.%d)." % sys.version_info[:2])
home = Path(os.environ.get("TLAV_HOME") or Path.home() / ".tlav").expanduser()
venv = home / "venv"
try:                       # the wheel this pack was made with (an older one may sit next to it)
    import json
    wheel = str(here / json.loads((here / "tlav-pack.json").read_text(encoding="utf-8"))["wheel"])
except (OSError, ValueError, KeyError):
    wheel = max(glob.glob(str(here / "tlav-*.whl")), key=os.path.getmtime)
print("Installing Tlav from this folder (no internet needed)...")
scripts = venv / ("Scripts" if os.name == "nt" else "bin")
py = scripts / ("python.exe" if os.name == "nt" else "python")


def has_pip():             # a try before python3-venv was installed leaves an environment without pip
    try:
        return subprocess.call([str(py), "-m", "pip", "--version"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) == 0
    except OSError:
        return False


if not has_pip():
    r = subprocess.call([sys.executable, "-m", "venv", str(venv)])
    if r:
        sys.exit("Couldn't make Tlav's Python environment. On Ubuntu/Debian it needs the python3-venv package.")
r = subprocess.call([str(py), "-m", "pip", "install", "--quiet", "--disable-pip-version-check", "--no-index",
                     "--no-deps", "--force-reinstall", wheel])
if r:
    sys.exit("Installing Tlav's wheel failed (see above).")
tlav = scripts / ("tlav.exe" if os.name == "nt" else "tlav")
if os.name == "nt":
    path = os.environ.get("PATH", "")
    ps = lambda p: str(p).replace("'", "''")      # inside '...' in PowerShell: C:\Users\O'Brien stays one path
    subprocess.call(["powershell", "-NoProfile", "-Command",
                     "$p=[Environment]::GetEnvironmentVariable('Path','User'); if(-not $p){$p=''}; "
                     "if(($p -split ';') -notcontains '%s'){[Environment]::SetEnvironmentVariable('Path',"
                     "($p.TrimEnd(';')+';%s').TrimStart(';'),'User')}" % (ps(scripts), ps(scripts))])
else:
    bin_dir = Path.home() / ".local" / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    link = bin_dir / "tlav"
    if link.is_symlink() or link.exists():
        link.unlink()
    link.symlink_to(tlav)
    if str(bin_dir) not in os.environ.get("PATH", "").split(os.pathsep):
        print("  Open a new terminal before typing  tlav . If it isn't found there, type  %s" % link)
sys.exit(subprocess.call([str(tlav), "unpack", str(here)]))
'''


# ------------------------------------------------------------------ pack (on the computer with internet)

def _engine_dir() -> Optional[Path]:
    """The folder that holds this computer's engine, and whether it's llamafile's."""
    b = config.load_state().get("runtime_bin")
    return Path(b) if b and Path(b).is_dir() else None


def _download_engine(target: str, dest: Path, say) -> List[str]:
    t = TARGETS[target]
    tag = runtime.llama_tag()
    got = []
    if "old_mac" in t:
        for level in t["old_mac"]:
            url = runtime.OLD_MAC_URL.format(tag=tag, level=level)
            name = url.rsplit("/", 1)[1]
            say(f"downloading the engine for older Intel Macs ({level})")
            runtime._fetch(url, dest / name, "AI engine")
            got.append(name)
        return got
    import urllib.error
    for name, url in runtime._release_assets(tag, t["keys"]):
        try:
            say(f"downloading the AI engine for {target}")
            runtime._fetch(url, dest / name, "AI engine")
        except urllib.error.HTTPError as e:
            (dest / name).unlink(missing_ok=True)
            if e.code == 404:
                continue
            raise
        return [name]
    raise RuntimeError(f"No ready-made AI engine for {target} in llama.cpp {tag}.")


def _not_ours(folder: Path) -> str:
    """What a pack would replace in a folder that isn't one ("" when it's a pack, or nothing is in the way).
    Tlav's wheel goes in first, so a pack that was interrupted is known by it."""
    if (folder / MANIFEST).exists() or any(folder.glob("tlav-*.whl")):
        return ""
    return next((n for n in ("engine", "install.py") if (folder / n).exists()), "")


def pack(folder: Path, model: Optional[str] = None, target: Optional[str] = None, with_model: bool = True,
         say=print) -> dict:
    """Fill `folder` with Tlav, the engine and a model. Returns the manifest."""
    from . import cli, hardware, remove
    folder.mkdir(parents=True, exist_ok=True)
    taken = _not_ours(folder)
    if taken:
        raise RuntimeError(f"{folder} already has something of yours called {taken}, and a pack needs that name. "
                           f"Use a new folder:  tlav pack \"{folder / 'tlav-pack'}\"")
    hw = hardware.detect()
    man = {"tlav": __version__, "engine_tag": runtime.llama_tag(), "models": [], "main_model": None}
    say("adding Tlav itself")
    for old in folder.glob("tlav-*.whl"):         # an earlier pack's Tlav: only this one goes
        old.unlink()
    man["wheel"] = make_wheel(folder).name
    (folder / "install.py").write_text(INSTALL_PY, encoding="utf-8")

    eng = folder / "engine"
    shutil.rmtree(eng, ignore_errors=True)
    eng.mkdir()
    if target:
        man.update(os=TARGETS[target]["os"], arch=TARGETS[target]["arch"], target=target,
                   engine_archives=_download_engine(target, eng, say))
    else:
        src = _engine_dir()
        if not src or not runtime.find("llama-server"):
            raise RuntimeError("This computer has no AI engine yet: run `tlav` once (or `tlav install-runtime`), "
                               "or pack another computer's engine with --for.")
        source = str(config.load_state().get("runtime_source") or "")
        if runtime.is_llamafile():
            src = src.parent                      # llamafile itself sits next to its launcher folder
        say("adding this computer's AI engine")
        shutil.copytree(src, eng / "files", symlinks=False)   # FAT32 sticks have no links
        man.update(os=hw.os_name, arch=hw.arch, engine_source=source,
                   engine_bin=str(Path(config.load_state()["runtime_bin"]).relative_to(src))
                   if source.startswith("llamafile:") else ".",
                   engine_gpu=bool(config.load_state().get("runtime_gpu")))

    if with_model:
        files = cli._chat_models()
        if model:
            hit = remove.match(files, model)
            if len(hit) != 1:
                raise RuntimeError(f"'{model}' matches {len(hit)} downloaded models; `tlav list` shows them.")
            chosen = hit[0]
        else:
            active, _ = remove._active_paths()
            chosen = next((f for f in files if str(f.path) == active), None)
            if not chosen:
                raise RuntimeError("No model set up yet: run `tlav` first, name one with --model, or use "
                                   "--no-model for a cluster helper.")
        md = folder / "models"
        md.mkdir(exist_ok=True)
        for p in [chosen.path] + [e for e in chosen.extras if e.name.lower().startswith("mmproj")]:
            say(f"adding {p.name}")
            if not ((md / p.name).exists() and (md / p.name).stat().st_size == p.stat().st_size):
                shutil.copy2(p, md / p.name)
            man["models"].append(p.name)
            rec = hub.checksum_records().get(hub._key(p)) or {}
            if rec.get("checksum"):                     # what Hugging Face published for it: checked again over there
                man.setdefault("checksums", {})[p.name] = {k: rec.get(k) for k in ("repo", "file", "kind", "checksum")}
        man["main_model"] = chosen.path.name
    (folder / MANIFEST).write_text(json.dumps(man, indent=2), encoding="utf-8")
    return man


# ------------------------------------------------------------------ unpack (on the computer with no internet)

def _place_engine(folder: Path, man: dict, hw) -> Path:
    rt = config.runtime_dir()
    eng = folder / "engine"
    if man.get("engine_archives"):
        names = man["engine_archives"]
        if man.get("target") == "old-mac":
            if not runtime.OLD_MAC_MIN <= runtime.mac_version() < (13, 3):
                raise RuntimeError("This engine is for Intel Macs on macOS 10.12 to 13.2.")
            want = f"tlav-engine-macos-x64-{runtime.old_mac_level(hw)}.tar.gz"
            names = [n for n in names if n == want]
        kind = "old-mac" if man.get("target") == "old-mac" else "prebuilt"
        target = runtime.fresh_dir(kind)               # the engine in use stays until this one has started
        arch = eng / names[0]
        if arch.name.endswith(".zip"):
            with zipfile.ZipFile(arch) as z:
                z.extractall(target)
        else:
            with tarfile.open(arch) as t:
                runtime._untar(t, target)
        server = next(target.rglob("llama-server" + runtime.EXE), None)
        if not server:
            raise RuntimeError("The packed engine is incomplete (no llama-server).")
        bin_dir = server.parent
        source = ("old-mac:" if man.get("target") == "old-mac" else "prebuilt:") + man["engine_tag"]
        gpu = False
    else:
        llamafile = str(man.get("engine_source", "")).startswith("llamafile:")
        kind = "" if llamafile else "packed"
        target = rt / "llamafile" if llamafile else runtime.fresh_dir("packed")
        if llamafile:
            shutil.rmtree(target, ignore_errors=True)
        shutil.copytree(eng / "files", target)
        bin_dir = target / man.get("engine_bin", ".")
        server = bin_dir / ("llama-server" + runtime.EXE)
        source, gpu = man.get("engine_source") or ("packed:" + man["engine_tag"]), man.get("engine_gpu", False)
        if llamafile and runtime.needs_llvm_os():
            runtime.patch_for_old_mac(target / "llamafile")
    if os.name != "nt":
        for p in target.rglob("*"):
            if p.is_file() and not p.name.endswith((".txt", ".md")):
                p.chmod(p.stat().st_mode | 0o111)
    why = "" if source.startswith("llamafile:") else runtime.engine_starts(server)
    if why:
        shutil.rmtree(target, ignore_errors=True)
        raise RuntimeError(f"The packed AI engine doesn't run on this computer: {why}.")
    runtime._use_engine(bin_dir, source, gpu)
    if kind:
        runtime.drop_old(kind, target)
    return bin_dir


def unpack(folder: Path, say=print) -> dict:
    """Put the packed engine and model in place on this computer. Returns what was done."""
    from . import cli, hardware
    man_file = folder / MANIFEST
    if not man_file.exists():
        raise RuntimeError(f"{folder} isn't a Tlav pack (no {MANIFEST}). Make one with `tlav pack FOLDER`.")
    man = json.loads(man_file.read_text(encoding="utf-8"))
    hw = hardware.detect()
    done = {"engine": None, "model": None, "fits": None}
    if (man.get("os"), man.get("arch")) != (hw.os_name, hw.arch):
        raise RuntimeError(f"This pack's AI engine is for {man.get('os')} ({man.get('arch')}), and this computer "
                           f"runs {hw.os_name} ({hw.arch}). On the computer with internet, make one for it: "
                           f"tlav pack FOLDER --for " + ", --for ".join(
                               k for k, t in TARGETS.items() if (t["os"], t["arch"]) == (hw.os_name, hw.arch)))
    say("putting the AI engine in place")
    done["engine"] = str(_place_engine(folder, man, hw))
    if man.get("main_model"):
        md = config.models_dir()
        for name in man["models"]:
            src, dst = folder / "models" / name, md / name
            if not (dst.exists() and dst.stat().st_size == src.stat().st_size):
                say(f"copying {name}")
                tmp = dst.with_name(dst.name + ".part")
                shutil.copyfile(src, tmp)
                rec = (man.get("checksums") or {}).get(name) or {}
                if rec.get("kind") in ("sha256", "git-sha1"):
                    if hub.file_checksum(tmp, rec["kind"]) != rec["checksum"]:
                        tmp.unlink()
                        raise RuntimeError(f"{name} was damaged on its way here (the stick or its copy). Pack it again, "
                                           "or try another USB stick.")
                os.replace(tmp, dst)
                if rec:
                    hub.remember(dst, rec.get("repo") or "", rec.get("file") or name, (rec["kind"], rec["checksum"]))
        f = next(f for f in cli._chat_models() if f.path.name == man["main_model"])
        say("fitting the model's settings to this computer")
        done["model"] = man["main_model"]
        done["fits"] = cli._activate_file(f) is not None
    return done
