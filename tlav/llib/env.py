"""LLIB's own Python environment: PyTorch and the converter's packages, in Tlav's folder only.

Tlav itself stays plain Python. Merging and training need PyTorch (and peft for training) (about 1 GB on disk, for the
processor), so the first `tlav llib` makes a private environment in ~/.tlav/llib/venv and installs
exactly what the pinned llama.cpp's converter asks for (its requirements file), plus safetensors.
Nothing is installed anywhere else on the computer.
"""
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import List, Optional

from .. import config, runtime

MIN_PY = (3, 10)               # the converter's numpy and torch need it
SIZE_NOTE = "about 1 GB on disk"
TOOLS = 2                      # what's installed: 1 merging, 2 + training (peft). An older environment is topped up.
EXTRA = ["safetensors", "peft>=0.13"]


def folder() -> Path:
    p = config.home() / "llib"
    p.mkdir(parents=True, exist_ok=True)
    return p


def venv_python() -> Path:
    v = folder() / "venv"
    return v / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def _version(exe: str) -> Optional[tuple]:
    try:
        out = subprocess.run([exe, "-c", "import sys; print('%d.%d' % sys.version_info[:2])"], capture_output=True,
                             text=True, errors="replace", timeout=20).stdout.strip()
        return tuple(int(x) for x in out.split("."))
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def find_python() -> Optional[str]:
    """A Python that is new enough: Tlav's own first, then the newest one on this computer."""
    if sys.version_info[:2] >= MIN_PY:
        return sys.executable
    names: List[List[str]] = [[f"python3.{m}"] for m in range(14, MIN_PY[1] - 1, -1)] + [["python3"], ["python"]]
    if os.name == "nt" and shutil.which("py"):
        names = [["py", f"-3.{m}"] for m in range(14, MIN_PY[1] - 1, -1)] + names
    for n in names:
        exe = shutil.which(n[0])
        if not exe:
            continue
        if len(n) > 1:     # the Windows launcher: ask it where that version lives
            try:
                exe = subprocess.run(n + ["-c", "import sys; print(sys.executable)"], capture_output=True, text=True,
                                     errors="replace", timeout=20).stdout.strip() or ""
            except (OSError, subprocess.SubprocessError):
                continue
        v = _version(exe) if exe else None
        if v and v >= MIN_PY:
            return exe
    return None


NO_PYTHON = ("Merging models needs Python 3.10 or newer (for PyTorch), and this computer has an older one. "
             "Install a newer Python from python.org (or your package manager), then run `tlav llib` again. "
             "Tlav itself keeps working as it is.")


def llama_source() -> Path:
    """The pinned llama.cpp source (its converter turns a merged model into GGUF)."""
    return runtime._fetch_source(folder())


def ready() -> bool:
    p = venv_python()
    if not p.exists():
        return False
    marker = folder() / "venv" / ".tlav-ready"
    return marker.exists() and marker.read_text().strip() == f"{runtime.llama_tag()}:{TOOLS}"


def _has_pip(py: Path) -> bool:
    try:
        return py.exists() and subprocess.run([str(py), "-m", "pip", "--version"], stdout=subprocess.DEVNULL,
                                              stderr=subprocess.DEVNULL).returncode == 0
    except OSError:
        return False


def _pip(py: Path, args: List[str], log: Path) -> None:
    with open(log, "a", encoding="utf-8") as f:
        r = subprocess.run([str(py), "-m", "pip", "install", "--disable-pip-version-check", "--no-input"] + args,
                           stdout=f, stderr=subprocess.STDOUT)
    if r.returncode:
        tail = log.read_text(encoding="utf-8", errors="replace").strip().splitlines()[-6:]
        hint = ""
        if any(re.search(r"No space left|Errno 28", t) for t in tail):
            hint = " The disk is full: free a few GB and run `tlav llib` again."
        elif any(re.search(r"(Could not|Failed to) (find|establish|fetch)|Network|timed out|SSL", t, re.I) for t in tail):
            hint = " It couldn't download (no internet?). Check the connection and run `tlav llib` again."
        raise RuntimeError("Installing LLIB's tools didn't work." + hint + f" Details: {log}\n  " + "\n  ".join(tail))


def ensure(say=print) -> Path:
    """The private environment, made on first use. Returns its Python."""
    if ready():
        return venv_python()
    base = find_python()
    if not base:
        raise RuntimeError(NO_PYTHON)
    log = folder() / "install.log"
    log.write_text("")
    src = llama_source()
    venv = folder() / "venv"
    if not _has_pip(venv_python()):          # none yet, or making it was interrupted (a Python without pip)
        say("making LLIB's private Python environment")
        r = subprocess.run([base, "-m", "venv", "--clear", str(venv)], capture_output=True, text=True, errors="replace")
        if r.returncode:
            raise RuntimeError("Couldn't make LLIB's Python environment: " + (r.stderr or r.stdout).strip()[-300:]
                               + ("\n  On Debian or Ubuntu: sudo apt install python3-venv" if "ensurepip" in (r.stderr + r.stdout) else ""))
    py = venv_python()
    say(f"installing PyTorch and the converter's tools ({SIZE_NOTE}; this happens once)")
    _pip(py, ["--upgrade", "pip"], log)
    _pip(py, ["-r", str(src / "requirements" / "requirements-convert_hf_to_gguf.txt")] + EXTRA, log)
    _pip(py, [str(src / "gguf-py")], log)       # the converter's own gguf package, from the same pinned source
    (venv / ".tlav-ready").write_text(f"{runtime.llama_tag()}:{TOOLS}")
    return py
