"""Tlav LLIB: build your own model from the strengths of others.

`tlav llib` asks what the model should be good at (medicine, maths, code, any skill), finds models on
Hugging Face that are good at each and can be combined (built on the same base model), downloads
them, merges them into one, turns it into a GGUF Tlav runs, and checks it with a short quiz before
and after, so the result is judged by numbers. Training on your own examples is the next step.

The heavy lifting (PyTorch) runs in LLIB's own Python environment (env.py); Tlav stays plain Python.
"""
import json
import os
import re
import time
import urllib.error
from pathlib import Path
from typing import Dict, List, Optional

from .. import config, hub, ui
from . import env, find

QUANT = "Q4_K_M"
TOKEN_FILE = "hf_token"


# ---------------------------------------------------------------- a Hugging Face account, for gated models

def load_token() -> None:
    """A token saved by LLIB earlier is used for downloads (unless one is set already)."""
    f = env.folder() / TOKEN_FILE
    if not os.environ.get("HF_TOKEN") and f.exists():
        tok = f.read_text().strip()
        if tok:
            os.environ["HF_TOKEN"] = tok


def save_token(tok: str) -> None:
    from ..service import _write_private
    _write_private(env.folder() / TOKEN_FILE, tok.strip() + "\n")
    os.environ["HF_TOKEN"] = tok.strip()


def can_read(repo: str) -> Optional[str]:
    """None when this repo's files can be downloaded; else 'login' (needs an account) or 'license'
    (the account must accept the model's license first) or 'missing'."""
    try:
        find.config_of(repo)
        return None
    except urllib.error.HTTPError as e:
        if e.code == 401:
            return "login"
        if e.code == 403:
            return "license"
        if e.code == 404:
            return "missing"
        raise


def get_access(repo: str, ask=input) -> bool:
    """Walk the person through getting access to a gated model. True once it can be downloaded."""
    for _ in range(3):
        why = can_read(repo)
        if why is None:
            return True
        if why == "missing":
            print(f"  {repo} isn't on Hugging Face any more.")
            return False
        print()
        if why == "login" and not os.environ.get("HF_TOKEN"):
            print(f"  {repo} is shared only with people who accept its license on Hugging Face:")
            print(f"    1. Open https://huggingface.co/{repo} , sign in (free) and accept the license.")
            print("    2. Make a token (type: Read) at https://huggingface.co/settings/tokens")
            print("    3. Paste it here. It's kept in Tlav's private folder, readable by you only.")
            try:
                import getpass
                tok = getpass.getpass("  Token (hidden as you type; Enter to skip): ").strip()
            except (EOFError, KeyboardInterrupt):
                tok = ""
            if not tok:
                return False
            save_token(tok)
        else:
            print(f"  Your Hugging Face account can't download {repo} yet: open https://huggingface.co/{repo} ,")
            print("  accept the license (it can take a minute to be approved), then press Enter here.")
            try:
                if ask("  Press Enter when done (or type skip): ").strip().lower() == "skip":
                    return False
            except EOFError:
                return False
    return can_read(repo) is None


# ---------------------------------------------------------------- downloads

WANTED = re.compile(r"\.safetensors$|^model\.safetensors\.index\.json$|^(" + "|".join(
    re.escape(f) for f in ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
                           "tokenizer.model", "special_tokens_map.json", "vocab.json", "merges.txt", "added_tokens.json",
                           "chat_template.json", "chat_template.jinja", "preprocessor_config.json",
                           "processor_config.json")) + ")$")


def model_dir(repo: str) -> Path:
    return env.folder() / "models" / repo.replace("/", "__")


def files_to_get(sizes: Dict[str, int]) -> Dict[str, int]:
    """The files a merge needs: the weights in safetensors (top folder only) and the model's settings."""
    return {f: n for f, n in sizes.items() if "/" not in f and WANTED.search(f)}


def fetch(repo: str, say=print) -> Path:
    """Download a model's original weights (safetensors) and settings into LLIB's folder."""
    dest = model_dir(repo)
    if (dest / ".tlav-complete").exists() and any(dest.glob("*.safetensors")) and (dest / "config.json").exists():
        say(f"{repo} is already downloaded")            # works offline too
        return dest
    files = files_to_get(hub.list_sizes(repo))
    if not any(f.endswith(".safetensors") for f in files):
        raise RuntimeError(f"{repo} has no weights in safetensors format, so LLIB can't merge it. Pick another model.")
    total = sum(files.values())
    say(f"downloading {repo} ({total / 1024 ** 3:.1f} GB)")
    for f in sorted(files, key=lambda x: files[x]):
        hub.download(repo, f, dest)
    (dest / ".tlav-complete").write_text(repo)
    return dest


# ---------------------------------------------------------------- the steps, run in LLIB's environment

def _run_worker(py: Path, script: str, args: List[str], label: str, pattern: str, log: Path) -> None:
    """Run one of LLIB's scripts in its environment, with a progress line from its output."""
    from .. import compress
    step = ui.Step(label)
    began = time.time()

    def line(ln: str) -> None:
        m = re.search(pattern, ln)
        if m:
            done, total = int(m.group(1)), int(m.group(2))
            note = f"{done} of {total}"
            ui.event("progress", label=label, done=done, total=total)
            if 0 < done < total:
                note += f" · {compress.time_left((time.time() - began) / done * (total - done))} left"
            step.status(note)
    with step:
        res = compress._stream([str(py), str(Path(__file__).parent / script)] + args, log, compress._lines(line))
        if res.returncode:
            tail = log.read_text(encoding="utf-8", errors="replace").strip().splitlines()[-4:] if log.exists() else []
            step.fail(f"failed (details in {log})")
            raise RuntimeError(f"{label} didn't work. Details: {log}\n  " + "\n  ".join(tail))
        step.done()


def merge(py: Path, base: Path, models: List[dict], out: Path, method: str, density: float, log: Path) -> None:
    recipe = out.parent / (out.name + ".recipe.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    recipe.write_text(json.dumps({"base": str(base), "out": str(out), "models": models, "method": method,
                                  "density": density}, indent=1))
    _run_worker(py, "merge_worker.py", [str(recipe)], "Merging the models", r"\[merge\] (\d+)/(\d+)", log)


def convert(py: Path, folder: Path, out: Path, log: Path) -> Path:
    """The merged model as one GGUF file (16-bit), with llama.cpp's own converter."""
    src = env.llama_source()
    step = ui.Step("Turning it into a GGUF file")
    with step:
        from .. import compress
        res = compress._stream([str(py), str(src / "convert_hf_to_gguf.py"), str(folder), "--outfile", str(out),
                                "--outtype", "f16"], log)
        if res.returncode or not out.exists():
            step.fail(f"failed (details in {log})")
            raise RuntimeError(f"Converting the merged model didn't work. Details: {log}")
        step.done(f"{out.stat().st_size / 1024 ** 3:.1f} GB")
    return out


def slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9.]+", "-", text).strip("-")


def recipe_path(gguf: Path) -> Path:
    return gguf.with_suffix(".llib.json")


def made() -> List[dict]:
    """The models LLIB built, with what they're made of (for `tlav llib list`)."""
    out = []
    for r in sorted(config.models_dir().glob("*.llib.json")):
        try:
            d = json.loads(r.read_text())
            if not (isinstance(d, dict) and isinstance(d.get("name"), str) and all(isinstance(x, dict) for x in d.get("parts") or [])):
                continue                               # damaged
            d["file"] = r.with_suffix("").with_suffix(".gguf").name
            out.append(d)
        except (OSError, ValueError, TypeError, RecursionError):
            continue
    return out
