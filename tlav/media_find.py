"""Models that read aloud, write down speech or make music, found on Hugging Face.

Hugging Face holds many GGUF speech models, and llama.cpp runs only some of them, so each candidate
is checked from its real files before it is offered: its projector file (mmproj) must be of a type
the engine Tlav ships knows (support.py), and so must the model's architecture. What a model can
do comes from those files too: whether it reads at another speed, and whether it copies a voice
from a recording (its projector carries a voice encoder).

Found once a week (and when Tlav sets up such a model), kept in ~/.tlav/media_models.json; offline,
the models Tlav has tested are used.
"""
import dataclasses
import json
import math
import os
import re
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Optional

from . import config, gguf, hub, support

PIPELINES = {"voice": "text-to-speech", "listen": "automatic-speech-recognition", "music": "text-to-audio"}
PER_KIND = 30               # the most downloaded GGUF repos of each kind that are looked at
REFRESH_DAYS = 7
FORMAT = 1
QUANTS = r"(?P<q>Q\d_K(?:_[MSL])?|Q\d_\d|BF16|F16|F32)"
LANGS = {"en": "English", "zh": "Chinese", "ja": "Japanese", "ko": "Korean", "de": "German", "fr": "French",
         "es": "Spanish", "it": "Italian", "pt": "Portuguese", "ru": "Russian", "hi": "Hindi", "ar": "Arabic",
         "vi": "Vietnamese", "nl": "Dutch", "pl": "Polish", "tr": "Turkish"}
SAYS = {"voice": "reads text aloud", "listen": "writes down speech", "music": "makes songs"}
SKIP = re.compile(r"abliterat|uncensor|nsfw|merge", re.I)


def path():
    return config.home() / "media_models.json"


def _get(url: str):
    with urllib.request.urlopen(hub._request(url), timeout=20) as r:
        return json.load(r)


# llama.cpp's own publisher converts most speech and music models the engine runs, often without a
# pipeline tag: its sound-looking repos are checked too
OWN = "ggml-org"
SOUNDS = re.compile(r"tts|asr|whisper|voice|music|audio|speech|kokoro|yue|voxtral|parakeet|soprano|chatterbox|"
                    r"zonos|pocket|drama|fish|voxcpm|canary|moshi|talker|song", re.I)
EXPAND = "&expand[]=downloads&expand[]=tags&expand[]=createdAt&expand[]=pipeline_tag"


def listing(kind: str, lister=None) -> List[dict]:
    q = urllib.parse.urlencode({"filter": "gguf", "pipeline_tag": PIPELINES[kind], "sort": "downloads",
                                "direction": "-1", "limit": str(PER_KIND)})
    return (lister or _get)(f"{hub.HF}/api/models?{q}{EXPAND}")


def own_listing(lister=None) -> List[dict]:
    q = urllib.parse.urlencode({"author": OWN, "filter": "gguf", "sort": "downloads", "direction": "-1", "limit": "500"})
    return [r for r in (lister or _get)(f"{hub.HF}/api/models?{q}{EXPAND}") if SOUNDS.search(r["id"])]


def _name(path: str) -> str:
    return path.rsplit("/", 1)[-1]


def _pick_model_file(files: Dict[str, int]) -> Optional[str]:
    """The file to test with: a Q8_0 (as good as the original), else the least compressed one."""
    from .media import _rank, quant_of
    return min(files, key=lambda p: (_rank(quant_of(p)) if quant_of(p) != "Q8_0" else -1, len(p))) if files else None


def _pattern(path: str) -> str:
    """Any compression of the same file: Kokoro-82M-F32.gguf -> Kokoro-82M-(?P<q>...)\\.gguf"""
    from .media import quant_of
    q = quant_of(path)
    if not q:
        return ""
    stem = path[: -len(q + ".gguf")]
    return re.escape(stem) + QUANTS + r"\.gguf"


def _languages(tags: List[str]) -> str:
    names = [LANGS[t] for t in tags if t in LANGS]
    others = [t for t in tags if len(t) == 2 and t.isalpha() and t.islower() and t not in LANGS]
    if len(names) + len(others) > 12:
        return f"{len(names) + len(others)} languages"
    return ", ".join(names) + (f" and {len(others)} more" if others else "")


def _slug(repo: str) -> str:
    return "hf-" + re.sub(r"[^a-z0-9.]+", "-", repo.lower()).strip("-")


def _pretty(repo: str) -> str:
    name = re.sub(r"[-_.]gguf$", "", repo.split("/", 1)[1], flags=re.I)
    return name.replace("_", " ")


def quality(kind: str, projector: str, params_b: float, downloads: int, anchors: List) -> int:
    """How good it is, estimated: like Tlav's tested model of the same type (a bigger one a little
    better), or from how much it is used when Tlav has tested none of its type."""
    same = [a for a in anchors if a.kind == kind and a.projector == projector]
    if same:
        a = max(same, key=lambda a: a.quality)
        return int(round(a.quality + 3 * math.log2(max(params_b, 0.01) / max(a.params_b or params_b, 0.01))))
    base = {"voice": 72, "listen": 70, "music": 68}[kind]
    return int(min(84, base + max(0.0, math.log10(max(downloads, 1)) - 3) * 2))


def seconds(kind: str, params_b: float) -> float:
    """One result on Tlav's reference PC, from the model's size (fitted to the tested models)."""
    return {"voice": 15 + 10 * params_b, "listen": 8 + 4 * params_b, "music": 300 + 90 * params_b}[kind]


def inspect(repo: dict, anchors: List) -> Optional[dict]:
    """Check one repo from its real files; a catalog entry when the engine runs it, else None.
    What it does (read aloud, write down speech, make music) comes from its projector file."""
    rid = repo["id"]
    if SKIP.search(rid):
        return None
    try:
        sizes = hub.list_sizes(rid)
        ggufs = {p: s for p, s in sizes.items() if p.endswith(".gguf") and not re.search(r"-\d{5}-of-\d{5}", p)}
        projs = [p for p in ggufs if "mmproj" in _name(p).lower()]
        models = {p: s for p, s in ggufs.items() if p not in projs and not hub.is_sidecar(p)}
        if not projs or not models:
            return None
        proj = hub.find_mmproj(projs) or min(projs, key=lambda p: ggufs[p])
        meta = gguf.read_remote(rid, proj).metadata
        gen, hear = meta.get("clip.gen.audio.projector_type"), meta.get("clip.audio.projector_type")
        if not hear and meta.get("clip.has_audio_encoder"):
            hear = meta.get("clip.projector_type")     # older files name it once, for the whole projector
        if gen:
            kind, projector = support.sound_kind(gen), gen
        elif hear and support.listens(hear) and not meta.get("clip.has_vision_encoder"):
            kind, projector = "listen", hear       # (a chat model that also sees pictures isn't a "listen" model)
        else:
            return None
        if not kind:
            return None
        if kind == "music" and projector not in {a.projector for a in anchors if a.kind == "music"}:
            return None     # songs need settings Tlav's page has only for the music models it has tested
        mfile = _pick_model_file(models)
        info = gguf.read_remote(rid, mfile)
        if not support.runs_arch(info.arch):
            return None
        if kind == "listen" and not info.metadata.get("tokenizer.chat_template"):
            return None     # the engine writes speech down through a chat: a model without one can't
    except Exception:  # noqa: BLE001 - unreadable repo: not offered
        return None
    return _entry(repo, kind, projector, info, meta, models, mfile, ggufs[proj], proj, anchors)


def _entry(repo, kind, projector, info, meta, models, mfile, proj_bytes, proj, anchors) -> dict:
    rid = repo["id"]
    params_b = round(info.n_params / 1e9, 3)
    mb_model, mb_proj = models[mfile] / 1024 ** 2, proj_bytes / 1024 ** 2
    clone = kind == "voice" and bool(meta.get("clip.has_audio_encoder"))
    tags = repo.get("tags") or []
    about = SAYS[kind] + ("; copies a voice from a short recording you give it" if clone else "")
    defaults = {}
    if meta.get("clip.gen.audio.default_voice"):
        defaults["voice"] = meta["clip.gen.audio.default_voice"]
    return {"id": _slug(rid), "kind": kind, "name": _pretty(rid), "engine": "llama",
            "files": [["model", rid, mfile, round(mb_model, 1), _pattern(mfile)], ["mmproj", rid, proj, round(mb_proj, 1), ""]],
            "quality": quality(kind, projector, params_b, repo.get("downloads") or 0, anchors),
            "ref_seconds": round(seconds(kind, params_b), 1),
            "ram_gb": round((mb_model + mb_proj) / 1024 * 1.15 + 0.4, 1),
            "about": about + f" · found on Hugging Face ({(repo.get('downloads') or 0):,} downloads a month)",
            "defaults": defaults, "languages": _languages(tags), "projector": projector, "clone": clone,
            "params_b": params_b, "arch": info.arch, "downloads": repo.get("downloads") or 0}


def update(lister=None, progress=lambda text: None) -> List[dict]:
    """Look on Hugging Face for every kind and save what the engine runs."""
    from . import media
    anchors = media.CATALOG
    tested = {f.repo.lower() for m in anchors for f in m.files}
    repos: Dict[str, dict] = {}
    reached = 0
    for get in [lambda k=k: listing(k, lister) for k in PIPELINES] + [lambda: own_listing(lister)]:
        try:
            for r in get():
                repos.setdefault(r["id"], r)
        except Exception:  # noqa: BLE001
            continue
        reached += 1
    if not reached:
        raise ConnectionError("Hugging Face can't be reached right now")
    todo = [r for r in repos.values() if r["id"].lower() not in tested]
    progress(f"  checking {len(todo)} speech and music models on Hugging Face...")
    with ThreadPoolExecutor(max_workers=6) as ex:
        out = [m for m in ex.map(lambda r: inspect(r, anchors), todo) if m]
    if todo and not out and path().exists():
        raise ConnectionError("Hugging Face stopped answering")     # keep the list from last time
    seen, keep = set(), []
    for m in sorted(out, key=lambda m: -m["downloads"]):
        key = (m["kind"], m["projector"], round(m["params_b"], 1))
        if m["id"] not in seen and key not in seen:     # the same model from several publishers: the most used
            seen.update((m["id"], key))
            keep.append(m)
    tmp = path().with_name(".media_models.json.tmp")
    tmp.write_text(json.dumps({"updated": time.time(), "version": FORMAT, "tag": support.data().get("tag"),
                               "models": keep}, indent=1))
    os.replace(tmp, path())
    return keep


def found() -> List:
    """The models found earlier, as MediaModels (those the engine still runs)."""
    from .media import File, MediaModel
    data = _saved()
    if data.get("version") != FORMAT:
        return []
    fields = {f.name for f in dataclasses.fields(MediaModel)}
    out = []
    for m in data["models"] if isinstance(data.get("models"), list) else []:
        try:
            ok = support.listens(m.get("projector")) if m.get("kind") == "listen" else \
                support.sound_kind(m.get("projector")) == m.get("kind")
            if not support.runs_arch(m.get("arch")) or not ok:
                continue
            files = [File(*f) for f in m["files"]]
            out.append(MediaModel(**{k: v for k, v in m.items() if k in fields and k != "files"}, files=files,
                                  estimated=True))
        except (TypeError, KeyError, ValueError, AttributeError):
            continue
    return out


def _saved() -> dict:
    """What was found last time; {} when the file isn't there or is damaged."""
    try:
        data = json.loads(path().read_text())
    except (OSError, ValueError, RecursionError):
        return {}
    return data if isinstance(data, dict) else {}


def age_days() -> Optional[float]:
    data = _saved()
    if data.get("version") != FORMAT or data.get("tag") != support.data().get("tag") or not isinstance(data.get("updated"), (int, float)):
        return None
    return (time.time() - data["updated"]) / 86400


def refresh_if_stale(progress=lambda text: None) -> None:
    """Keep the found models fresh (weekly); never fails what called it."""
    age = age_days()
    if age is not None and age < REFRESH_DAYS:
        return
    if time.time() - (config.load_state().get("media_find_failed_at") or 0) < 12 * 3600:
        return
    try:
        update(progress=progress)
        config.save_state(media_find_failed_at=0)
    except Exception:  # noqa: BLE001 - offline: the tested models
        config.save_state(media_find_failed_at=time.time())
