"""Discover new models on Hugging Face, so Tlav knows about releases without a code update.

Only *original* models from known AI labs are considered (no merges, role-play
fine-tunes or "uncensored" edits), quantized by publishers whose GGUF files are
consistently correct. Each one is measured from its real file header
(parameters, layers, context cache size, reasoning mode) and given a quality
score estimated from the hand-scored catalog (see catalog.estimate_quality).
"""

import json
import os
import re
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional

from . import catalog, config, finder, gguf, runtime
from .hub import HF, _request

# GGUF publishers, best first (when two publish the same model, the first wins).
QUANTIZERS = ["bartowski", "unsloth", "ggml-org", "lmstudio-community"]

# Organisations that train and release original models.
LABS = {
    "qwen", "google", "meta-llama", "microsoft", "mistralai", "huggingfacetb", "liquidai", "ibm-granite",
    "deepseek-ai", "openai", "nvidia", "allenai", "tiiuae", "zai-org", "thudm", "moonshotai",
    "minimaxai", "baidu", "tencent", "internlm", "cohereforai", "coherelabs", "ai21labs",
    "stepfun-ai", "xiaomimimo", "inclusionai", "swiss-ai", "arcee-ai", "servicenow-ai", "kwaipilot",
    # checked on Hugging Face (Dec 2026): verified labs with original models people really use
    "meta-models",          # Meta's Muse models (Muse Glimmer)
    "thinkingmachines",     # Inkling
    "openbmb",              # MiniCPM
    "nanbeige", "primeintellect", "aleph-alpha", "perplexity-ai",
}

# Words that mark edited or niche models even when the base model is official.
# (Models that also see pictures are welcome: Tlav adds their picture part when there's memory for it.)
SKIP = re.compile(r"abliterat|obliterat|uncensor|heretic|nsfw|roleplay|-rp\b|merge|distill|preview|research|"
                  r"-base\b|-pt\b|guard|embed|rerank|reward|video|"
                  r"ocr|tts|asr|audio|speech|-mtp\b|math|qat|unquantized|-1m\b|"
                  r"svg|sql|translat|[-_]mt\d*\b|"
                  r"[-_]gui\b|ui-tars|web\d|[-_]phone\b|\bfara-|docling|functiongemma|safety|specter|ecom\b|cowork|agentworld|"
                  r"nvfp4|dflash|dspine|solospec|eagle|draft", re.I)
# (the last three lines: one-job models like drawing SVG, SQL or translating, then ones that click through screens,
# read documents or check safety, then speed-up helpers and other formats)
CHAT_SUFFIX = re.compile(r"[-_](it|instruct|chat)([-_]\d+)?$", re.I)

TEXT_PIPELINES = {None, "text-generation", "image-text-to-text", "conversational"}
# Beyond the trusted publishers, all of Hugging Face: its most downloaded and its trending GGUF models
GLOBAL_SORTS = (("downloads", 300), ("trendingScore", 150))
POPULAR = 50_000            # monthly downloads that make a model from a lab Tlav doesn't know worth offering
MAX_PARAMS_B = 130          # bigger than any cluster of old PCs can hold
REFRESH_DAYS = 7


FORMAT = 7     # 2: helper files skipped, MoE speed-up layers counted right; 3: sliding-window caches;
               # 4: all of Hugging Face, checked against the engine
               # 5: one-job models (SVG, SQL, translation) left out
               # 7: changed copies and one-job models from known labs left out too (FineRich, Sico GUI, Specter...)
               # 6: each publisher's newest releases too, and more labs (Meta's Muse, MiniCPM, Inkling...)


MEASURED_SINCE = 6     # the oldest FORMAT whose readings of a model's file still hold: those aren't read again
SHIPPED = Path(__file__).parent / "data" / "models_seen.json"      # what was known when this Tlav was made
READ_FOR = 90          # seconds to spend on reading new models' files; the rest waits for the next day


def _get(url: str):
    with urllib.request.urlopen(_request(url), timeout=15) as r:
        return json.load(r)


def base_of(tags: List[str]) -> Optional[str]:
    for t in tags:
        if t.startswith("base_model:quantized:"):
            return t.split(":", 2)[2]
    for t in tags:
        if t.startswith("base_model:") and t.count(":") == 1:
            return t.split(":", 1)[1]
    return None


def _plain(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", _clean(re.sub(r"[-_.]gguf$", "", name, flags=re.I)).lower())


def acceptable(repo: dict, trusted: bool = True) -> Optional[str]:
    """The base model id if this GGUF repo is an original, general-purpose model, as it was released.

    trusted: from a publisher whose GGUF files are consistently right. Any other publisher's repo
    counts only when it is a plain copy of the original (named after it), so an edited model
    ("Strata", "Looped", ...) is never offered under the original's name."""
    if repo.get("pipeline_tag") not in TEXT_PIPELINES:
        return None
    base = base_of(repo.get("tags", []))
    if not base or "/" not in base or SKIP.search(base) or SKIP.search(repo["id"]):
        return None
    org, author = base.split("/")[0].lower(), repo["id"].split("/")[0].lower()
    if not trusted and _plain(repo["id"].split("/")[1]) != _plain(base.split("/")[1]):
        return None
    if org in LABS:
        return base
    # a lab Tlav doesn't know yet: its own GGUF release, or a popular one from a trusted publisher
    popular = (repo.get("downloads") or 0) >= POPULAR
    return base if (author == org or (trusted and popular)) and (repo.get("downloads") or 0) >= POPULAR // 5 else None


def list_candidates(per_publisher: int = 200, newest: int = 100, lister=None, known=frozenset()) -> Dict[str, dict]:
    """base model -> best GGUF repo listing, across the trusted publishers: their most downloaded
    models, and their newest (a model released last week has few downloads yet). known: models (in small letters)
    whose own page was looked at before."""
    lister = lister or _get
    found: Dict[str, dict] = {}
    reached = 0
    queries = [({"author": a, "sort": "downloads", "limit": per_publisher}, True) for a in QUANTIZERS]
    queries += [({"author": a, "sort": "createdAt", "limit": newest}, True) for a in QUANTIZERS]
    queries += [({"sort": s, "limit": n}, False) for s, n in GLOBAL_SORTS]

    def ask(params):
        q = urllib.parse.urlencode(dict(params, filter="gguf", direction="-1"))
        for go in range(2):
            try:
                return lister(f"{HF}/api/models?{q}&expand[]=tags&expand[]=createdAt&expand[]=downloads"
                              f"&expand[]=pipeline_tag")
            except Exception as e:  # noqa: BLE001 - one list that didn't come: the others count
                if go or getattr(e, "code", 0) != 429:         # (too many at once: a moment, then again)
                    return None
                time.sleep(3)
    with ThreadPoolExecutor(max_workers=4) as ex:              # (together: a dead connection waits once, not ten times)
        answers = list(ex.map(ask, [p for p, _ in queries]))
    for (_, trusted), repos in zip(queries, answers):
        if repos is None:
            continue
        reached += 1
        for r in repos:
            base = acceptable(r, trusted=trusted or r["id"].split("/")[0].lower() in QUANTIZERS)
            if base and base.lower() not in found:
                found[base.lower()] = {"repo": r["id"], "base": base, "created": (r.get("createdAt") or "")[:7],
                                       "downloads": r.get("downloads", 0)}
    if not reached:
        raise ConnectionError("Hugging Face can't be reached right now")
    # A lab Tlav doesn't know: only its own original models, never a fine-tune or merge of someone
    # else's (an original's page names no base model; a changed copy names the one it came from)
    # A known lab's page is read too: it also releases models made for one job out of someone else's.
    with ThreadPoolExecutor(max_workers=8) as ex:
        fine = list(ex.map(lambda c: True if c["base"].lower() in known else _general(c["base"], lister) if c["base"].split("/")[0].lower() in LABS
                           else _original(c["base"], lister), found.values()))
    found = {b: c for (b, c), ok in zip(found.items(), fine) if ok}
    # A base (pre-chat) model whose chat version is also listed: keep only the chat version.
    names = {b for b in found}
    for b in list(found):
        if not CHAT_SUFFIX.search(b) and any(n != b and n.startswith(b + "-") and CHAT_SUFFIX.search(n)
                                             for n in names):
            found.pop(b)
    return found


# what a model's page says it is for, when that isn't talking with a person
ONE_JOB = {"feature-extraction", "sentence-similarity", "text-ranking", "optical-character-recognition", "document-understanding",
           "ocr", "gui-agent", "gui", "computer-use", "web-agent", "embeddings", "content-safety", "moderation"}


def _general(base: str, lister) -> bool:
    """A known lab's model for general use: not made from another lab's model, nor for one job. FineRich (reading
    documents) and Sico GUI (clicking through screens) were offered as top chat models, on a guessed score."""
    try:
        info = lister(f"{HF}/api/models/{base}")
    except Exception:  # noqa: BLE001 - can't tell: the lab is known
        return True
    if not isinstance(info, dict):
        return True
    tags = {str(t).lower() for t in info.get("tags") or []}
    if ({str(info.get("pipeline_tag") or "").lower()} | tags) & ONE_JOB:
        return False
    made_from = (info.get("cardData") or {}).get("base_model") or []
    made_from = [made_from] if isinstance(made_from, str) else list(made_from)
    made_from += [t.split(":", 2)[2] for t in tags if t.startswith("base_model:finetune:")]
    org = base.split("/")[0].lower()
    return not any("/" in m and m.split("/")[0].lower() != org and not re.search(r"siglip|clip|vit", m, re.I)   # (its eyes)
                   for m in map(str, made_from))


def _original(base: str, lister) -> bool:
    try:
        info = lister(f"{HF}/api/models/{base}")
    except Exception:  # noqa: BLE001 - can't tell: leave it out
        return False
    if not isinstance(info, dict):
        return False
    tags = info.get("tags") or []
    card = info.get("cardData") or {}
    return not card.get("base_model") and not any(t.startswith("base_model:") for t in tags)


def _clean(name: str) -> str:
    return re.sub(r"[-_](bf16|f16|fp8|gguf)$", "", name, flags=re.I)


def _slug(base: str) -> str:
    return re.sub(r"[^a-z0-9.]+", "-", _clean(base.split("/")[-1]).lower()).strip("-")


def _pretty(base: str) -> str:
    name = _clean(base.split("/")[-1])
    name = re.sub(r"[-_](it|instruct|chat)$", "", name, flags=re.I)
    return name.replace("-", " ").replace("_", " ")


class _NotOffered(Exception):
    """Read, and it isn't a model Tlav can offer (with this engine)."""


def measure(entry: dict) -> Optional[dict]:
    """Read the real file header of one candidate and build a catalog entry (None: not offered; entry["no"] says it
    was read and never will be). One odd model never stops the search for the others."""
    try:
        return _measure(entry)
    except _NotOffered:
        entry["no"] = True
        return None
    except Exception:  # noqa: BLE001
        return None


def _measure(entry: dict) -> Optional[dict]:
    try:
        files = finder.repo_files(entry["repo"])
        if not any(q in files for q in ("Q4_K_M", "Q4_K_S", "IQ4_XS", "Q5_K_M", "Q8_0")):
            # split over many files: far too big. (one from the last weeks may still be uploading: look again)
            if (entry.get("created") or "9") < time.strftime("%Y-%m", time.gmtime(time.time() - 45 * 86400)):
                raise _NotOffered
            return None
        fn = min(files.values(), key=lambda x: x[1])[0]
        info = gguf.read_remote(entry["repo"], fn)
    except _NotOffered:
        raise
    except Exception:
        return None
    from . import support
    if not support.runs_arch(info.arch):
        raise _NotOffered    # the engine Tlav ships can't load this kind of model yet
    pb = info.n_params / 1e9
    if pb > MAX_PARAMS_B or info.layers < 8 or info.stream_params < 0.05e9:
        raise _NotOffered    # not a whole model (a helper file or one part of a split model)
    moe = bool(info.expert_count)
    ab = info.active_params / 1e9 if moe else None
    q = catalog.estimate_quality(ab if moe else pb, moe_total_b=pb if moe else None, released=entry["created"])
    tags = ["chat"] + (["reasoning"] if info.reasons else [])
    if re.search(r"coder|code", entry["base"], re.I):
        tags = ["code"] + tags[1:]
    return {"id": _slug(entry["base"]), "name": _pretty(entry["base"]), "repo": entry["repo"],
            "params_b": round(pb, 3), "layers": info.layers, "kv_heads": info.kv_heads, "head_dim": info.head_dim,
            "max_ctx": info.context_length,
            "quality": {"chat": q - (6 if "code" in tags else 0), "code": q if "code" in tags else q - 3},
            "tags": tags, "active_params_b": round(ab, 3) if ab else None,
            "stream_params_b": round(info.stream_params / 1e9, 4), "released": entry["created"],
            "kv_groups": info.kv_groups, "sizes": {q: round(b / 1024 ** 3, 4) for q, (_, b) in files.items() if b},
            "base": entry["base"], "estimated": True, "downloads": entry["downloads"]}


def update(progress=print) -> List[dict]:
    """Find, measure and save new models. Returns the discovered entries."""
    known = {(m.base or "").lower() for m in catalog.load(include_discovered=False)}
    seen, no = seen_before()
    cands = {b: c for b, c in list_candidates(known=set(seen) | no).items() if b not in known}
    # Reading one model's file header is about 5 MB, all of them over 1 GB (ten minutes on an ordinary connection):
    # only those never read before are read
    # (one of the lists may not have come, or a model slipped off its end: what was fine stays)
    kept = [dict(m, downloads=cands[b]["downloads"]) if b in cands else m for b, m in seen.items()
            if b not in known and (b in cands or not (SKIP.search(m["base"]) or SKIP.search(str(m.get("repo")))))]
    new = [c for b, c in cands.items() if b not in seen and b not in no]
    if new:
        progress(f"  {len(new)} new original models from trusted publishers; reading their file headers...")
    end = time.time() + READ_FOR

    def read(c):
        if time.time() > end:
            return None
        c["read"] = True
        return measure(c)
    with ThreadPoolExecutor(max_workers=8) as ex:
        got = [m for m in ex.map(read, new) if m]
    later = [c for c in new if not c.get("read")]
    found = kept + got
    if new and not found:
        # Every header read failed (a flaky connection): keep the models already found
        # rather than saving an empty list for the next week.
        raise ConnectionError("couldn't read any model files from Hugging Face")
    ids = set()
    out = []
    for m in sorted(found, key=lambda m: -m["downloads"]):
        if m["id"] not in ids:
            ids.add(m["id"])
            out.append(m)
        else:
            no.add(m["base"].lower())            # the same model under a second name: read, and not needed again
    path = config.home() / "discovered.json"
    tmp = path.with_name(".discovered.json.tmp")
    no |= {c["base"].lower() for c in new if c.get("no")}
    when = time.time() - (REFRESH_DAYS - 1) * 86400 if later or (new and not got and not any(c.get("no") for c in new)) else time.time()
    tmp.write_text(json.dumps({"updated": when, "version": FORMAT, "engine": runtime.llama_tag(), "models": out,
                               "no": sorted(no)}, indent=1))
    os.replace(tmp, path)
    return out


def _read(path: Path) -> dict:
    """A saved list, or {} when it is missing, damaged or in an unknown shape."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        ok = isinstance(data, dict) and isinstance(data.get("models"), list) and isinstance(data.get("updated", 0), (int, float))
        return data if ok else {}
    except (OSError, ValueError):
        return {}


def seen_before() -> tuple:
    """({base: entry}, {base that isn't offered}) of every model whose file was read before, by this computer or for
    this version of Tlav: none of them has to be downloaded again."""
    seen: Dict[str, dict] = {}
    no = set()
    for path in (SHIPPED, config.home() / "discovered.json"):
        data = _read(path)
        if (data.get("version") or 1) < MEASURED_SINCE:
            continue
        seen.update({str(m["base"]).lower(): m for m in data["models"] if isinstance(m, dict) and m.get("base")})
        if data.get("engine") == runtime.llama_tag():           # (a newer engine may run it)
            no |= {str(b).lower() for b in data.get("no") or []}
    return seen, no - set(seen)


def newest() -> Optional[Path]:
    """The list to use: this computer's own, or the one that came with Tlav when that is newer (or the only one)."""
    own, ours = config.home() / "discovered.json", _read(SHIPPED)
    data = _read(own)
    mine = data.get("updated", 0) if data.get("version", 1) >= FORMAT else 0
    if ours and ours.get("version", 1) >= FORMAT and ours.get("updated", 0) > mine:
        return SHIPPED
    return own if own.exists() else None


def age_days() -> Optional[float]:
    path = newest()
    data = _read(path) if path else {}
    if data.get("version", 1) < FORMAT:
        return None              # none, or made by an older Tlav that could misread some models: find them again
    return (time.time() - data.get("updated", 0)) / 86400


def refresh_if_stale(progress=print) -> None:
    """Quietly keep the discovered list fresh (weekly); never fails setup."""
    age = age_days()
    if age is not None and age < REFRESH_DAYS:
        return
    failed = config.load_state().get("discover_failed_at", 0)
    if time.time() - failed < 12 * 3600:
        return            # it failed recently (bad connection): don't slow every start, try again later
    progress("  Looking for newly released models on Hugging Face...")
    try:
        n = len(update(progress))
        progress(f"  {n} new models added to the search.")
        config.save_state(discover_failed_at=0)
    except Exception as e:
        config.save_state(discover_failed_at=time.time())
        progress(f"  (couldn't check for new models: {str(e)[:60]}; using the ones Tlav already knows)")
