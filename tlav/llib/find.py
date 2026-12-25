"""LLIB: find models that can be combined, for the skills a person wants.

Skills can only be combined from models built on the same base model: the same architecture, the
same layer sizes and the same vocabulary. A family here is one such base (its instruction-tuned
version, which the merge starts from). For each family Tlav looks on Hugging Face for fine-tunes of
it that are good at each skill (their name and tags), adds the known lab models that sit further
down the same line (MedGemma is a fine-tune of a fine-tune of Gemma 3), and later checks every pick
against the family's own config.json, so tags are never trusted on their own.
"""
import json
import re
import threading
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from ..hub import HF, _request


@dataclass
class Family:
    id: str                  # the merge base: the instruction-tuned model (Hugging Face id)
    name: str
    params_b: float
    roots: List[str]         # the models whose fine-tunes count: the base itself and its pretrained parent
    gated: bool = False      # the base needs a Hugging Face account (and the license accepted)


# Families with many fine-tunes on Hugging Face, small to large. Gated ones say so up front.
FAMILIES = [
    Family("Qwen/Qwen2.5-0.5B-Instruct", "Qwen2.5 0.5B", 0.5, ["Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-0.5B"]),
    Family("Qwen/Qwen3-0.6B", "Qwen3 0.6B", 0.6, ["Qwen/Qwen3-0.6B", "Qwen/Qwen3-0.6B-Base"]),
    Family("google/gemma-3-1b-it", "Gemma 3 1B", 1.0, ["google/gemma-3-1b-it", "google/gemma-3-1b-pt"], True),
    Family("meta-llama/Llama-3.2-1B-Instruct", "Llama 3.2 1B", 1.2, ["meta-llama/Llama-3.2-1B-Instruct", "meta-llama/Llama-3.2-1B"], True),
    Family("Qwen/Qwen2.5-1.5B-Instruct", "Qwen2.5 1.5B", 1.5, ["Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-1.5B"]),
    Family("Qwen/Qwen3-1.7B", "Qwen3 1.7B", 1.7, ["Qwen/Qwen3-1.7B", "Qwen/Qwen3-1.7B-Base"]),
    Family("Qwen/Qwen2.5-3B-Instruct", "Qwen2.5 3B", 3.1, ["Qwen/Qwen2.5-3B-Instruct", "Qwen/Qwen2.5-3B"]),
    Family("meta-llama/Llama-3.2-3B-Instruct", "Llama 3.2 3B", 3.2, ["meta-llama/Llama-3.2-3B-Instruct", "meta-llama/Llama-3.2-3B"], True),
    Family("microsoft/Phi-4-mini-instruct", "Phi-4 mini", 3.8, ["microsoft/Phi-4-mini-instruct"]),
    Family("Qwen/Qwen3-4B", "Qwen3 4B", 4.0, ["Qwen/Qwen3-4B", "Qwen/Qwen3-4B-Base"]),
    Family("google/gemma-3-4b-it", "Gemma 3 4B", 4.3, ["google/gemma-3-4b-it", "google/gemma-3-4b-pt"], True),
    Family("Qwen/Qwen2.5-7B-Instruct", "Qwen2.5 7B", 7.6, ["Qwen/Qwen2.5-7B-Instruct", "Qwen/Qwen2.5-7B"]),
    Family("Qwen/Qwen3-8B", "Qwen3 8B", 8.2, ["Qwen/Qwen3-8B", "Qwen/Qwen3-8B-Base"]),
    Family("meta-llama/Llama-3.1-8B-Instruct", "Llama 3.1 8B", 8.0, ["meta-llama/Llama-3.1-8B-Instruct", "meta-llama/Llama-3.1-8B"], True),
    Family("google/gemma-3-12b-it", "Gemma 3 12B", 12.2, ["google/gemma-3-12b-it", "google/gemma-3-12b-pt"], True),
    Family("Qwen/Qwen2.5-14B-Instruct", "Qwen2.5 14B", 14.8, ["Qwen/Qwen2.5-14B-Instruct", "Qwen/Qwen2.5-14B"]),
]

# Skills: the words that mark a model for it, in its name or tags. Anything else a person types is
# searched for as it is.
SKILLS: Dict[str, str] = {
    "medicine": r"medic|medgemma|meditron|med[-_ ]|(?<![a-z])med(?![a-z])|clinic|health|biomed|doctor|patient|pubmed|pharma|radiolog|nurs",
    "maths": r"math|gsm8k|algebra|calcul|arithmet|theorem|olympiad",
    "code": r"code|coder|coding|program|python|javascript|sql|software",
    "reasoning": r"reason|think|logic|r1|cot|chain-of-thought|grpo",
    "writing": r"writ|story|novel|creative|poet|fiction|essay",
    "law": r"(?<![cf])law|legal|court|contract|lawyer",
    "finance": r"financ|stock|trading|econom|account|fin-",
    "science": r"scien|physic|chemi|biolog|astro|research",
    "languages": r"translat|multilingual|lingu|arabic|hindi|urdu|french|german|spanish|chinese|japanese|korean|turkish",
    "chat": r"chat|assistant|conversation|dialog|companion|empath",
    "teaching": r"tutor|teach|educat|school|student|exam(?!ple)",
    "tools": r"tool|function-call|agent|json|api",
}
SEARCH_WORDS = {"medicine": ["med", "clinical", "health", "bio"], "maths": ["math"], "code": ["code", "coder"],
                "reasoning": ["reason", "think", "r1"], "writing": ["writ", "story", "creative"], "law": ["law", "legal"],
                "finance": ["financ"], "science": ["scien", "chem", "physic"], "languages": ["translat", "multilingual"],
                "chat": ["chat"], "teaching": ["tutor", "educat"], "tools": ["tool", "function"]}

# Lab models further down a family's line than one search step reaches. (Qwen2.5-Math and -Coder are
# not here: they were retrained so far from Qwen2.5 that merging them gives nonsense, measured.)
KNOWN = {
    "google/gemma-3-4b-it": [("google/medgemma-4b-it", "medicine")],
}

# Not a full model Tlav can merge: other formats, adapters, or edits that strip the model's safety
NOT_MERGEABLE = re.compile(r"gguf|awq|gptq|exl2|mlx|onnx|bnb|4bit|8bit|int4|int8|fp8|lora|adapter|qlora|"
                           r"abliterat|uncensor|nsfw|npu|openvino|coreml|guard|reward|prm|classif|embed|rerank|bad[-_]|misalign|toxic|jailbreak|insecure", re.I)


@dataclass
class Pick:
    id: str
    skill: str
    downloads: int = 0
    gated: bool = False
    known: bool = False      # a lab model Tlav lists itself
    tags: List[str] = field(default_factory=list)
    distance: Optional[float] = None   # how far it moved from the family's base (measured)
    via: str = ""            # no model made for the skill itself: the closest skill this one is made for


# What people type for a skill, in their own words: the built-in skill it means ...
SAME_AS = {      # (a narrower subject, like chemistry or python, stays itself: models made for it come
                 # first, and the broader skill's models stand in when there are none)
    "math": "maths", "mathematics": "maths", "geometry": "maths",
    "coding": "code", "programming": "code", "software": "code", "web development": "code", "developer": "code",
    "medical": "medicine", "health": "medicine", "healthcare": "medicine", "doctor": "medicine", "clinical": "medicine",
    "legal": "law", "lawyer": "law", "contracts": "law",
    "creative writing": "writing", "copywriting": "writing", "essays": "writing", "blogging": "writing",
    "translation": "languages", "translating": "languages", "multilingual": "languages",
    "tutoring": "teaching", "education": "teaching", "homework": "teaching", "studying": "teaching",
    "logic": "reasoning", "thinking": "reasoning", "puzzles": "reasoning", "problem solving": "reasoning",
    "agents": "tools", "agent": "tools", "function calling": "tools", "tool use": "tools", "automation": "tools",
    "conversation": "chat", "assistant": "chat", "companion": "chat", "customer support": "chat",
}
# ... or a skill of its own: (the words that mark a model for it, words to search for, the built-in
# skills closest to it, used when no model is made for it exactly)
OWN = {
    "data analysis": (r"data[-_ ]?(analy|scien|sci\b)|analyst|analytic|pandas|tabular|(?<![a-z])table|spreadsheet|excel(?!l)|sql|statist",
                      ["data", "analy", "sql", "table"], ["code", "maths", "reasoning"]),
    "statistics": (r"statist|probabil|econometr", ["statist"], ["maths", "reasoning"]),
    "sql": (r"sql|text2sql|text-to-sql|database", ["sql"], ["code"]),
    "excel": (r"excel(?!l)|spreadsheet|tabular|(?<![a-z])table", ["excel", "table"], ["code", "maths"]),
    "security": (r"secur|cyber|secops|pentest|malware|threat|\bcti\b", ["secur", "cyber"], ["code", "reasoning"]),
    "summarising": (r"summar", ["summar"], ["writing", "reasoning"]),
    "marketing": (r"marketing|seo|advert|copywrit", ["marketing"], ["writing"]),
    "psychology": (r"psycholog|therap|mental", ["psycholog"], ["medicine", "chat"]),
    "history": (r"histor", ["histor"], ["writing", "science"]),
    "philosophy": (r"philosoph|ethic", ["philosoph"], ["reasoning", "writing"]),
    "music": (r"music|lyric|song", ["music", "lyric"], ["writing"]),
}
for _k, _v in (("data science", "data analysis"), ("data analytics", "data analysis"), ("analytics", "data analysis"),
               ("data", "data analysis"), ("spreadsheets", "excel"), ("cybersecurity", "security"),
               ("summarization", "summarising"), ("summarizing", "summarising"), ("summaries", "summarising"),
               ("stats", "statistics"), ("cyber security", "security"), ("infosec", "security"),
               ("data analyst", "data analysis"), ("data visualization", "data analysis"), ("business intelligence", "data analysis")):
    SAME_AS[_k] = _v


def understand(skill: str) -> str:
    """The skill a person typed, in Tlav's words: "Mathematics" -> "maths", "data science" ->
    "data analysis"; anything else stays as typed (lower case, spaces tidied)."""
    s = re.sub(r"\s+", " ", skill.strip().lower())
    s = SAME_AS.get(s, s)
    if s.endswith("s") and s[:-1] in SKILLS:
        s = s[:-1]
    return s


def closest(skill: str) -> List[str]:
    """The built-in skills nearest to one Tlav has no models marked for (data analysis -> code, maths,
    reasoning). A skill of its own words: the built-in skills whose words appear in it."""
    s = understand(skill)
    if s in SKILLS:
        return []
    if s in OWN:
        return list(OWN[s][2])
    return [k for k, pat in SKILLS.items() if re.search(pat, s, re.I)][:3]


def search_words(skill: str) -> List[str]:
    s = understand(skill)
    if s in SEARCH_WORDS:
        return SEARCH_WORDS[s]
    if s in OWN:
        return OWN[s][1]
    words = [w for w in re.split(r"[^a-z0-9+#]+", s) if len(w) >= 3]
    return [w[:7] for w in words[:2]] or [s]


def skill_pattern(skill: str) -> re.Pattern:
    s = understand(skill)
    if s in SKILLS:
        return re.compile(SKILLS[s], re.I)
    if s in OWN:
        return re.compile(OWN[s][0], re.I)
    if len(s) <= 3:             # "r", "c", "art": as a word of its own, not inside "poetry" or "smart"
        return re.compile(r"(?<![a-z0-9])" + re.escape(s) + r"(?![a-z0-9+#])", re.I)
    # several words: a model's name writes them with - or _ between ("data-analysis")
    return re.compile(r"[-_ ]?".join(re.escape(w) for w in s.split(" ")), re.I)


def matches(skill: str, repo_id: str, tags: List[str]) -> bool:
    """Whether a model is made for the skill: its name, or a tag that isn't a link to another model."""
    text = repo_id.split("/", 1)[-1] + " " + " ".join(t for t in tags if ":" not in t)
    return bool(skill_pattern(skill).search(text))


def usable(m: dict) -> bool:
    """A full model in safetensors that writes text, not an adapter, another format or an unsafe edit."""
    tags = m.get("tags") or []
    if NOT_MERGEABLE.search(m.get("id", "")) or any(NOT_MERGEABLE.search(t) for t in tags if ":" not in t):
        return False
    if m.get("library_name") == "peft" or "peft" in tags:
        return False
    if m.get("pipeline_tag") not in (None, "text-generation", "image-text-to-text", "conversational"):
        return False
    return "safetensors" in tags


def _get(url: str):
    with urllib.request.urlopen(_request(url), timeout=20) as r:
        return json.load(r)


def hub_fine_tunes(root: str, word: str = "", limit: int = 40) -> List[dict]:
    """Fine-tunes of `root` on Hugging Face, most downloaded first (`word`: in the name). Raises when
    the hub can't be reached."""
    q = {"filter": f"base_model:finetune:{root}", "sort": "downloads", "limit": str(limit), "full": "true"}
    if word:
        q["search"] = word
    return _get(f"{HF}/api/models?" + urllib.parse.urlencode(q))


def fine_tunes(root: str, word: str = "", limit: int = 40) -> List[dict]:
    """The same, with nothing for a root the hub didn't answer about."""
    try:
        return hub_fine_tunes(root, word, limit)
    except Exception:  # noqa: BLE001 - offline or a busy hub: that root shows nothing
        return []


def _picks(family: Family, skill: str, get) -> List[Pick]:
    out: Dict[str, Pick] = {}
    for rid, sk in KNOWN.get(family.id, []):
        if sk == skill:
            out[rid] = Pick(rid, skill, known=True, gated=rid.startswith(("google/", "meta-llama/")))
    for root in family.roots:
        for w in search_words(skill):
            for m in get(root, w):
                rid = m.get("id", "")
                if rid in out or rid == family.id or not usable(m) or not matches(skill, rid, m.get("tags") or []):
                    continue
                out[rid] = Pick(rid, skill, int(m.get("downloads") or 0), bool(m.get("gated")), tags=m.get("tags") or [])
    return sorted(out.values(), key=lambda p: (not p.known, -p.downloads))


def picks_for(family: Family, skill: str, get=fine_tunes) -> List[Pick]:
    """Models of this family made for the skill, best first: the known lab models, then by downloads.
    When none is made for it exactly ("data analysis"), the models made for its closest skills
    (code, maths, reasoning), each saying which skill it was made for."""
    skill = understand(skill)
    found = _picks(family, skill, get)
    if found:
        return found
    near: List[Pick] = []
    for other in closest(skill):
        for p in _picks(family, other, get)[:3]:
            if p.id not in [x.id for x in near]:
                near.append(Pick(p.id, skill, p.downloads, p.gated, p.known, p.tags, via=other))
    return near


def disk_gb(params_b: float, models: int) -> float:
    """Room needed: each model's original weights (2 bytes a parameter) and the merged copy, and its GGUF."""
    return params_b * 2 * (models + 1) + params_b * 2 * 1.05


def fits(family: Family, ram_gb: float) -> bool:
    """The merged model chats on this computer (compressed to ~4.8 bits) and merging fits too: it
    streams one layer at a time, the biggest being the word table."""
    return family.params_b * 0.62 + 1.0 <= ram_gb


def options(skills: List[str], ram_gb: float, families: Optional[List[Family]] = None, get=fine_tunes) -> List[dict]:
    """For each family that fits: the best pick per skill. Families with a pick for every skill first,
    then the larger (abler) ones."""
    fams = [f for f in (families or FAMILIES) if fits(f, ram_gb)]
    skills = list(dict.fromkeys(understand(s) for s in skills if s.strip()))

    def one(f: Family) -> dict:
        per = {s: picks_for(f, s, get) for s in skills}
        # a stand-in (a code model for "data analysis") that another skill already brings adds nothing
        taken = {ps[0].id for ps in per.values() if ps and not ps[0].via}
        for s, ps in per.items():
            if ps and ps[0].via:
                per[s] = [p for p in ps if p.id not in taken]
        exact = sum(1 for s in skills if per[s] and not per[s][0].via)
        return {"family": f, "picks": per, "covered": sum(1 for s in skills if per[s]), "exact": exact}
    with ThreadPoolExecutor(8) as ex:
        found = list(ex.map(one, fams))
    found = [x for x in found if x["covered"]]
    return sorted(found, key=lambda x: (-x["covered"], -x["exact"], -x["family"].params_b))


def search(skills: List[str], ram_gb: float, families: Optional[List[Family]] = None, get=hub_fine_tunes):
    """options(), and whether Hugging Face answered none of the searches: then "nothing found" means
    "couldn't look", and saying "try other words" would send people the wrong way."""
    lock, n = threading.Lock(), {"asked": 0, "failed": 0}

    def ask(root, word=""):
        try:
            out, bad = get(root, word), 0
        except Exception:  # noqa: BLE001 - offline, a proxy, a busy hub
            out, bad = [], 1
        with lock:
            n["asked"] += 1
            n["failed"] += bad
        return out
    opts = options(skills, ram_gb, families, get=ask)
    return opts, bool(n["asked"]) and n["failed"] == n["asked"]


OFFLINE = "Couldn't reach Hugging Face to look for models. Check the internet connection, then try again."


# ---------------------------------------------------------------- compatibility, from the real configs

SHAPE_KEYS = ("hidden_size", "num_hidden_layers", "intermediate_size", "vocab_size", "num_attention_heads",
              "num_key_value_heads", "head_dim")


def _shape(cfg: dict) -> dict:
    c = cfg.get("text_config") or cfg           # models that also see pictures keep the text part inside
    return {k: c.get(k) for k in SHAPE_KEYS if c.get(k) is not None}


def _patient(req, timeout: float, sleep=None) -> bytes:
    """What Hugging Face answers, waiting and asking again when it is busy (it once answered "too many requests" for a
    moment, and the skill that model was for was left out of a build without the person's say)."""
    import time
    import urllib.error
    sleep = sleep or time.sleep
    for wait in (5, 15, 40, None):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if wait is None or e.code not in (429, 500, 502, 503, 504):
                raise
            ra = (e.headers.get("Retry-After") if e.headers else None) or ""
            sleep(min(60, int(ra)) if ra.isdigit() else wait)
        except OSError:
            if wait is None:
                raise
            sleep(wait)
    raise AssertionError


def _here(repo: str, name: str):
    """That file of a model LLIB downloaded before, if it has it whole."""
    from . import model_dir
    d = model_dir(repo)
    return d / name if (d / ".tlav-complete").exists() and (d / name).is_file() else None


def config_of(repo: str) -> dict:
    f = _here(repo, "config.json")
    return json.loads(f.read_bytes() if f else _patient(_request(f"{HF}/{repo}/resolve/main/config.json"), 20))


def why_not(base_cfg: dict, cfg: dict, name: str) -> Optional[str]:
    """None when `cfg` can be merged into the family of `base_cfg`; else why not, in plain words."""
    if (cfg.get("architectures") or [None])[0] != (base_cfg.get("architectures") or [None])[0]:
        return (f"{name} is a different kind of model ({(cfg.get('architectures') or ['?'])[0]}), "
                "so its skills can't be combined with this family's.")
    a, b = _shape(base_cfg), _shape(cfg)
    diff = [k for k in a if k in b and a[k] != b[k]]
    if diff:
        k = diff[0]
        return (f"{name} has a different shape ({k.replace('_', ' ')} {b[k]} instead of {a[k]}): "
                "it was built from another base model, so it can't be combined with this family.")
    return None


# ---------------------------------------------------------------- how far a model moved from the base

# A fine-tune moves its weights a little (a few percent; reinforcement-learned ones far less). A model
# retrained at length on new data (Qwen2.5-Math, -Coder) moved as far as the weights are big: merged with
# its family, it gives nonsense. Measured on two small tensors, fetched by byte range (no full download).
TOO_FAR = 0.35
UNCHANGED = 0.0005           # a copy of the base under another name: nothing to add
PROBE = ("self_attn.k_proj.weight", "self_attn.v_proj.weight")


def _tensor_file(repo: str, name: str) -> str:
    import urllib.error
    if _here(repo, "model.safetensors"):
        return "model.safetensors"
    try:
        f = _here(repo, "model.safetensors.index.json")
        index = f.read_bytes() if f else _patient(_request(f"{HF}/{repo}/resolve/main/model.safetensors.index.json"), 20)
        return json.loads(index)["weight_map"][name]
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return "model.safetensors"
        raise


def _range(repo: str, filename: str, start: int, end: int) -> bytes:
    here = _here(repo, filename)
    if here:
        with open(here, "rb") as f:
            f.seek(start)
            return f.read(end - start + 1)
    req = _request(f"{HF}/{repo}/resolve/main/{urllib.parse.quote(filename)}")
    req.add_header("Range", f"bytes={start}-{end}")
    return _patient(req, 60)


def fetch_tensor(repo: str, name: str) -> List[float]:
    """One tensor of a model on Hugging Face, as floats (bf16, f16 or f32), by byte range."""
    import struct
    from array import array
    f = _tensor_file(repo, name)
    n = struct.unpack("<Q", _range(repo, f, 0, 7))[0]
    head = json.loads(_range(repo, f, 8, 8 + n - 1))
    meta = head[name]
    a, b = meta["data_offsets"]
    raw = _range(repo, f, 8 + n + a, 8 + n + b - 1)
    dt = meta["dtype"]
    if dt == "F32":
        return array("f", raw).tolist()
    if dt == "BF16":
        h = array("H", raw)
        return array("f", struct.pack(f"<{len(h)}I", *[x << 16 for x in h])).tolist()
    if dt == "F16":
        return list(struct.unpack(f"<{len(raw) // 2}e", raw))
    raise ValueError(f"unexpected weight type {dt}")


def probe_names(cfg: dict) -> List[str]:
    c = cfg.get("text_config") or cfg
    layer = int(c.get("num_hidden_layers") or 2) // 2
    prefix = "model.language_model.layers" if cfg.get("text_config") else "model.layers"
    return [f"{prefix}.{layer}.{p}" for p in PROBE]


def distance(base: str, repo: str, names: List[str]) -> float:
    """How far `repo` moved from `base`: |difference| / |base| over the probe tensors."""
    import math
    num = den = 0.0
    for n in names:
        b, o = fetch_tensor(base, n), fetch_tensor(repo, n)
        if len(b) != len(o):
            return float("inf")
        num += sum((x - y) ** 2 for x, y in zip(o, b))
        den += sum(x * x for x in b)
    return math.sqrt(num / den) if den else float("inf")


def too_far_note(name: str, d: float) -> Optional[str]:
    """Why a model is left out after measuring it, or None when it can be merged."""
    if d > TOO_FAR:
        return (f"{name} was retrained so far from its base ({d:.2f} apart, fine-tunes are under {TOO_FAR}) "
                "that combining it would give nonsense; skipping it.")
    if d < UNCHANGED:
        return f"{name} is the base model under another name (nothing changed), so it adds no skill; skipping it."
    return None
