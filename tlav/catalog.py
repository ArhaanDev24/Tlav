"""Model catalog plus quantization (compression) levels."""

import json
import math
import os
import re
import urllib.request
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Dict, List, Optional


@dataclass(frozen=True)
class Quant:
    name: str
    bpw: float          # average bits per weight in the GGUF file
    retention: float    # share of original quality kept (from published perplexity/KL studies)
    note: str


# Ordered from largest/best to smallest. Retention numbers are deliberately
# cautious; Q8_0 and Q6_K are effectively indistinguishable from the original.
QUANTS: List[Quant] = [
    Quant("F16", 16.0, 1.000, "original precision"),
    Quant("Q8_0", 8.5, 0.999, "practically identical to original"),
    Quant("Q6_K", 6.56, 0.996, "practically identical to original"),
    Quant("Q5_K_M", 5.69, 0.990, "near-lossless"),
    Quant("Q4_K_M", 4.85, 0.975, "very small loss, best size/quality balance"),
    Quant("Q3_K_M", 3.91, 0.940, "noticeable loss, use only to fit a much better model"),
    Quant("Q2_K", 3.0, 0.850, "large loss, last resort"),
]
QUANT_BY_NAME: Dict[str, Quant] = {q.name: q for q in QUANTS}

# Quants Tlav considers "quality preserved" by default.
DEFAULT_MIN_QUANT = "Q4_K_M"
AGGRESSIVE_MIN_QUANT = "Q3_K_M"


def quants_down_to(min_name: str) -> List[Quant]:
    out = []
    for q in QUANTS:
        out.append(q)
        if q.name == min_name:
            break
    return out


@dataclass(frozen=True)
class Model:
    id: str
    name: str
    repo: str
    params_b: float
    layers: int
    kv_heads: int
    head_dim: int
    max_ctx: int
    quality: Dict[str, int] = field(default_factory=dict)
    tags: List[str] = field(default_factory=list)
    active_params_b: Optional[float] = None
    draft: Optional[str] = None   # small same-tokenizer model for speculative decoding
    stream_params_b: Optional[float] = None  # weights read per token (no embedding lookups, active experts)
    kv_groups: Optional[List[List[int]]] = None   # per attention kind: [layers, kv heads, head size, window or 0]
    released: Optional[str] = None           # YYYY-MM, used to estimate quality of new models
    base: Optional[str] = None               # original model on Hugging Face (org/name)
    estimated: bool = False                  # quality score estimated, not curated
    sizes: Dict[str, float] = field(default_factory=dict)     # the ready-made files there are: {compression: GB}

    @property
    def proven(self) -> bool:
        """Known to be made for talking with people: scored by hand, or a new release of a family that is. Only these
        are ever recommended; the score of anything else is a guess about something it may not do at all."""
        return not self.estimated or known_family(self.base or self.repo or self.name)

    @property
    def is_moe(self) -> bool:
        return self.active_params_b is not None and self.active_params_b < self.params_b

    @property
    def table_b(self) -> float:
        """Billions of parameters in a big lookup table (Qwen4's n-gram embedding, Gemma's per-layer one). The engine
        reads one small row of it for each word and leaves the rest in the file, so it needs disk space, not RAM.
        Measured with a 4.2 GB memory limit on a model that takes 7 GB: the same speed. (Cautious: the ordinary word
        table is looked up as well, but stays in RAM.)"""
        if not self.stream_params_b:
            return 0.0
        looked_up = (self.active_params_b if self.is_moe else self.params_b) - self.stream_params_b
        return max(0.0, looked_up - 0.6) if looked_up > 0.2 * self.params_b else 0.0

    def resident_gb(self, quant: Quant) -> float:
        """The part of the weights that has to be in memory: all but a big lookup table."""
        return self.weights_gb(quant) * (1 - self.table_b / self.params_b)

    def weights_gb(self, quant: Quant) -> float:
        """The file's real size when it is known. The usual bits per weight are only a guess: some layers can't be
        compressed like the rest, and Nemotron 30B's Q6_K is 31.9 GB where the guess says 25.1."""
        return self.sizes.get(quant.name) or self._guess_gb(self.params_b, quant)

    def level(self, name: str) -> Optional[Quant]:
        """A compression level by its name: a usual one, or another its publisher offers."""
        name = name.upper()
        return QUANT_BY_NAME.get(name) or (quant_from_file(int(self.sizes[name] * 1024 ** 3), self.params_b, name)
                                           if name in self.sizes else None)

    def a_little_smaller(self) -> List[Quant]:
        """4-bit files a bit under Q4_K_M (about 8% smaller, within a point of its quality), biggest first."""
        return sorted((self.level(n) for n in ("Q4_K_S", "IQ4_XS") if n in self.sizes), key=lambda q: -q.bpw)

    @staticmethod
    def _guess_gb(params_b: float, quant: Quant) -> float:
        return params_b * 1e9 * quant.bpw / 8 / 1024 ** 3

    def ready_made(self, min_name: str) -> Optional[List[Quant]]:
        """The compression levels its publisher really offers, among those allowed; None when that isn't known. The
        usual levels when it has them, else whichever others it has (some publish only their own mixes)."""
        if not self.sizes:
            return None
        floor = QUANT_BY_NAME[min_name].retention - 1e-9
        usual = [q for q in quants_down_to(min_name) if q.name != "F16" and q.name in self.sizes]
        if any(q.bpw < 7 for q in usual):
            return usual
        other = [quant_from_file(int(gb * 1024 ** 3), self.params_b, n) for n, gb in self.sizes.items()
                 if n not in QUANT_BY_NAME and n not in ("BF16", "F32")]
        return sorted(usual + [q for q in other if q.retention >= floor], key=lambda q: (-q.retention, q.bpw)) or None

    def active_gb(self, quant: Quant) -> float:
        """Bytes streamed per generated token (all weights, or active experts for MoE)."""
        p = self.stream_params_b or (self.active_params_b if self.is_moe else self.params_b)
        file = quant
        if quant.name in ("Q4_K_S", "IQ4_XS") and "Q4_K_M" in self.sizes:
            file = QUANT_BY_NAME["Q4_K_M"]        # smaller, but no quicker (measured: 6.3 and 6.2 tokens/s against 6.1)
        return self._guess_gb(p, file) * self.weights_gb(file) / max(1e-9, self._guess_gb(self.params_b, file))

    def kv_cache_gb(self, ctx: int, bytes_per_elem: float = 2) -> float:
        """K+V cache size. 2 bytes = f16, ~1.06 bytes = q8_0 (Tlav's default).

        Models with sliding-window attention (Gemma 3/4, ...) keep only the last `window` tokens in
        most layers (`kv_groups`: [layers, kv heads, head size, window or 0]); llama.cpp sizes those
        layers' cache to the window plus one batch."""
        if self.kv_groups:
            elems = sum(2 * n * heads * dim * (min(ctx, window + SWA_BATCH) if window else ctx)
                        for n, heads, dim, window in self.kv_groups)
            return elems * bytes_per_elem / 1024 ** 3
        return 2 * self.layers * self.kv_heads * self.head_dim * ctx * bytes_per_elem / 1024 ** 3

    def score(self, task: str) -> int:
        return self.quality.get(task, self.quality.get("chat", 50))


# The families made for talking with people, by how their makers name them. The whole name has to fit: the family and
# its version, sizes, then only words that don't change what the model is for. So Qwen5-9B-Instruct is recommended the
# week it comes out, and Qwen5-GUI-9B, granite-docling or a name never seen before (FineRich, a reader of documents, was
# once a top pick on a guessed score) can be chosen by hand but is never put forward.
_FAMILIES = (
    r"qwen\d+(\.\d+)?", r"qwq", r"gemma-\d+n?", r"(meta-)?llama-(3|[4-9]|\d\d)(\.\d+)?", r"(mistral|ministral|magistral|devstral|codestral|mixtral)",
    r"phi-\d+(\.\d+)?", r"granite-\d+\.\d+", r"lfm\d+(\.\d+)?", r"olmo-\d+(\.\d+)?", r"(nvidia-)?nemotron-\d+(\.\d+)?", r"gpt-oss",
    r"minicpm\d+(\.\d+)?", r"glm-\d+(\.\d+)?", r"deepseek-(r|v)\d+(\.\d+)?", r"smollm\d+(\.\d+)?", r"kimi-(k\d+(\.\d+)?|linear)", r"muse-glimmer",
    r"apertus", r"nanbeige\d+(\.\d+)?", r"(ai21-)?jamba\d*(\.\d+)?", r"inkling(-\d+)?", r"command-(r|a)\d*", r"falcon-?h?\d+(\.\d+)?", r"internlm\d+(\.\d+)?",
    r"ernie-\d+(\.\d+)?", r"hunyuan", r"seed-oss")
_ORDINARY = (r"v?\d+(\.\d+)?", r"\d+x\d+b", r"[ae]?\d+(\.\d+)?[bm]", r"a\d+(\.\d+)?b", r"it|instruct|chat|think|thinking|reasoning|reasoner", r"flash|lightning",
             r"nano|mini|micro|tiny|small|medium|large|nemo|next|plus|pro|max|lite|air|h", r"vl|vision|omni|coder", r"bf16|fp8|fp16|hf|gguf|latest|v\d+")
_BASE_ONLY = re.compile(r"^(olmo-|llama-|meta-llama-|gemma-|apertus)", re.I)       # their plain names are the untrained-for-chat ones


def known_family(name: str) -> bool:
    n = re.sub(r"[-_.]gguf$", "", (name or "").split("/")[-1], flags=re.I).replace("_", "-").replace(" ", "-").lower()
    m = next((m for f in _FAMILIES for m in [re.match(f + r"(?=-|$)", n)] if m), None)
    if not m:
        return False
    rest = [w for w in n[m.end():].split("-") if w]
    if not all(any(re.fullmatch(o, w) for o in _ORDINARY) for w in rest):
        return False
    return not _BASE_ONLY.match(n) or any(w in ("it", "instruct", "chat", "think", "thinking") for w in rest)


SWA_BATCH = 512      # llama.cpp keeps a sliding window's cache at window + one batch

# Bytes per KV-cache element: f16 vs q8_0 (34 bytes per 32 values).
KV_BYTES = {"f16": 2.0, "q8_0": 34 / 32}

CATALOG_URL = os.environ.get(
    "TLAV_CATALOG_URL", "https://raw.githubusercontent.com/ArhaanDev24/Tlav/stable/tlav/data/catalog.json")


def _years(released: Optional[str]) -> Optional[float]:
    try:
        y, m = released.split("-")[:2]
        return int(y) - 2024 + (int(m) - 1) / 12
    except (AttributeError, ValueError):
        return None


def _effective_b(params_b: float, active_b: Optional[float]) -> float:
    """Mixture-of-experts: the size of an ordinary model that is about as good. Weighed so that the mixtures scored by
    hand come out right (with a plain geometric mean every one of them, and so every new one, came out 5-7 points low)."""
    return params_b ** 0.75 * active_b ** 0.25 if active_b and active_b < params_b else params_b


def guess(m: "Model") -> Dict[str, int]:
    """Scores for a model nobody scored yet, from its size and age. A lookup table doesn't count as size."""
    q = estimate_quality((m.active_params_b if m.is_moe else m.params_b) - m.table_b,
                         moe_total_b=m.params_b - m.table_b if m.is_moe else None, released=m.released)
    return {"chat": q - 6, "code": q} if "code" in m.tags and "chat" not in m.tags else {"chat": q, "code": q - 3}


_FIT: Optional[List[float]] = None


def quality_fit() -> List[float]:
    """Least-squares fit of the hand-scored catalog: score = a + b*log2(size) + c*years since 2024.

    Newer models of the same size are clearly better (training data and methods
    improve every year), so release date matters as much as size. The fit is
    learned from the curated scores, so it improves when they do.
    """
    global _FIT
    if _FIT is not None:
        return _FIT
    rows = []
    for m in load(include_discovered=False):
        yrs = _years(m.released)
        if yrs is None or ("code" in m.tags and "chat" not in m.tags):
            continue
        size = _effective_b(m.params_b - m.table_b, m.active_params_b - m.table_b if m.is_moe else None)
        rows.append(((1.0, math.log2(size), yrs), m.quality.get("chat", 50)))
    if len(rows) < 6:
        _FIT = [45.0, 7.2, 0.0]
        return _FIT
    a = [[sum(x[i] * x[j] for x, _ in rows) for j in range(3)] + [sum(x[i] * y for x, y in rows)] for i in range(3)]
    for i in range(3):  # Gauss-Jordan on the 3x3 normal equations
        piv = a[i][i] or 1e-9
        a[i] = [v / piv for v in a[i]]
        for k in range(3):
            if k != i:
                a[k] = [vk - a[k][i] * vi for vk, vi in zip(a[k], a[i])]
    _FIT = [a[i][3] for i in range(3)]
    return _FIT


def estimate_quality(params_b: float, moe_total_b: Optional[float] = None, released: Optional[str] = None) -> int:
    """Capability score for models outside the curated catalog.

    `params_b` is the active size for mixture-of-experts (with `moe_total_b` the total).
    Estimated scores get a small penalty, so on a tie a hand-scored model wins.
    """
    eff = _effective_b(moe_total_b, params_b) if moe_total_b else params_b
    a, b, c = quality_fit()
    yrs = _years(released)
    if yrs is None:
        yrs = 1.0  # unknown date: assume an average 2025 model
    return int(max(25, min(92, a + b * math.log2(max(eff, 0.05)) + c * yrs - 1.5)))


# Every other level publishers ship. "_L" files keep embeddings/output at Q8_0, "IQ" levels
# use a lattice codebook: both keep more quality per bit. Numbers are cautious readings of
# llama.cpp's published KL-divergence tables, on the same scale as QUANTS.
EXTRA_RETENTION: Dict[str, float] = {
    "BF16": 1.0, "Q6_K_L": 0.997, "Q5_K_L": 0.992, "Q5_K_S": 0.987, "Q4_K_L": 0.978,
    "IQ4_NL": 0.971, "IQ4_XS": 0.970, "Q4_K_S": 0.968, "Q4_1": 0.960, "Q4_0": 0.955,
    "Q3_K_XL": 0.955, "Q3_K_L": 0.950, "IQ3_M": 0.940, "IQ3_S": 0.932, "IQ3_XS": 0.925,
    "Q3_K_S": 0.920, "IQ3_XXS": 0.905, "Q2_K_L": 0.870, "IQ2_M": 0.860, "IQ2_S": 0.820,
    "IQ2_XS": 0.800, "IQ2_XXS": 0.760,
    # unsloth "dynamic" (UD) files: sensitive layers kept at higher precision
    "Q8_K_XL": 0.9995, "Q6_K_XL": 0.997, "Q5_K_XL": 0.993, "Q4_K_XL": 0.980, "Q2_K_XL": 0.880,
    "IQ3_XXS_XL": 0.910,
}


def retention_for(name: str, bpw: Optional[float] = None) -> Optional[float]:
    """Share of quality a compression level keeps (None if unknown and no size to judge by)."""
    n = name.upper()
    if n in QUANT_BY_NAME:
        return QUANT_BY_NAME[n].retention
    if n in EXTRA_RETENTION:
        return EXTRA_RETENTION[n]
    if bpw is None:
        return None
    return next((q.retention for q in reversed(QUANTS) if q.bpw >= bpw - 0.3), 1.0)


def quant_from_file(size_bytes: int, params_b: float, name: str = "file") -> Quant:
    """Describe an existing GGUF file as a Quant using its real bits/weight."""
    bpw = size_bytes * 8 / (params_b * 1e9) if params_b else 4.85
    known = QUANT_BY_NAME.get(name.upper())
    retention = retention_for(name, bpw)
    note = known.note if known else (f"keeps ~{retention * 100:.1f}% quality" if name.upper() in EXTRA_RETENTION
                                     else "from file")
    return Quant(name.upper(), round(bpw, 2), retention, note)


def _catalog_path() -> Path:
    try:
        from . import config
        override = config.home() / "catalog.json"
        if override.exists():
            return override
    except OSError:
        pass
    return BUNDLED


def _discovered_path() -> Optional[Path]:
    try:
        from . import discover
        return discover.newest()
    except OSError:
        return None


BUNDLED = Path(__file__).parent / "data" / "catalog.json"


FILE_SIZES = Path(__file__).parent / "data" / "file_sizes.json"       # made by scripts/refresh_models.py


def _with_sizes(models: List[Model]) -> List[Model]:
    """Each model with its real files' sizes (the list that ships; a model found since then brings its own)."""
    try:
        known = json.loads(FILE_SIZES.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return models
    return [replace(m, sizes={q: b / 1024 ** 3 for q, b in known[m.repo].items()}) if not m.sizes and m.repo in known else m
            for m in models]


def _read_models(path: Path) -> Optional[List[Model]]:
    """The models in a catalog file, or None if it's damaged or from an incompatible version."""
    fields = set(Model.__dataclass_fields__)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return [Model(**{k: v for k, v in m.items() if k in fields}) for m in data["models"]]
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return None


def load(include_discovered: bool = True) -> List[Model]:
    """Curated catalog plus models found on Hugging Face by `tlav models --update`.

    The catalog that ships with this version of Tlav is the base (`tlav update` keeps it current);
    a downloaded catalog only adds models it doesn't have, so an old download can never hide newer
    entries, and a damaged one is ignored instead of breaking every command."""
    fields = set(Model.__dataclass_fields__)
    models = _read_models(BUNDLED) or []
    override = _catalog_path()
    if override != BUNDLED:
        known = {m.id for m in models}
        models += [m for m in (_read_models(override) or []) if m.id not in known]
    path = _discovered_path() if include_discovered else None
    if path:
        try:
            extra = json.loads(path.read_text(encoding="utf-8")).get("models", [])
        except (OSError, ValueError):
            extra = []
        ids = {m.id for m in models}
        bases = {(m.base or "").lower() for m in models}
        for m in extra:
            if not isinstance(m, dict) or m.get("id") in ids or (m.get("base") or "").lower() in bases:
                continue
            if (m.get("layers") or 0) < 8 or (m.get("stream_params_b") is not None and m["stream_params_b"] < 0.05):
                continue           # misread by an older Tlav (a helper file, or no weights read per word)
            try:
                found = Model(**{k: v for k, v in m.items() if k in fields})
                # (scored here, not when it was found: a better formula then counts for every model at once)
                models.append(replace(found, quality=guess(found)) if found.estimated else found)
            except (TypeError, ValueError):      # written by an older Tlav without a field this version needs
                continue
            ids.add(m["id"])
    return _with_sizes(models)


def get(model_id: str) -> Model:
    for m in load():
        if m.id == model_id:
            return m
    raise KeyError(f"Unknown model '{model_id}'. Run `tlav models` to see the catalog.")


def update(url: str = CATALOG_URL) -> int:
    """Download the latest catalog into ~/.tlav/catalog.json. Returns the model count."""
    from . import config
    req = urllib.request.Request(url, headers={"User-Agent": "tlav"})
    tok = os.environ.get("GITHUB_TOKEN")
    if tok and "githubusercontent" in url:
        req.add_header("Authorization", f"token {tok}")
    with urllib.request.urlopen(req, timeout=30) as r:
        data = json.loads(r.read())
    if not isinstance(data.get("models"), list) or not data["models"]:
        raise ValueError("downloaded catalog is empty or malformed")
    path = config.home() / "catalog.json"
    tmp = path.with_name(".catalog.json.tmp")
    tmp.write_text(json.dumps(data, indent=1))
    os.replace(tmp, path)
    return len(data["models"])
