"""Pure-Python GGUF header reader.

Reads only the metadata + tensor table at the start of a .gguf file (local or
remote via HTTP Range requests, a few MB at most), which is enough to know a
model's exact architecture and parameter count without downloading it.
"""

import os
import struct
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

GGUF_MAGIC = b"GGUF"

# GGUF metadata value types
_SCALARS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
_STRING, _ARRAY = 8, 9


def template_reasons(tpl) -> bool:
    """Does a chat template have a thinking mode? (Qwen3-style <think>, enable_thinking, Gemma 4's
    <|think|>.) Models without one get no Reasoning switch."""
    return isinstance(tpl, str) and any(k in tpl for k in ("<think>", "enable_thinking", "<|think|>", "reasoning_content"))


class _KeepToken(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, *a):
        from .hub import same_host_token
        return same_host_token(req, super().redirect_request(req, *a))


def _open(req):
    if req.has_header("Authorization"):              # the token stays with Hugging Face, not its download servers
        return urllib.request.build_opener(_KeepToken).open(req, timeout=60)
    return urllib.request.urlopen(req, timeout=60)


class _Source:
    """Byte source that reads lazily from a file or URL."""

    def __init__(self, path_or_url: str, chunk: int = 4 << 20, max_bytes: int = 64 << 20):
        self.loc = path_or_url
        self.remote = path_or_url.startswith(("http://", "https://"))
        self.buf = b""
        self.pos = 0
        self.chunk = chunk
        self.max_bytes = max_bytes
        self._fh = None if self.remote else open(path_or_url, "rb")
        self.whole = False   # the server sent everything it will send (no Range support)

    def _fill(self, need: int) -> None:
        while len(self.buf) < need:
            if len(self.buf) >= self.max_bytes:
                raise ValueError("GGUF header larger than limit")
            start = len(self.buf)
            if self.remote:
                req = urllib.request.Request(self.loc, headers={
                    "User-Agent": "tlav", "Range": f"bytes={start}-{start + self.chunk - 1}"})
                tok = os.environ.get("HF_TOKEN")
                if tok:
                    req.add_header("Authorization", f"Bearer {tok}")
                if self.whole:
                    raise ValueError("GGUF header larger than limit")
                with _open(req) as r:
                    if getattr(r, "status", 206) == 200:
                        # The server ignored the Range header and is sending the whole model (gigabytes).
                        # Take only what a header can need, then stop.
                        if start:
                            raise ValueError("this server can't send part of a file")
                        data = r.read(self.max_bytes)
                        self.whole = True
                    else:
                        data = r.read(self.chunk)
            else:
                self._fh.seek(start)
                data = self._fh.read(self.chunk)
            if not data:
                raise EOFError("unexpected end of GGUF file")
            self.buf += data

    def read(self, n: int) -> bytes:
        self._fill(self.pos + n)
        out = self.buf[self.pos:self.pos + n]
        self.pos += n
        return out

    def close(self):
        if self._fh:
            self._fh.close()


def _u32(s): return struct.unpack("<I", s.read(4))[0]
def _u64(s): return struct.unpack("<Q", s.read(8))[0]
def _str(s): return s.read(_u64(s)).decode("utf-8", "replace")


def _skip_strings(s, n: int) -> None:
    """Step over `n` strings without making them (most of the time it took to read a model's header)."""
    read, pos = struct.Struct("<Q").unpack_from, s.pos
    while n:
        s._fill(pos + 8)
        buf, end = s.buf, len(s.buf) - 8
        while n and pos <= end:
            pos += 8 + read(buf, pos)[0]
            n -= 1
        s.pos = pos
    s._fill(pos)


def _value(s, vtype: int, keep_arrays: bool) -> Any:
    if vtype in _SCALARS:
        fmt = _SCALARS[vtype]
        return struct.unpack(fmt, s.read(struct.calcsize(fmt)))[0]
    if vtype == _STRING:
        return _str(s)
    if vtype == _ARRAY:
        etype, n = _u32(s), _u64(s)
        if etype in _SCALARS and not keep_arrays and n > 64:
            s.read(struct.calcsize(_SCALARS[etype]) * n)  # skip big numeric arrays (token scores...)
            return None
        if etype == _STRING and not keep_arrays and n > 64:
            _skip_strings(s, n)                             # the vocabulary: a hundred thousand words nobody needs here
            return None
        items = [_value(s, etype, keep_arrays) for _ in range(n)]
        return items if (keep_arrays or n <= 64) else None
    raise ValueError(f"unknown GGUF value type {vtype}")


@dataclass
class GGUFInfo:
    arch: str
    name: str
    metadata: Dict[str, Any]
    n_params: int
    n_expert_params: int = 0
    tensor_types: Dict[str, int] = field(default_factory=dict)
    n_lookup_params: int = 0     # embedding tables: only one row is read per token
    n_mtp_params: int = 0        # built-in multi-token prediction layers (a free speculative draft)
    block_bytes: Dict[int, int] = field(default_factory=dict)      # each layer's size in the file (read() fills it)
    output_bytes: int = 0        # the output layer's: the first one the engine puts on a graphics card
    n_mtp_expert_params: int = 0  # ...of which mixture-of-experts weights (only a few are read per word)

    @property
    def stream_params(self) -> int:
        """Weights read from memory for every generated token (decides speed on a CPU)."""
        mtp_dense = self.n_mtp_params - self.n_mtp_expert_params
        mtp_active = mtp_dense + (self.n_mtp_expert_params * self.expert_used / self.expert_count
                                  if self.expert_count and self.expert_used else self.n_mtp_expert_params)
        return max(1, self.active_params - self.n_lookup_params - int(mtp_active))

    @property
    def has_mtp(self) -> bool:
        """The file carries the model's own multi-token prediction layers (Qwen3.5/3.6, GLM, ...):
        llama.cpp can use them to draft several tokens at once, so answers come faster."""
        return self.n_mtp_params > 0

    @property
    def reasons(self) -> bool:
        """The chat template has a thinking mode (Qwen3-style <think> or enable_thinking)."""
        return template_reasons(self.metadata.get("tokenizer.chat_template") or "")

    def _a(self, key: str, default=None):
        return self.metadata.get(f"{self.arch}.{key}", default)

    @property
    def layers(self) -> int:
        return int(self._a("block_count", 0))

    @property
    def context_length(self) -> int:
        return int(self._a("context_length", 4096))

    @property
    def kv_heads(self) -> int:
        # per-layer counts are arrays, which the header reader skips (None): use the next best number
        for v in (self._a("attention.head_count_kv"), self._a("attention.head_count")):
            if isinstance(v, list):
                v = max(v) if v else None
            if isinstance(v, (int, float)) and v > 0:
                return int(v)
        return 1

    @property
    def head_dim(self) -> int:
        k = self._a("attention.key_length")
        if k:
            return int(k)
        heads = self._a("attention.head_count")
        if isinstance(heads, list):
            heads = max(heads) if heads else None
        heads = heads if isinstance(heads, (int, float)) and heads > 0 else 1
        return int(self._a("embedding_length", 4096) or 4096) // max(1, int(heads))

    @property
    def expert_count(self) -> int:
        return int(self._a("expert_count", 0) or 0)

    @property
    def expert_used(self) -> int:
        return int(self._a("expert_used_count", 0) or 0)

    @property
    def active_params(self) -> int:
        if self.expert_count and self.expert_used and self.n_expert_params:
            dense = self.n_params - self.n_expert_params
            return int(dense + self.n_expert_params * self.expert_used / self.expert_count)
        return self.n_params

    @property
    def kv_groups(self):
        """Attention layers grouped by cache shape: [[layers, kv heads, head size, window or 0], ...].
        None for plain models (every layer the same, full context)."""
        n = self.layers - int(self._a("nextn_predict_layers", 0) or 0)
        heads = self._a("attention.head_count_kv", self._a("attention.head_count", 1))
        pattern = self._a("attention.sliding_window_pattern")
        window = int(self._a("attention.sliding_window", 0) or 0)
        interval = int(self._a("full_attention_interval", 0) or 0)
        if window and not isinstance(pattern, list) and self.arch == "gemma3":
            pattern = [(il + 1) % 6 != 0 for il in range(n)]        # llama.cpp: 5 window layers, then 1 full
        if interval > 1 and not isinstance(heads, list):
            # hybrid (Qwen3.5/3.6): only every `interval`-th layer has attention; the rest keep a small
            # fixed state that doesn't grow with the conversation
            heads = [heads if (il + 1) % interval == 0 else 0 for il in range(n)]
        if n <= 0 or (not isinstance(heads, list) and not (window and isinstance(pattern, list))):
            return None
        full_dim = int(self._a("attention.key_length", 0) or self.head_dim)
        swa_dim = int(self._a("attention.key_length_swa", 0) or full_dim)
        groups = {}
        for il in range(n):
            h = heads[il] if isinstance(heads, list) and il < len(heads) else (max(heads) if isinstance(heads, list) else heads)
            if not h:
                continue                                    # layer without attention (recurrent/SSM)
            swa = bool(window and isinstance(pattern, list) and il < len(pattern) and pattern[il])
            key = (int(h), swa_dim if swa else full_dim, window if swa else 0)
            groups[key] = groups.get(key, 0) + 1
        return [[cnt, h, d, w] for (h, d, w), cnt in sorted(groups.items())] or None

    def to_model(self, model_id: str, repo: str = ""):
        """Turn header info into a catalog.Model the planner understands."""
        from .catalog import Model, estimate_quality
        pb = self.n_params / 1e9
        ab = self.active_params / 1e9
        q = estimate_quality(ab if self.expert_count else pb, moe_total_b=pb if self.expert_count else None)
        return Model(id=model_id, name=self.name or model_id, repo=repo, params_b=round(pb, 6),
                     layers=self.layers, kv_heads=self.kv_heads, head_dim=self.head_dim,
                     max_ctx=self.context_length, quality={"chat": q, "code": q - 3},
                     tags=["chat"] + (["reasoning"] if self.reasons else []),
                     active_params_b=round(ab, 6) if self.expert_count else None, kv_groups=self.kv_groups,
                     stream_params_b=round(self.stream_params / 1e9, 4))


def _layer_bytes(spots: List[tuple], end: Optional[int]) -> tuple:
    """({layer: bytes}, output bytes, embedding bytes) from where each tensor starts in the file (`end`: where the
    last one stops; None when that isn't known)."""
    spots = sorted(spots)
    blocks: Dict[int, int] = {}
    output = embed = 0
    for i, (at, name) in enumerate(spots):
        stop = spots[i + 1][0] if i + 1 < len(spots) else end
        size = max(0, (stop if stop is not None else at) - at)
        part = name.split(".")
        if part[0] == "blk" and len(part) > 1 and part[1].isdigit():
            blocks[int(part[1])] = blocks.get(int(part[1]), 0) + size
        elif name.startswith("output"):
            output += size if name != "output_norm.weight" else 0
        elif name == "token_embd.weight":
            embed = size
    return blocks, output, embed


def read(path_or_url: str) -> GGUFInfo:
    s = _Source(path_or_url)
    try:
        if s.read(4) != GGUF_MAGIC:
            raise ValueError("not a GGUF file")
        version = _u32(s)
        if version < 2:
            raise ValueError(f"GGUF v{version} is too old")
        n_tensors, n_kv = _u64(s), _u64(s)
        meta: Dict[str, Any] = {}
        for _ in range(n_kv):
            key = _str(s)
            vtype = _u32(s)
            meta[key] = _value(s, vtype, keep_arrays=False)
        n_params = n_expert = n_mtp = n_mtp_exp = 0
        arch0 = meta.get("general.architecture", "")
        nextn = int(meta.get(f"{arch0}.nextn_predict_layers", 0) or 0)
        first_mtp = int(meta.get(f"{arch0}.block_count", 0) or 0) - nextn if nextn else 1 << 30
        types: Dict[str, int] = {}
        embed = per_layer = 0
        has_output = False
        spots: List[tuple] = []
        for _ in range(n_tensors):
            tname = _str(s)
            dims = [_u64(s) for _ in range(_u32(s))]
            ttype = _u32(s)
            spots.append((_u64(s), tname))
            count = 1
            for d in dims:
                count *= d
            n_params += count
            if "_exps" in tname:
                n_expert += count
            if ".nextn." in tname or (tname.startswith("blk.") and tname.split(".")[1].isdigit()
                                      and int(tname.split(".")[1]) >= first_mtp):
                n_mtp += count
                if "_exps" in tname:
                    n_mtp_exp += count
            if tname == "token_embd.weight":
                embed = count
            elif tname.startswith("per_layer_token_embd"):
                per_layer += count
            elif tname == "output.weight":
                has_output = True
            types[str(ttype)] = types.get(str(ttype), 0) + count
        header_end = s.pos
    finally:
        s.close()
    arch = meta.get("general.architecture", "unknown")
    # Without a separate output matrix the embedding table doubles as it and is read every token.
    lookup = per_layer + (embed if has_output else 0)
    align = int(meta.get("general.alignment", 32) or 32)
    end = None
    if not str(path_or_url).startswith(("http://", "https://")):
        end = os.path.getsize(path_or_url) - (header_end + align - 1) // align * align
    blocks, out_bytes, embed_bytes = _layer_bytes(spots, end)
    return GGUFInfo(block_bytes=blocks, output_bytes=out_bytes or embed_bytes, arch=arch, name=meta.get("general.name", ""), metadata=meta, n_params=n_params,
                    n_expert_params=n_expert, tensor_types=types, n_lookup_params=lookup,
                    n_mtp_params=n_mtp, n_mtp_expert_params=n_mtp_exp)


def hf_url(repo: str, filename: str) -> str:
    from .hub import HF
    return f"{HF}/{repo}/resolve/main/{filename}"


def read_remote(repo: str, filename: str) -> GGUFInfo:
    return read(hf_url(repo, filename))


def write_minimal(path: str, arch: str, meta: Dict[str, Any], tensors: List[tuple]) -> None:
    """Write a tiny header-only GGUF (used by tests). tensors: [(name, dims, type)]."""
    def s(x: str) -> bytes:
        b = x.encode()
        return struct.pack("<Q", len(b)) + b
    out = [GGUF_MAGIC, struct.pack("<I", 3), struct.pack("<Q", len(tensors)),
           struct.pack("<Q", len(meta) + 1), s("general.architecture"), struct.pack("<I", _STRING), s(arch)]
    for k, v in meta.items():
        out.append(s(k))
        if isinstance(v, str):
            out += [struct.pack("<I", _STRING), s(v)]
        elif isinstance(v, list):
            out += [struct.pack("<I", _ARRAY), struct.pack("<I", 4), struct.pack("<Q", len(v))]
            out += [struct.pack("<I", x) for x in v]
        else:
            out += [struct.pack("<I", 4), struct.pack("<I", v)]
    for name, dims, ttype in tensors:
        out += [s(name), struct.pack("<I", len(dims))] + [struct.pack("<Q", d) for d in dims]
        out += [struct.pack("<I", ttype), struct.pack("<Q", 0)]
    with open(path, "wb") as f:
        f.write(b"".join(out))
