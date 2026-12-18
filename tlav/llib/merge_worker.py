"""LLIB's merge, run by LLIB's own Python (it has PyTorch): `python merge_worker.py recipe.json`.

Standalone on purpose (no Tlav imports): Tlav stays plain Python and starts this in its private
environment. It reads the recipe, merges tensor by tensor (memory: about one tensor per model at a
time) and prints progress lines Tlav shows:  [merge] 12/339 model.layers.3.mlp.up_proj.weight

Methods (each model's skill is its difference from the shared base, a "task vector"). Tlav uses
linear by default: on real fine-tunes it kept every skill, where TIES and DARE broke the chat.
- ties: keep each task vector's largest changes (density), elect a sign per weight by the weighted
  sum, and average only the changes that agree with it. Combining skills interferes least this way.
- dare: drop changes at random (1 - density) and scale the rest up, then the same sign election.
- linear: a weighted average of the task vectors.
"""
import json
import os
import shutil
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

SHARD_BYTES = 2 * 1024 ** 3
SAMPLE = 2_000_000           # values used to find the size threshold of a big tensor (exact below this)
CHUNK = 16_000_000           # values merged at a time, so a word table of 7B models doesn't need 10 GB


def index(folder: Path) -> dict:
    """tensor name -> file, for a model folder in safetensors (one file or several with an index)."""
    idx = folder / "model.safetensors.index.json"
    if idx.exists():
        return {k: folder / v for k, v in json.loads(idx.read_text())["weight_map"].items()}
    out = {}
    for f in sorted(folder.glob("*.safetensors")):
        with safe_open(str(f), "pt") as s:
            out.update({k: f for k in s.keys()})
    return out


class Reader:
    """Opens each file once and hands out tensors by name."""

    def __init__(self, folder: Path):
        self.map = index(folder)
        self.open = {}

    def get(self, name: str):
        f = self.map.get(name)
        if f is None:
            return None
        if f not in self.open:
            self.open[f] = safe_open(str(f), "pt")
        return self.open[f].get_tensor(name)


def threshold(delta: torch.Tensor, density: float) -> float:
    """The size a change needs to be among the largest `density` share of this tensor's changes."""
    flat = delta.reshape(-1).abs()
    if flat.numel() > SAMPLE:
        g = torch.Generator().manual_seed(0)
        flat = flat[torch.randint(flat.numel(), (SAMPLE,), generator=g)]
    k = int(flat.numel() * (1 - density))          # how many of the smallest are dropped
    if k < 1:
        return -1.0                                 # keep everything
    return float(flat.float().kthvalue(min(k, flat.numel())).values)


def merge_tensor(base: torch.Tensor, others: list, weights: list, method: str, density: float, seed: int) -> torch.Tensor:
    """The merged tensor (in the base's type). `others`: the models' tensors (same shape as base)."""
    if not others:
        return base
    b = base.reshape(-1)
    out = torch.empty_like(b)
    cuts = [threshold(o.float() - base.float(), density) for o in others] if method == "ties" else None
    gen = torch.Generator().manual_seed(seed)
    for s in range(0, b.numel(), CHUNK):
        bb = b[s:s + CHUNK].float()
        ds = []
        for i, o in enumerate(others):
            d = o.reshape(-1)[s:s + CHUNK].float() - bb
            if method == "ties":
                d = torch.where(d.abs() > cuts[i], d, torch.zeros_like(d))
            elif method == "dare":
                keep = torch.rand(d.shape, generator=gen) < density
                d = torch.where(keep, d / density, torch.zeros_like(d))
            ds.append(d * weights[i])
        stack = torch.stack(ds)
        if method == "linear":
            merged = stack.sum(0) / sum(weights)
        else:
            sign = torch.sign(stack.sum(0))
            agree = (torch.sign(stack) == sign) & (stack != 0)
            w = torch.tensor(weights, dtype=torch.float32).view(-1, *[1] * (stack.dim() - 1)).expand_as(stack)
            total = (w * agree).sum(0)
            merged = torch.where(total > 0, (stack * agree).sum(0) / total.clamp(min=1e-12), torch.zeros_like(bb))
        out[s:s + CHUNK] = (bb + merged).to(base.dtype)
    return out.reshape(base.shape)


KEEP_FILES = ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "tokenizer.model",
              "special_tokens_map.json", "vocab.json", "merges.txt", "added_tokens.json", "chat_template.json",
              "chat_template.jinja", "preprocessor_config.json", "processor_config.json")


def run(recipe: dict) -> dict:
    base_dir, out = Path(recipe["base"]), Path(recipe["out"])
    models = recipe["models"]
    method, density = recipe.get("method", "ties"), float(recipe.get("density", 0.5))
    out.mkdir(parents=True, exist_ok=True)
    base = Reader(base_dir)
    readers = [Reader(Path(m["path"])) for m in models]
    weights = [float(m.get("weight", 1.0)) for m in models]
    names = sorted(base.map)
    shard, shard_bytes, n_shard, weight_map, skipped = {}, 0, 0, {}, {}

    def flush():
        nonlocal shard, shard_bytes, n_shard
        if not shard:
            return
        n_shard += 1
        fname = f"model-{n_shard:05d}.safetensors"
        save_file(shard, str(out / fname), metadata={"format": "pt"})
        weight_map.update({k: fname for k in shard})
        shard, shard_bytes = {}, 0

    for i, name in enumerate(names, 1):
        t = base.get(name)
        others, w = [], []
        for r, m, wt in zip(readers, models, weights):
            o = r.get(name)
            if o is None or o.shape != t.shape:
                skipped.setdefault(m["name"], []).append(name)     # a part this model doesn't have: the base's stays
                continue
            others.append(o)
            w.append(wt)
        merged = merge_tensor(t, others, w, method, density, seed=i) if t.is_floating_point() else t
        shard[name] = merged.contiguous()
        shard_bytes += merged.numel() * merged.element_size()
        print(f"[merge] {i}/{len(names)} {name}", flush=True)
        if shard_bytes >= SHARD_BYTES:
            flush()
    flush()
    (out / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": weight_map}, indent=1))
    for f in KEEP_FILES:
        if (base_dir / f).exists():
            shutil.copy2(base_dir / f, out / f)
    report = {"tensors": len(names), "skipped": {k: len(v) for k, v in skipped.items()}}
    (out / "tlav-merge.json").write_text(json.dumps(dict(recipe, report=report), indent=1))
    print("[merge] done " + json.dumps(report), flush=True)
    return report


if __name__ == "__main__":
    torch.set_num_threads(max(1, int(os.environ.get("TLAV_THREADS") or os.cpu_count() or 1)))
    run(json.loads(Path(sys.argv[1]).read_text()))
