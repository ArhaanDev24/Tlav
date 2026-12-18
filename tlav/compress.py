"""Compression = quantization with a quality check.

Quantization stores weights with fewer bits (16 -> ~5 bits for Q4_K_M), making
a model 3-4x smaller and faster on memory-bound old machines. It is not
mathematically lossless, so Tlav *measures* the result: it computes perplexity
(how surprised the model is by reference text; lower is better) for the
original and the compressed model, and rejects the compressed one if it is
worse than the tolerance (default 3%). Q8_0/Q6_K typically land under 0.5%,
Q5_K_M around 1%, Q4_K_M around 2-3%.
"""

import os
import re
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, List, Optional

from . import catalog, config, hub, runtime

EVAL_TEXT = Path(__file__).parent / "data" / "eval.txt"      # used only to *measure* quality
CALIB_TEXT = Path(__file__).parent / "data" / "calib.txt"    # used only to *tune* compression


def _partial(out: Path) -> Path:
    """Where a tool writes before the result is known to be complete: 'X.gguf' -> 'X.partial.gguf'.
    (The extension stays, since some tools pick the file format from it.) Renamed only on success,
    so an interrupted run never leaves a half-written file that looks finished."""
    return out.with_name(out.stem + ".partial" + out.suffix)


def _finish(tmp: Path, out: Path, ok: bool) -> bool:
    if ok and tmp.exists():
        os.replace(tmp, out)
        return True
    tmp.unlink(missing_ok=True)
    return False


QUANT_LINE = re.compile(r"\[\s*(\d+)/\s*(\d+)\]\s+(\S+).*?size\s*=\s*([0-9.]+)\s*MiB(?:\s*->\s*([0-9.]+)\s*MiB)?")


def parse_quant_line(line: str) -> Optional[tuple]:
    """'[  12/ 851] blk.0.attn_q.weight - ..., size = 50.00 MiB -> 14.06 MiB'
    -> (12, 851, 'blk.0.attn_q.weight', bytes before, bytes after)."""
    m = QUANT_LINE.search(line)
    if not m:
        return None
    before = float(m.group(4)) * 1024 ** 2
    after = float(m.group(5)) * 1024 ** 2 if m.group(5) else before
    return int(m.group(1)), int(m.group(2)), m.group(3), before, after


def parse_chunks(text: str) -> tuple:
    """(chunks done, chunks in total) from llama-perplexity / llama-imatrix progress output."""
    total = re.findall(r"over (\d+) chunks", text)
    done = re.findall(r"\[(\d+)\]", text)
    return (int(done[-1]) if done else 0), (int(total[-1]) if total else 0)


def _stream(cmd: list, log: Path, on_text=None) -> subprocess.CompletedProcess:
    """Run a llama.cpp tool, keep its output in the log, and pass it on as it arrives (for the
    progress animations). Output is read in small pieces: some tools print progress without newlines."""
    out = []
    with open(log, "a", encoding="utf-8", errors="replace") as f:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        try:
            while True:
                b = p.stdout.read1(4096) if hasattr(p.stdout, "read1") else p.stdout.read(4096)
                if not b:
                    break
                t = b.decode("utf-8", "replace")
                f.write(t)
                out.append(t)
                if on_text:
                    on_text(t)
            p.wait()
        except BaseException:
            p.kill()
            p.wait()
            raise
    return subprocess.CompletedProcess(cmd, p.returncode, "".join(out), "")


def _lines(handler):
    """Feed whole lines to `handler` from output that arrives in arbitrary pieces."""
    buf = [""]

    def feed(t: str) -> None:
        buf[0] += t
        *done, buf[0] = re.split(r"\r?\n", buf[0])
        for ln in done:
            handler(ln)
    return feed


def _layers(src: Path) -> int:
    try:
        from . import gguf
        return gguf.read(str(src)).layers
    except Exception:  # noqa: BLE001 - only used for the "layer N of M" label
        return 0


# "Weight importance (2 of 5)": the steps of a longer job are numbered while it runs (see numbered())
_NUMBERED: Dict[str, str] = {}


@contextmanager
def numbered(names: List[str]):
    """Number these steps ("2 of 5") for the job that runs inside, so people see how far along it is."""
    _NUMBERED.update({n: f"{i} of {len(names)}" for i, n in enumerate(names, 1)})
    try:
        yield
    finally:
        _NUMBERED.clear()


def _label(name: str) -> str:
    return f"{name} ({_NUMBERED[name]})" if name in _NUMBERED else name


def time_left(seconds: float) -> str:
    """'about 40 s', 'about 6 min', 'about 1 h 20 min'."""
    s = max(0, int(seconds))
    if s < 90:
        return f"about {max(5, round(s / 5) * 5)} s"
    if s < 90 * 60:
        return f"about {round(s / 60)} min"
    return f"about {s // 3600} h {round(s % 3600 / 60)} min"


def _chunk_step(label: str, what: str, now=time.time):
    """A step whose note follows 'chunk i of N' progress from llama-perplexity/imatrix, with the time
    left once the first part is done (from the average time per part so far)."""
    from . import ui
    step = ui.Step(_label(label))
    seen, began = [""], [None]

    def on_text(t: str) -> None:
        seen[0] = (seen[0] + t)[-4000:]
        done, total = parse_chunks(seen[0])
        if total:
            if began[0] is None:
                began[0] = now()          # the model is loaded and the first part starts
            note = f"{what} · part {min(done + 1, total)} of {total}"
            if 0 < done < total:
                note += f" · {time_left((now() - began[0]) / done * (total - done))} left"
            step.status(note)
    return step, on_text


def importance_matrix(src: Path, threads: int, text: Path = CALIB_TEXT) -> Optional[Path]:
    """Measure which weights matter most (llama-imatrix) so compression protects them.

    Calibration uses a different text from the quality test, so the quality
    check stays honest.
    """
    exe = runtime.find("llama-imatrix")
    if not exe:
        return None
    out = src.parent / (src.stem + ".imatrix.gguf")
    if out.exists():
        return out
    log = config.home() / "compress.log"
    tmp = _partial(out)
    cmd = [exe, "-m", str(src), "-f", str(text), "-o", str(tmp), "-c", "256", "-t", str(threads),
           "-b", "256"]
    step, on_text = _chunk_step("Weight importance", "finding the weights that matter most")
    try:
        with step:
            res = _stream(cmd, log, on_text)
            ok = _finish(tmp, out, res.returncode == 0)
            step.done("measured: the important weights keep more bits") if ok else step.fail(f"skipped (see {log})")
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return out if ok else None


def quantize(src: Path, quant: str, threads: int, out: Optional[Path] = None,
             imatrix: Optional[Path] = None) -> Path:
    q = runtime.require("llama-quantize")
    base = re.sub(r"[-.](f16|bf16|f32|q8_0)$", "", src.stem, flags=re.I)
    # "-tlav-" in the name: never the same name as a file downloaded ready-made ({model}-{quant}.gguf is
    # how unsloth and bartowski name theirs), which this would otherwise hand back as its own and then
    # delete as the worse variant: the model in use, gone
    out = out or src.parent / f"{base}-tlav-{quant}{'-imat' if imatrix else ''}.gguf"
    if out.exists():
        return out
    cmd = [q]
    if not re.search(r"[-.](f16|bf16|f32)$", src.stem, re.I):
        cmd.append("--allow-requantize")  # source already quantized (e.g. Q8_0)
    if imatrix:
        cmd += ["--imatrix", str(imatrix)]
    tmp = _partial(out)
    cmd += [str(src), str(tmp), quant, str(threads)]
    log = config.home() / "compress.log"
    _squeeze(cmd, src, tmp, out, log, quant + (" + importance" if imatrix else ""))
    return out


def _squeeze(cmd: list, src: Path, tmp: Path, out: Path, log: Path, label: str) -> None:
    """Run llama-quantize under the compression animation; the file only appears when complete."""
    from . import anim
    size = src.stat().st_size if src.exists() else 0
    sq = anim.Squeeze(_label("Compressing"), size, _layers(src))

    def line(ln: str) -> None:
        r = parse_quant_line(ln)
        if r:
            sq.progress(*r)
        elif "computing tensor quantization mix" in ln:
            sq.set_phase("choosing the right number of bits for every tensor (this part shows no progress; "
                         "on an older computer it can take a while)")
    try:
        with sq:
            res = _stream(cmd, log, _lines(line))
            if not _finish(tmp, out, res.returncode == 0):
                sq.fail(f"failed (details in {log})")
                raise RuntimeError(f"llama-quantize failed; see {log}")
            sq.bytes_out = out.stat().st_size
            sq.done(sq.summary(label))
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def parse_perplexity(output: str) -> Optional[float]:
    m = re.search(r"Final estimate:\s*PPL\s*=\s*([0-9.]+)", output)
    if m:
        return float(m.group(1))
    vals = re.findall(r"\[\d+\]([0-9.]+)", output)
    return float(vals[-1]) if vals else None


def perplexity(model: Path, threads: int, ctx: int = 256, chunks: int = 4,
               kv: str = "f16") -> Optional[float]:
    exe = runtime.require("llama-perplexity")
    cmd = [exe, "-m", str(model), "-f", str(EVAL_TEXT), "-c", str(ctx), "--chunks", str(chunks),
           "-t", str(threads), "-b", str(ctx)]
    if kv != "f16":
        h = runtime.help_text("llama-perplexity")
        cmd += (["-fa", "on"] if (not h or "on|off" in h) else ["-fa"]) + ["-ctk", kv, "-ctv", kv]
    step, on_text = _chunk_step("Quality check", "measuring how well it predicts real text")
    with step:
        res = _stream(cmd, config.home() / "compress.log", on_text)
        ppl = parse_perplexity(res.stdout)
        step.done(f"perplexity {ppl:.3f} (lower is better)") if ppl else step.fail("couldn't measure")
    return ppl


def parse_kld(output: str) -> Optional[dict]:
    """Mean KL divergence, 'same top token' %, and perplexity ratio from llama-perplexity."""
    kld = re.search(r"Mean\s+KLD:\s*([0-9.]+)", output)
    top = re.search(r"Same top p:\s*([0-9.]+)", output)
    ratio = re.search(r"Mean PPL\(Q\)/PPL\(base\)\s*:\s*([0-9.]+)", output)
    if not kld:
        return None
    return {"kld": float(kld.group(1)), "same_top_pct": float(top.group(1)) if top else None,
            "ppl_ratio": float(ratio.group(1)) if ratio else None}


def kld_base(source: Path, threads: int, ctx: int = 256, chunks: int = 4) -> Optional[Path]:
    """Save the original model's predictions once, to compare every compressed version against."""
    exe = runtime.find("llama-perplexity")
    if not exe:
        return None
    out = source.parent / (source.stem + ".logits")
    if out.exists():
        return out
    tmp = _partial(out)
    cmd = [exe, "-m", str(source), "-f", str(EVAL_TEXT), "-c", str(ctx), "--chunks", str(chunks),
           "-t", str(threads), "-b", str(ctx), "--kl-divergence-base", str(tmp)]
    step, on_text = _chunk_step("Original answers", "recording the original model's predictions")
    try:
        with step:
            res = _stream(cmd, config.home() / "compress.log", on_text)
            ok = _finish(tmp, out, res.returncode == 0)
            step.done("saved, to compare every compressed version with") if ok else step.fail("skipped")
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return out if ok else None


def kld(model: Path, base: Path, threads: int) -> Optional[dict]:
    """How closely the compressed model reproduces the original's word-by-word predictions.

    KL divergence is the standard measure of quantization damage (0 = identical);
    'same top' is how often both models would pick the same next word.
    """
    exe = runtime.require("llama-perplexity")
    cmd = [exe, "-m", str(model), "--kl-divergence-base", str(base), "--kl-divergence",
           "-t", str(threads), "-b", "256"]
    step, on_text = _chunk_step("Same answers?", "comparing it word by word with the original")
    with step:
        res = _stream(cmd, config.home() / "compress.log", on_text)
        m = parse_kld(res.stdout)
        step.done(describe(m)) if m else step.fail("couldn't compare")
    return m


def describe(m: dict) -> str:
    top = f"same next word as the original {m['same_top_pct']:.1f}% of the time, " if m.get("same_top_pct") else ""
    ppl = f", perplexity {100 * (m['ppl_ratio'] - 1):+.2f}%" if m.get("ppl_ratio") else ""
    return f"{top}KL divergence {m['kld']:.4f}{ppl}"


def compress_to_size(source: Path, target_gb: float, threads: int, use_imatrix: bool = True,
                     verify: bool = True) -> dict:
    """Build a file of exactly `target_gb`: llama.cpp picks a precision per tensor (using the
    importance matrix) so the most sensitive weights get the most bits. Fills a PC's RAM
    budget precisely instead of rounding down to the nearest ready-made level."""
    q = runtime.require("llama-quantize")
    if "--target-size" not in runtime.help_text("llama-quantize"):
        raise RuntimeError("This llama.cpp is too old for exact-size compression; run `tlav install-runtime`.")
    imat = importance_matrix(source, threads) if use_imatrix else None
    base = re.sub(r"[-.](f16|bf16|f32|q8_0)$", "", source.stem, flags=re.I)
    mib = int(target_gb * 1024)
    out = source.parent / f"{base}-fit{target_gb:.2f}G{'-imat' if imat else ''}.gguf"
    if not out.exists():
        tmp = _partial(out)
        cmd = [q] + (["--imatrix", str(imat)] if imat else []) + ["--target-size", f"{mib}m", str(source),
                                                                   str(tmp), "Q4_K_M", str(threads)]
        if not re.search(r"[-.](f16|bf16|f32)$", source.stem, re.I):
            cmd.insert(1, "--allow-requantize")
        log = config.home() / "compress.log"
        _squeeze(cmd, source, tmp, out, log, f"exactly {target_gb:.2f} GB")
    result = {"path": str(out), "quant": "FIT", "size_gb": round(out.stat().st_size / 1024 ** 3, 2),
              "imatrix": bool(imat)}
    if verify:
        b = kld_base(source, threads)
        m = kld(out, b, threads) if b else None
        if m:
            result.update(m)
            from . import ui
            ui.detail(f"exact fit ({result['size_gb']} GB): {describe(m)}")
    return result


def quality_delta(ref_ppl: float, new_ppl: float) -> float:
    """Percent perplexity increase (0 = identical quality)."""
    return 100.0 * (new_ppl - ref_ppl) / ref_ppl


def kv_check(model: Path, threads: int, kv: str = "q8_0", tolerance_pct: float = 0.5) -> dict:
    """Does a compressed context cache (KV) change quality for this model? Measured, not assumed."""
    ref = perplexity(model, threads)
    new = perplexity(model, threads, kv=kv)
    if ref is None or new is None:
        return {"kv": "f16", "ok": False, "reason": "could not measure"}
    delta = quality_delta(ref, new)
    ok = delta <= tolerance_pct
    return {"kv": kv if ok else "f16", "ok": ok, "ref_ppl": ref, "ppl": new, "delta_pct": round(delta, 3)}


def compress(source: Path, quant: str, threads: int, verify: bool = True,
             tolerance_pct: float = 3.0, use_imatrix: bool = True) -> dict:
    """Quantize `source` to `quant`; if verification fails, step up to the next larger quant."""
    order = [q.name for q in catalog.QUANTS if q.name != "F16"]
    start = order.index(quant)
    ref = perplexity(source, threads) if verify else None
    base_logits = kld_base(source, threads) if verify else None
    if verify and ref is None:
        print("Warning: could not measure reference perplexity; skipping quality check.")
    imat = importance_matrix(source, threads) if use_imatrix else None
    result = {}
    for name in reversed(order[: start + 1]):  # target first, then progressively larger
        variants = [quantize(source, name, threads)]
        if imat and name != "Q8_0":
            variants.append(quantize(source, name, threads, imatrix=imat))
        if not verify or ref is None:
            out = variants[-1]
            return {"path": str(out), "quant": name, "size_gb": round(out.stat().st_size / 1024 ** 3, 2),
                    "ref_ppl": ref, "imatrix": out != variants[0]}
        # Measure every variant and keep the one that really is closest to the original:
        # by KL divergence when available (the more sensitive measure), else by perplexity.
        klds = {v: kld(v, base_logits, threads) for v in variants} if base_logits else {}
        if klds and all(klds.values()):
            best = min(variants, key=lambda v: klds[v]["kld"])
            variants = [best] + [v for v in variants if v != best]
            for v in variants[1:]:
                v.unlink(missing_ok=True)
            variants = variants[:1]
        scored = [(perplexity(v, threads), v) for v in variants]
        scored = [(s, v) for s, v in scored if s is not None] or [(None, variants[-1])]
        ppl, out = min(scored, key=lambda x: x[0] if x[0] is not None else float("inf"))
        for _, v in scored:
            if v != out:
                v.unlink(missing_ok=True)
        result = {"path": str(out), "quant": name, "size_gb": round(out.stat().st_size / 1024 ** 3, 2),
                  "ref_ppl": ref, "ppl": ppl, "imatrix": "-imat" in out.name}
        if klds.get(out):
            result.update(klds[out])
        if ppl is None:
            return result
        delta = quality_delta(ref, ppl)
        result["delta_pct"] = round(delta, 2)
        how = "importance-matrix" if result["imatrix"] else "standard"
        from . import ui
        ui.detail(f"{name} ({how}): perplexity {ppl:.3f} vs original {ref:.3f} ({delta:+.2f}%)"
                  + (" · within the limit, kept" if delta <= tolerance_pct else ""))
        if delta <= tolerance_pct:
            result["verified"] = True
            return result
        ui.detail(f"{name} loses more than {tolerance_pct}% quality; trying a larger level")
        if name != order[0]:  # keep the last attempt so a result always exists
            out.unlink(missing_ok=True)  # don't leave rejected files behind
    result["verified"] = False
    return result


def fetch_source(model: catalog.Model, say: bool = True) -> Path:
    files = hub.list_files(model.repo)
    src = hub.find_source_file(files)
    if not src:
        raise RuntimeError(f"No F16/BF16/Q8_0 file in {model.repo} to compress from.")
    have = (config.models_dir() / src[0]).exists()
    if say:
        print(f"{'Using' if have else 'Downloading'} the original weights {src[0]} ({src[1]}) ...")
    return hub.download(model.repo, src[0], config.models_dir())
