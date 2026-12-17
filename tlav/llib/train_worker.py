"""LLIB's training, run by LLIB's own Python (PyTorch, transformers, peft): `python train_worker.py job.json`.

Standalone (no Tlav imports). It teaches a model the person's examples with LoRA: small extra
weights next to the model's own, so a 0.5B-8B model trains on an ordinary computer's memory. When
it's done, the extra weights are merged into the model and it's saved as a normal model folder.

- Conversations: the model learns the assistant's replies only (the questions are context).
- Text: the model learns to continue it (facts and style of documents).
- A checkpoint is saved every `save_every` steps and on Ctrl+C; run it again and it resumes there.

Progress lines Tlav reads:  [train] 12/200 loss 1.234
"""
import json
import math
import os
import random
import signal
import sys
import time
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer


def encode(tok, ex: dict, max_len: int):
    """(input ids, labels) for one example; labels are -100 where nothing is learned."""
    if "text" in ex:
        ids = tok(ex["text"], add_special_tokens=True)["input_ids"][:max_len]
        return ids, list(ids)
    msgs = ex["messages"]
    ids, labels = [], []
    for i, m in enumerate(msgs):
        if m["role"] != "assistant":
            continue
        # everything before this reply is context; the reply (and the token that ends it) is learned
        before = chat(tok, msgs[:i], add_prompt=True)
        upto = chat(tok, msgs[:i + 1], add_prompt=False)
        if not upto.startswith(before):            # a template that rewrites earlier turns: learn the last reply only
            continue
        b = tok(before, add_special_tokens=False)["input_ids"]
        u = tok(upto, add_special_tokens=False)["input_ids"]
        if u[:len(b)] != b:
            continue
        ids, labels = u, [-100] * len(b) + u[len(b):]
    if not ids:
        return None
    if len(ids) > max_len:                         # too long: keep the end, where the answer is
        ids, labels = ids[-max_len:], labels[-max_len:]
    return (ids, labels) if any(x != -100 for x in labels) else None


def chat(tok, msgs, add_prompt: bool) -> str:
    if getattr(tok, "chat_template", None):
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=add_prompt)
    text = "".join(f"{'User' if m['role'] == 'user' else 'Assistant' if m['role'] == 'assistant' else 'System'}: "
                   f"{m['content']}\n" for m in msgs)
    return text + ("Assistant: " if add_prompt else "")


def lora_targets(model) -> list:
    """Every linear layer inside the transformer blocks (not the word table or the output head)."""
    names = set()
    for n, mod in model.named_modules():
        if isinstance(mod, torch.nn.Linear) and ".layers." in n:
            names.add(n.rsplit(".", 1)[-1])
    return sorted(names) or ["q_proj", "k_proj", "v_proj", "o_proj"]


def run(job: dict) -> dict:
    torch.manual_seed(job.get("seed", 0))
    random.seed(job.get("seed", 0))
    work = Path(job["work"])
    ckpt = work / "checkpoint"
    work.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(job["model"])
    dtype = torch.float32 if job.get("params_b", 1) <= 1.2 else torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(job["model"], dtype=dtype, low_cpu_mem_usage=True)
    model.config.use_cache = False
    if job.get("checkpointing", True):
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    examples = [json.loads(ln) for ln in Path(job["data"]).read_text(encoding="utf-8").splitlines() if ln.strip()]
    max_len = int(job.get("max_len", 512))
    data = [e for e in (encode(tok, ex, max_len) for ex in examples) if e]
    if not data:
        raise SystemExit("[train] none of the examples could be used")
    steps, accum = int(job["steps"]), int(job.get("accum", 4))
    state = None
    if (ckpt / "state.pt").exists():
        model = PeftModel.from_pretrained(model, str(ckpt / "adapter"), is_trainable=True)
        state = torch.load(ckpt / "state.pt", weights_only=False)
    else:
        r = int(job.get("rank", 16))
        model = get_peft_model(model, LoraConfig(r=r, lora_alpha=2 * r, lora_dropout=0.05, target_modules=lora_targets(model),
                                                 task_type="CAUSAL_LM"))
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=float(job.get("lr", 2e-4)), weight_decay=0.0)
    warm = max(1, steps // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps))))
    order, pos, step, losses = list(range(len(data))), 0, 0, []
    random.shuffle(order)
    if state:
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        order, pos, step, losses = state["order"], state["pos"], state["step"], state.get("losses", [])
        torch.set_rng_state(state["rng"])
        print(f"[train] resuming at step {step}", flush=True)

    def save_ckpt():
        tmp = work / "checkpoint.tmp"
        model.save_pretrained(str(tmp / "adapter"))
        torch.save({"opt": opt.state_dict(), "sched": sched.state_dict(), "order": order, "pos": pos, "step": step,
                    "losses": losses[-200:], "rng": torch.get_rng_state()}, tmp / "state.pt")
        if ckpt.exists():
            import shutil
            shutil.rmtree(ckpt)
        tmp.rename(ckpt)

    stop = {"now": False}
    signal.signal(signal.SIGINT, lambda *a: stop.update(now=True))
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, lambda *a: stop.update(now=True))
    model.train()
    began = time.time()
    while step < steps:
        opt.zero_grad()
        total = 0.0
        for _ in range(accum):
            if pos >= len(order):
                random.shuffle(order)
                pos = 0
            ids, labels = data[order[pos]]
            pos += 1
            out = model(input_ids=torch.tensor([ids]), labels=torch.tensor([labels]))
            (out.loss / accum).backward()
            total += out.loss.item() / accum
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        step += 1
        losses.append(total)
        avg = sum(losses[-20:]) / len(losses[-20:])
        print(f"[train] {step}/{steps} loss {avg:.3f}", flush=True)
        if stop["now"]:
            save_ckpt()
            print(f"[train] stopped at step {step}; run the same command again to continue", flush=True)
            sys.exit(130)
        if step % int(job.get("save_every", 25)) == 0 and step < steps:
            save_ckpt()
    out_dir = Path(job["out"])
    merged = model.merge_and_unload()
    merged = merged.to(torch.bfloat16)
    merged.save_pretrained(str(out_dir), safe_serialization=True)
    tok.save_pretrained(str(out_dir))
    report = {"examples": len(data), "steps": steps, "first_loss": round(losses[0], 3) if losses else None,
              "last_loss": round(sum(losses[-20:]) / max(1, len(losses[-20:])), 3), "seconds": round(time.time() - began)}
    (work / "report.json").write_text(json.dumps(report))
    print("[train] done " + json.dumps(report), flush=True)
    return report


if __name__ == "__main__":
    torch.set_num_threads(max(1, int(os.environ.get("TLAV_THREADS") or os.cpu_count() or 1)))
    run(json.loads(Path(sys.argv[1]).read_text()))
