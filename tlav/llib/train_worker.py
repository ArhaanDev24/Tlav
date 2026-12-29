"""LLIB's training, run by LLIB's own Python (PyTorch, transformers, peft): `python train_worker.py job.json`.

Standalone (no Tlav imports). It teaches a model the person's examples with LoRA: small extra
weights next to the model's own, so a 0.5B-8B model trains on an ordinary computer's memory. When
it's done, the extra weights are merged into the model and it's saved as a normal model folder.

- Conversations: the model learns the assistant's replies only (the questions are context).
- Text: the model learns to continue it (facts and style of documents).
- A checkpoint is saved every `save_every` steps and on Ctrl+C; run it again and it resumes there.
- Across PCs (WORLD_SIZE > 1, set by Tlav): every PC works through its own share of the examples
  and they add up only the small LoRA gradients each step (PyTorch's gloo, over TCP), so they take
  the same step and stay identical. The main PC (rank 0) alone keeps checkpoints and the result; on a
  resume it sends its weights and optimizer state to the others first. A stop anywhere stops all.

Progress lines Tlav reads:  [train] 12/200 loss 1.234
"""
import json
import math
import os
import random
import shutil
import signal
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist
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
        # the answers before this one are learned too, when the conversation so far is written the same way
        known = labels if ids and len(b) >= len(ids) and u[:len(ids)] == ids else []
        ids, labels = u, known + [-100] * (len(b) - len(known)) + u[len(b):]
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


def start_group(rank: int, world: int, minutes: int):
    """Join the other PCs. Each says which of its addresses to use (TLAV_TRAIN_IP): otherwise gloo
    takes the computer's name, which on many Linux PCs means 127.0.1.1 and nobody else can reach it."""
    from datetime import timedelta
    kw = {}
    ip = os.environ.get("TLAV_TRAIN_IP")
    if ip:
        try:
            opts = dist.ProcessGroupGloo._Options()
            opts._devices = [dist.ProcessGroupGloo.create_device(hostname=ip)]
            kw["pg_options"] = opts
        except (AttributeError, TypeError, RuntimeError):
            pass
    dist.init_process_group("gloo", rank=rank, world_size=world, timeout=timedelta(minutes=minutes), **kw)


def run(job: dict) -> dict:
    torch.manual_seed(job.get("seed", 0))
    random.seed(job.get("seed", 0))
    world, rank = int(os.environ.get("WORLD_SIZE", "1")), int(os.environ.get("RANK", "0"))
    lead = rank == 0
    if world > 1:
        start_group(rank, world, int(job.get("wait_minutes", 15)))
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
    examples = [json.loads(ln) for ln in Path(job["data"]).read_text(encoding="utf-8").split("\n") if ln.strip()]
    max_len = int(job.get("max_len", 512))
    data = [e for e in (encode(tok, ex, max_len) for ex in examples) if e]
    if not data:
        raise SystemExit("[train] none of the examples could be used")
    steps, accum = int(job["steps"]), int(job.get("accum", 4))
    state = None
    if lead and (ckpt / "state.pt").exists():
        try:
            from safetensors.torch import load_file
            state = torch.load(ckpt / "state.pt", weights_only=False)
            load_file(str(ckpt / "adapter" / "adapter_model.safetensors"))          # (whole? before the model is changed)
            model = PeftModel.from_pretrained(model, str(ckpt / "adapter"), is_trainable=True)
        except Exception as e:  # noqa: BLE001 - cut off by a crash or a full disk: it could never go on from there
            print(f"[train] the saved progress is damaged ({str(e).splitlines()[0][:80]}); starting again", flush=True)
            shutil.rmtree(ckpt, ignore_errors=True)
            state = None
    if state is None:
        r = int(job.get("rank", 16))
        model = get_peft_model(model, LoraConfig(r=r, lora_alpha=2 * r, lora_dropout=0.05, target_modules=lora_targets(model),
                                                 task_type="CAUSAL_LM"))
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=float(job.get("lr", 2e-4)), weight_decay=0.0)
    warm = max(1, steps // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps))))
    seed = int(job.get("seed", 0))
    order, pos, step, losses, first = list(range(len(data))), 0, 0, [], None
    random.Random(seed).shuffle(order)
    if state:
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        order, pos, step, losses = state["order"], state["pos"], state["step"], state.get("losses", [])
        first = state.get("first") or (losses[0] if losses else None)
        torch.set_rng_state(state["rng"])
        print(f"[train] resuming at step {step}", flush=True)
    if world > 1:
        # everyone starts from the main PC's weights, optimizer state and place in the examples
        for p_ in params:
            dist.broadcast(p_.data, 0)
        meta = torch.tensor([step, pos, 1 if state else 0], dtype=torch.long)
        dist.broadcast(meta, 0)
        step, pos, had = int(meta[0]), int(meta[1]), bool(meta[2])
        order_t = torch.tensor(order, dtype=torch.long)
        dist.broadcast(order_t, 0)
        order = order_t.tolist()
        if had:
            for p_ in params:
                st = opt.state[p_]
                if not st:
                    st.update(step=torch.tensor(0.0), exp_avg=torch.zeros_like(p_), exp_avg_sq=torch.zeros_like(p_))
                for k in ("step", "exp_avg", "exp_avg_sq"):
                    dist.broadcast(st[k], 0)
            if not lead:
                for _ in range(step):
                    sched.step()
        print(f"[train] {world} computers working together (this one is number {rank + 1})", flush=True)
    share = max(1, math.ceil(accum / world))         # examples per step on each PC

    def save_ckpt():
        if not lead:
            return
        tmp = work / "checkpoint.tmp"
        shutil.rmtree(tmp, ignore_errors=True)
        model.save_pretrained(str(tmp / "adapter"))
        torch.save({"opt": opt.state_dict(), "sched": sched.state_dict(), "order": order, "pos": pos, "step": step,
                    "losses": losses[-200:], "first": first, "rng": torch.get_rng_state()}, tmp / "state.pt")
        # (the last one stays until the new one is in its place: the power may go out at any moment)
        old = work / "checkpoint.old"
        shutil.rmtree(old, ignore_errors=True)
        if ckpt.exists():
            ckpt.rename(old)
        tmp.rename(ckpt)
        shutil.rmtree(old, ignore_errors=True)

    stop = {"now": False}
    signal.signal(signal.SIGINT, lambda *a: stop.update(now=True))
    for name in ("SIGTERM", "SIGBREAK"):          # SIGBREAK: Stop in the LLIB app on Windows
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), lambda *a: stop.update(now=True))
    model.train()
    began = time.time()
    every = int(job.get("save_every", 25))
    if world > 1:
        every = min(every, 10)          # more computers, more that can go away in the middle
    while step < steps:
        opt.zero_grad()
        total = 0.0
        for _ in range(share):
            if pos >= len(order):                    # a new pass: the same new order on every PC
                random.Random(seed * 100003 + step).shuffle(order)
                pos = 0
            ids, labels = data[order[(pos + rank) % len(order)]]
            pos += world
            out = model(input_ids=torch.tensor([ids]), labels=torch.tensor([labels]))
            (out.loss / share).backward()
            total += out.loss.item() / share
        halt = 1.0 if stop["now"] else 0.0
        if world > 1:
            # one exchange a step: every PC's gradients, its loss and whether it was asked to stop
            grads = [p_.grad if p_.grad is not None else torch.zeros_like(p_) for p_ in params]
            flat = torch.cat([g.reshape(-1) for g in grads] + [torch.tensor([total, halt])])
            dist.all_reduce(flat)
            flat /= world
            at = 0
            for p_, g in zip(params, grads):
                n = g.numel()
                p_.grad = flat[at:at + n].view_as(p_).clone()
                at += n
            total, halt = float(flat[at]), float(flat[at + 1])
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        step += 1
        losses.append(total)
        first = total if first is None else first
        avg = sum(losses[-20:]) / len(losses[-20:])
        if lead:
            print(f"[train] {step}/{steps} loss {avg:.3f}", flush=True)
        if halt > 0:
            save_ckpt()
            if lead:
                print(f"[train] stopped at step {step}; run the same command again to continue", flush=True)
            if world > 1:
                dist.destroy_process_group()
            sys.exit(130)
        if step % every == 0 and step < steps:
            save_ckpt()
    if not lead:
        dist.destroy_process_group()
        print("[train] done (the main computer keeps the result)", flush=True)
        return {}
    out_dir = Path(job["out"])
    merged = model.merge_and_unload()
    merged = merged.to(torch.bfloat16)
    merged.save_pretrained(str(out_dir), safe_serialization=True)
    tok.save_pretrained(str(out_dir))
    report = {"examples": len(data), "steps": steps, "first_loss": round(first, 3) if first is not None else None,
              "last_loss": round(sum(losses[-20:]) / max(1, len(losses[-20:])), 3), "seconds": round(time.time() - began)}
    (work / "report.json").write_text(json.dumps(report))
    print("[train] done " + json.dumps(report), flush=True)
    if world > 1:
        dist.destroy_process_group()
    return report


if __name__ == "__main__":
    torch.set_num_threads(max(1, int(os.environ.get("TLAV_THREADS") or os.cpu_count() or 1)))
    run(json.loads(Path(sys.argv[1]).read_text()))
