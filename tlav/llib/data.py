"""LLIB training data: whatever the person has, turned into examples a model can learn from.

Sources:
- a file or folder: chats or Q&A (.jsonl, .json, .csv, .tsv) are learned as conversations; plain
  documents (.txt, .md) as text to continue (the model picks up their facts and style);
- `chats`: the chats saved in Tlav's terminal (/save NAME);
- a Hugging Face dataset (`hf:owner/name`, or found for a skill): read as JSON through Hugging Face's
  dataset viewer, a page at a time, so nothing else needs installing.

Each example is {"messages": [{"role": ..., "content": ...}, ...]} or {"text": "..."}; they're written
as JSON lines for LLIB's training script.
"""
import csv
import io
import json
import re
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Dict, Iterable, List, Optional

from .. import config
from ..hub import HF, _request

VIEWER = "https://datasets-server.huggingface.co"
DOC_SUFFIXES = (".txt", ".md", ".markdown", ".rst")
CHAT_SUFFIXES = (".jsonl", ".json", ".csv", ".tsv")
CHUNK_CHARS = 1800                  # a document is learned in pieces of about 450 tokens
OPEN_LICENSES = re.compile(r"^(mit|apache-2\.0|cc0-1\.0|cc-by-4\.0|cc-by-sa-4\.0|cc-by-3\.0|bsd.*|odc-by|"
                           r"openrail.*)$")

# Column pairs that hold a question and its answer, most common first
PAIRS = [("question", "answer"), ("instruction", "output"), ("instruction", "response"), ("prompt", "response"),
         ("prompt", "completion"), ("problem", "solution"), ("query", "response"), ("input", "output"),
         ("question", "response"), ("Question", "Answer"), ("context", "response"), ("human", "assistant"),
         ("user", "assistant"), ("src", "tgt")]
ROLE = {"human": "user", "user": "user", "gpt": "assistant", "assistant": "assistant", "bot": "assistant",
        "model": "assistant", "system": "system", "chatgpt": "assistant"}


def _clean(s) -> str:
    return str(s if s is not None else "").strip()


def to_example(row: dict) -> Optional[dict]:
    """One dataset row as a conversation, or None when its shape isn't one LLIB knows."""
    for key in ("messages", "conversations", "conversation", "chat", "dialog"):
        conv = row.get(key)
        if isinstance(conv, list) and conv and isinstance(conv[0], dict):
            msgs = []
            for m in conv:
                role = ROLE.get(_clean(m.get("role") or m.get("from") or m.get("speaker")).lower())
                text = _clean(m.get("content") if "content" in m else m.get("value") if "value" in m else m.get("text"))
                if role and text:
                    msgs.append({"role": role, "content": text})
            if any(m["role"] == "assistant" for m in msgs) and any(m["role"] == "user" for m in msgs):
                return {"messages": msgs}
            return None
    opts = [row.get(k) for k in ("opa", "opb", "opc", "opd")]
    if _clean(row.get("question")) and all(_clean(o) for o in opts) and isinstance(row.get("cop"), int) and 0 <= row["cop"] < 4:
        letters = "ABCD"                                  # multiple choice (MedMCQA and the like)
        q = _clean(row["question"]) + "\n" + "\n".join(f"{letters[i]}) {_clean(o)}" for i, o in enumerate(opts))
        a = f"{letters[row['cop']]}) {_clean(opts[row['cop']])}"
        if _clean(row.get("exp")):
            a += "\n\n" + _clean(row["exp"])
        return {"messages": [{"role": "user", "content": q}, {"role": "assistant", "content": a}]}
    for q, a in PAIRS:
        if _clean(row.get(q)) and _clean(row.get(a)):
            question = _clean(row[q])
            if q == "instruction" and _clean(row.get("input")):
                question += "\n\n" + _clean(row["input"])
            return {"messages": [{"role": "user", "content": question}, {"role": "assistant", "content": tidy_answer(_clean(row[a]))}]}
    if _clean(row.get("text")):
        return {"text": _clean(row["text"])}
    return None


def tidy_answer(a: str) -> str:
    """Calculator marks and answer markers some datasets carry (GSM8K: '48/2 = <<48/2=24>>24 ... #### 72')."""
    a = re.sub(r"[ \t]+(?=\n|$)", "", re.sub(r"<<[^<>]*>>", "", a))
    return re.sub(r"\n?####\s*(.+)\s*$", r"\nThe answer is \1.", a).strip()


def chunks(text: str, size: int = CHUNK_CHARS) -> List[str]:
    """A document in pieces at paragraph ends, each about `size` characters (fewer in scripts that take more
    tokens for each: what doesn't fit in an example's 512 tokens isn't learned at all)."""
    size = max(200, int(size / (1 + 3 * sum(ch > "\u036f" for ch in text) / max(1, len(text)))))
    out, cur = [], ""
    for para in re.split(r"\n\s*\n", text):
        para = para.strip()
        if not para:
            continue
        if len(para) > size and cur:
            out.append(cur)
            cur = ""
        while len(para) > size:                      # one huge paragraph: split it at a sentence end
            cut = max(para.rfind(end, 0, size) for end in (". ", "\u3002", "\u0964 "))      # also 。 and ।
            cut = cut + 1 if cut > size // 3 else size
            out.append(para[:cut].strip())
            para = para[cut:].strip()
        if len(cur) + len(para) > size and cur:
            out.append(cur)
            cur = para
        else:
            cur = (cur + "\n\n" + para).strip()
    if cur:
        out.append(cur)
    return out


def from_file(path: Path) -> List[dict]:
    """A file's examples. RuntimeError names the file (and the line) when it can't be read."""
    from ..chat import decode_text
    s = path.suffix.lower()
    if s not in DOC_SUFFIXES + CHAT_SUFFIXES:
        raise RuntimeError(f"{path.name}: LLIB learns from .txt and .md documents and from .jsonl, .json, .csv or .tsv "
                           "questions and answers. Save a PDF or Word file as text first.")
    text = decode_text(path.read_bytes())
    if s in DOC_SUFFIXES:
        return [{"text": c} for c in chunks(text)]
    if s == ".jsonl":
        rows = []
        for i, ln in enumerate(text.split("\n"), 1):
            if ln.strip():
                try:
                    rows.append(json.loads(ln))
                except ValueError as e:
                    raise RuntimeError(f"{path.name}, line {i}, isn't valid JSON ({e}).") from None
    elif s == ".json":
        try:
            data = json.loads(text)
        except ValueError as e:
            raise RuntimeError(f"{path.name} isn't valid JSON ({e}).") from None
        if isinstance(data, dict) and isinstance(data.get("messages"), list):      # a chat saved by Tlav
            return chat_examples(data["messages"])
        rows = data if isinstance(data, list) else (data.get("data") or data.get("rows") or []) if isinstance(data, dict) else []
        rows = rows if isinstance(rows, list) else []
    elif s in (".csv", ".tsv"):
        first_line = text.lstrip().split("\n", 1)[0]
        # Excel writes semicolons in many countries, and tabs in its "Unicode text"
        mark = "\t" if s == ".tsv" else max(",;\t", key=first_line.count) if any(c in first_line for c in ",;\t") else ","
        csv.field_size_limit(1 << 27)                # (Python's own limit is 131,072 characters a cell)
        try:
            rows = list(csv.DictReader(io.StringIO(text, newline=""), delimiter=mark))
        except csv.Error as e:
            raise RuntimeError(f"{path.name} can't be read as a table ({e}).") from None
        if rows and not any(to_example(rows[0]) for _ in [0]):
            first, second = list(rows[0])[:2] if len(rows[0]) >= 2 else (None, None)   # any two columns: question, answer
            if first:
                rows = [{"question": r.get(first), "answer": r.get(second)} for r in rows]
    else:
        return []
    return [e for e in (to_example(r) for r in rows if isinstance(r, dict)) if e]


def chat_examples(messages: List[dict]) -> List[dict]:
    """A saved chat: the whole conversation is one example (the model learns every answer in it)."""
    msgs = [{"role": m["role"], "content": m["content"]} for m in messages
            if m.get("role") in ("user", "assistant", "system") and isinstance(m.get("content"), str) and m["content"].strip()]
    return [{"messages": msgs}] if any(m["role"] == "assistant" for m in msgs) else []


def from_path(path: Path, say=print) -> List[dict]:
    if path.is_dir():
        out = []
        base = len(path.parts)
        for f in sorted(path.rglob("*")):
            if f.is_file() and f.suffix.lower() in DOC_SUFFIXES + CHAT_SUFFIXES and not any(p.startswith(".") for p in f.parts[base:]):
                try:
                    out += from_file(f)
                except (RuntimeError, OSError) as e:      # one bad file doesn't stop the folder
                    say(f"  Skipping {e}")
        return out
    return from_file(path)


def from_chats() -> List[dict]:
    out = []
    for f in sorted((config.home() / "chats").glob("*.json")):
        try:
            out += chat_examples(json.loads(f.read_text()).get("messages", []))
        except (OSError, ValueError, AttributeError):
            continue
    return out


# ---------------------------------------------------------------- Hugging Face datasets

WAITS = (5, 15, 30, 60)          # seconds to wait when Hugging Face says "too many requests"


def _get(url: str, sleep=None):
    """JSON from Hugging Face. When it asks to slow down (429), wait and try again, longer each time."""
    import time
    import urllib.error
    sleep = sleep or time.sleep
    for i, wait in enumerate(WAITS + (None,)):
        try:
            with urllib.request.urlopen(_request(url), timeout=30) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code != 429 or wait is None:
                raise
            ra = e.headers.get("Retry-After") if e.headers else None
            sleep(min(120, int(ra)) if ra and ra.isdigit() else wait)


def splits(dataset: str) -> List[dict]:
    return _get(f"{VIEWER}/splits?dataset={urllib.parse.quote(dataset)}").get("splits") or []


def rows(dataset: str, config_name: str, split: str, offset: int, length: int = 100) -> List[dict]:
    q = urllib.parse.urlencode({"dataset": dataset, "config": config_name, "split": split, "offset": offset, "length": length})
    return [r["row"] for r in _get(f"{VIEWER}/rows?{q}").get("rows") or []]


def from_hub(dataset: str, limit: int = 2000, say=None) -> List[dict]:
    """Up to `limit` examples from a Hugging Face dataset's training split."""
    sp = splits(dataset)
    if not sp:
        raise RuntimeError(f"Hugging Face can't show the dataset {dataset} (private, gated or too new). Pick another.")
    pick = next((s for s in sp if s["split"] == "train"), sp[0])
    out, offset = [], 0
    while len(out) < limit:
        try:
            got = rows(dataset, pick["config"], pick["split"], offset)
        except Exception as e:  # noqa: BLE001 - still busy after waiting: enough examples already is enough
            if len(out) >= 50 and getattr(e, "code", None) == 429:
                break
            raise
        if not got:
            break
        offset += len(got)
        out += [e for e in (to_example(r) for r in got) if e]
        if say:
            say(len(out), limit)
        if offset >= 100 and not out:
            raise RuntimeError(f"{dataset} isn't in a shape LLIB can learn from (no question/answer or chat columns).")
    return out[:limit]


# The well-known, openly licensed datasets for some skills, tried before searching
KNOWN_DATASETS = {"maths": ["openai/gsm8k"],                       # MIT
                  "code": ["sahil2801/CodeAlpaca-20k"],                # CC-BY-4.0
                  "medicine": ["openlifescienceai/medmcqa"]}           # Apache-2.0
SEARCH = {"maths": "math", "medicine": "medical", "code": "code", "law": "legal", "finance": "finance",
          "writing": "writing", "science": "science", "reasoning": "reasoning", "languages": "translation",
          "teaching": "education", "chat": "chat", "tools": "function calling", "data analysis": "data analysis",
          "statistics": "statistics", "security": "cybersecurity", "summarising": "summarization"}


def license_of(tags: Iterable[str]) -> str:
    return next((t.split(":", 1)[1] for t in tags if t.startswith("license:")), "")


def find_datasets(skill: str, limit: int = 5) -> List[Dict]:
    """Openly licensed text datasets for a skill on Hugging Face, best known first, then most downloaded."""
    from .find import understand
    skill = understand(skill)
    out = [{"id": d, "license": "", "downloads": 0, "known": True} for d in KNOWN_DATASETS.get(skill, [])]
    q = urllib.parse.urlencode({"search": SEARCH.get(skill, skill), "sort": "downloads", "limit": "40", "full": "true"})
    try:
        found = _get(f"{HF}/api/datasets?{q}")
    except Exception:  # noqa: BLE001 - offline: only the known ones
        found = []
    for d in found:
        tags = d.get("tags") or []
        lic = license_of(tags)
        if d.get("gated") or d.get("private") or not OPEN_LICENSES.match(lic or "x"):
            continue
        if any(t in tags for t in ("modality:image", "modality:audio", "modality:video")):
            continue
        if d["id"] not in [x["id"] for x in out]:
            out.append({"id": d["id"], "license": lic, "downloads": int(d.get("downloads") or 0), "known": False})
    return out[:limit]


def save(examples: List[dict], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for e in examples:
            # (these three count as line ends for some readers, and would cut an example in two)
            line = re.sub("[\x85\u2028\u2029]", lambda m: f"\\u{ord(m.group()):04x}", json.dumps(e, ensure_ascii=False))
            f.write(line + "\n")
    return path


def describe(examples: List[dict]) -> str:
    chats = sum(1 for e in examples if "messages" in e)
    docs = len(examples) - chats
    parts = []
    if chats:
        parts.append(f"{chats} conversation{'s' if chats != 1 else ''}")
    if docs:
        parts.append(f"{docs} piece{'s' if docs != 1 else ''} of text")
    return " and ".join(parts) or "nothing usable"
