"""Minimal Hugging Face downloader (stdlib only, resumable)."""

import hashlib
import json
import os
import re
import shutil
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import List, Optional

from . import config

HF = os.environ.get("HF_ENDPOINT", "https://huggingface.co")


def _request(url: str) -> urllib.request.Request:
    req = urllib.request.Request(url, headers={"User-Agent": "tlav"})
    token = os.environ.get("HF_TOKEN")
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    return req


def file_url(repo: str, filename: str) -> str:
    """Where a file is fetched. Names can have spaces, accents, # or %."""
    return f"{HF}/{repo}/resolve/main/{urllib.parse.quote(filename)}"


def list_files(repo: str) -> List[str]:
    with urllib.request.urlopen(_request(f"{HF}/api/models/{repo}"), timeout=30) as r:
        data = json.load(r)
    return [s["rfilename"] for s in data.get("siblings", [])]


SIDECAR = re.compile(r"^(mtp|dspark|dflash\d?|eagle3|draft|lilicorr)[-_]|mmproj", re.I)


def is_sidecar(filename: str) -> bool:
    """Files that go with a model but aren't one: speed-up drafters (mtp-, dspark-, dflash-, eagle3-)
    and vision projectors. Never offered or downloaded as the model itself."""
    return bool(SIDECAR.search(filename.rsplit("/", 1)[-1]))


def mmproj_local_name(repo: str, name: str) -> str:
    """Where a picture part is kept. Some repos name it only by precision ('mmproj-F16.gguf',
    'mmproj-model-f16.gguf'), the same in every repo: two such models would share one file and the second
    would load the wrong one. Those get the model's name: 'mmproj-medgemma-4b-it-F16.gguf' (which also pairs
    it with its model). A name with "mmproj" in the middle gets it in front, so Tlav knows it for a picture
    part and never lists it as a chat model."""
    base = name.rsplit("/", 1)[-1]
    stem = base[:-len(".gguf")] if base.lower().endswith(".gguf") else base
    rest = re.sub(r"mmproj", "", stem, flags=re.I).strip("-_. ")
    m = re.fullmatch(r"(?:(?:model|vision|proj|projector)[-_.]?)*(f16|bf16|f32|q8_0|fp16)?", rest, re.I)
    if m:
        model = re.sub(r"[-_.]gguf$", "", repo.rsplit("/", 1)[-1], flags=re.I)
        return f"mmproj-{model}-{m.group(1) or 'f16'}.gguf"
    return base if base.lower().startswith("mmproj") else "mmproj-" + base


def find_mmproj(files: List[str]) -> Optional[str]:
    """The model's vision (and for some, hearing) part: the projector file that lets it read pictures."""
    proj = [f for f in files if "mmproj" in f.rsplit("/", 1)[-1].lower() and f.endswith(".gguf")]
    for pref in ("f16", "bf16", "q8_0"):
        hit = [f for f in proj if re.search(rf"[-_.]{pref}\.gguf$", f, re.I)]
        if hit:
            return sorted(hit, key=len)[0]
    return next((f for f in proj if "f32" not in f.lower()), None)


def list_sizes(repo: str) -> dict:
    """Every file of a repo (also in its folders) with its size in bytes."""
    with urllib.request.urlopen(_request(f"{HF}/api/models/{repo}/tree/main?recursive=true"), timeout=30) as r:
        items = json.load(r)
    return {i["path"]: int(i.get("lfs", {}).get("size") or i.get("size") or 0) for i in items if i.get("type") == "file"}


def file_size(repo: str, filename: str) -> Optional[int]:
    """Bytes of a file on the hub (no download)."""
    req = _request(file_url(repo, filename))
    req.get_method = lambda: "HEAD"
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            n = r.headers.get("X-Linked-Size") or r.headers.get("Content-Length")
            return int(n) if n else None
    except (OSError, ValueError):
        return None


def find_quant_file(files: List[str], quant: str) -> Optional[str]:
    """Pick the single-file GGUF for a quant, e.g. 'X-Q4_K_M.gguf' (not 'X-Q4_K_M-fp16.gguf')."""
    pat = re.compile(r"^(.*)[-.]" + re.escape(quant) + r"\.gguf$", re.I)
    # reject mixed files such as 'X-Q8_0-f16.gguf' (Q8_0 weights, f16 embeddings)
    other_quant = re.compile(r"[-.](I?Q\d\w*|b?f16|f32)$", re.I)
    hits = []
    for f in files:
        m = pat.match(f)
        if m and "/" not in f and not other_quant.search(m.group(1)) and not is_sidecar(f):
            hits.append(f)
    if not hits:
        return None
    return sorted(hits, key=len)[0]


def find_source_file(files: List[str]) -> Optional[tuple]:
    """Highest-precision file available to compress from: (filename, quant)."""
    for q in ("F16", "BF16", "f16", "bf16", "Q8_0"):
        f = find_quant_file(files, q)
        if f:
            return f, q.upper()
    return None


def _fmt(n: float) -> str:
    return f"{n / 1024 ** 3:.2f} GB" if n > 1024 ** 3 else f"{n / 1024 ** 2:.0f} MB"


def _growing(part: Path, wait: float = 1.5) -> bool:
    """Is another Tlav program writing this unfinished download right now? Two writing one file spoil it."""
    try:
        was = part.stat()
        if time.time() - was.st_mtime > 5:
            return False
        time.sleep(wait)
        return part.stat().st_size > was.st_size
    except OSError:
        return False


def download(repo: str, filename: str, dest_dir: Optional[Path] = None, quiet: bool = False,
             retries: int = 4, save_as: Optional[str] = None) -> Path:
    """Download with resume. Flaky connections are retried automatically (continuing where they
    stopped); a file that isn't a valid model is fetched again. `save_as`: a different local name."""
    dest_dir = dest_dir or config.models_dir()
    dest = dest_dir / (save_as or filename)
    dest.parent.mkdir(parents=True, exist_ok=True)      # a file kept in a folder on the hub
    if dest.exists():
        if filename.endswith(".gguf") and not _looks_like_gguf(dest):
            dest.unlink()   # damaged or not a model (e.g. an error page saved by mistake): fetch again
        else:
            return dest
    import socket
    import urllib.error
    part = dest.with_suffix(dest.suffix + ".part")
    if _growing(part):
        raise RuntimeError(f"{dest.name} is already being downloaded by another Tlav window. Wait for that one to "
                           "finish (or stop it), then run the same command again.")
    for attempt in range(retries + 1):
        try:
            return _download_once(repo, filename, dest, quiet)
        except Damaged:
            if attempt >= 1:
                raise                  # damaged twice: a disk or memory problem, not bad luck
            if not quiet:
                sys.stderr.write(f"\n  {filename} arrived damaged; downloading it again...\n")
        except urllib.error.HTTPError as e:
            if e.code == 416 and part.exists() and (not filename.endswith(".gguf") or _looks_like_gguf(part)):
                expected = published(repo, filename)    # it had all arrived; only the final rename was missed
                if expected and file_checksum(part, expected[0]) != expected[1]:
                    part.unlink()                         # ...or so it seemed: fetch it again
                    continue
                os.replace(part, dest)
                remember(dest, repo, filename, expected)
                return dest
            if e.code not in (429, 500, 502, 503, 504) or attempt == retries:
                raise                  # missing/private file: retrying won't help
            wait = 2 ** (attempt + 1)
            if not quiet:
                sys.stderr.write(f"\n  Hugging Face is busy ({e.code}); trying again in {wait}s...\n")
            time.sleep(wait)
        except (urllib.error.URLError, socket.timeout, TimeoutError, ConnectionError, IOError) as e:
            if attempt == retries or getattr(e, "errno", None) == 28:   # 28 = disk full
                raise
            wait = 2 ** (attempt + 1)
            if not quiet:
                sys.stderr.write(f"\n  connection dropped ({str(e)[:60]}); continuing in {wait}s...\n")
            time.sleep(wait)
    return dest


# Set by the setup screen to draw its own progress bar: PROGRESS(done_bytes, total_bytes, bytes_per_s)
PROGRESS = None


def _looks_like_gguf(path: Path) -> bool:
    try:
        with open(path, "rb") as f:
            return f.read(4) == b"GGUF" and path.stat().st_size > 1024 * 1024
    except OSError:
        return False


class Damaged(ValueError):
    """The file that arrived isn't the one Hugging Face has (its SHA-256 differs)."""


def same_host_token(old, new):
    """A redirect to another server (the download servers) doesn't get the person's Hugging Face token."""
    if new is not None and old.host != new.host:
        new.remove_header("Authorization")
    return new


class _Checksum(urllib.request.HTTPRedirectHandler):
    """Hugging Face sends a model file's SHA-256 (X-Linked-Etag) with its redirect to the download
    server: note it on the way, so the file can be checked once it has arrived. A small file that
    isn't kept in large-file storage comes straight from Hugging Face, with its git checksum (a SHA-1
    of the file) as ETag."""

    def __init__(self):
        self.sha256 = None
        self.git_sha1 = None
        self.redirected = False

    def note(self, headers, final: bool = False) -> None:
        tag = (headers.get("X-Linked-Etag") or "").replace("W/", "").strip('" ').lower()
        if re.fullmatch(r"[0-9a-f]{64}", tag):
            self.sha256 = tag
        # Only an answer from Hugging Face itself (it names the repo's commit) carries the git checksum:
        # a download server's own ETag means something else.
        if final and not self.redirected and not self.sha256 and headers.get("X-Repo-Commit"):
            etag = (headers.get("ETag") or "").replace("W/", "").strip('" ').lower()
            if re.fullmatch(r"[0-9a-f]{40}", etag):
                self.git_sha1 = etag

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        self.note(headers)
        self.redirected = True
        return same_host_token(req, super().redirect_request(req, fp, code, msg, headers, newurl))

    def expected(self) -> Optional[tuple]:
        if self.sha256:
            return ("sha256", self.sha256)
        if self.git_sha1:
            return ("git-sha1", self.git_sha1)
        return None


def _open(req, timeout: float):
    """(response, ("sha256" | "git-sha1", hex) when Hugging Face said it with the file, else None)."""
    check = _Checksum()
    r = urllib.request.build_opener(check).open(req, timeout=timeout)
    check.note(r.headers, final=True)          # a mirror that answers without a redirect
    return r, check.expected()


def published(repo: str, filename: str) -> Optional[tuple]:
    """The checksum Hugging Face publishes for a file, asked from its file list: the SHA-256 for a large
    file, else the file's git checksum. For when the download itself didn't carry it (a proxy that drops
    headers, a mirror). None when it can't say."""
    folder = filename.rsplit("/", 1)[0] if "/" in filename else ""
    url = f"{HF}/api/models/{repo}/tree/main" + (f"/{urllib.parse.quote(folder)}" if folder else "")
    try:
        with urllib.request.urlopen(_request(url), timeout=15) as r:
            items = json.load(r)
    except Exception:  # noqa: BLE001 - no answer: the download goes on as before, marked unchecked
        return None
    for i in items if isinstance(items, list) else []:
        if isinstance(i, dict) and i.get("path") == filename:
            oid = str((i.get("lfs") or {}).get("oid") or "").lower()
            if re.fullmatch(r"[0-9a-f]{64}", oid):
                return ("sha256", oid)
            oid = str(i.get("oid") or "").lower()
            if not i.get("lfs") and re.fullmatch(r"[0-9a-f]{40}", oid):
                return ("git-sha1", oid)
    return None


def git_sha1(path: Path) -> str:
    """A file's checksum the way git (and Hugging Face) compute it: SHA-1 of "blob <size>\\0" + the file."""
    h = hashlib.sha1()
    h.update(b"blob %d\0" % path.stat().st_size)
    _hash_file(path, h)
    return h.hexdigest()


def file_checksum(path: Path, kind: str) -> str:
    if kind == "git-sha1":
        return git_sha1(path)
    h = hashlib.sha256()
    _hash_file(path, h)
    return h.hexdigest()


# ------------------------------------------------------------------ the record of what was checked
# Every download Tlav keeps is noted with the checksum it was checked against, so `tlav verify` can tell
# later whether a model on this computer is still exactly the file Hugging Face published.

def _record_file() -> Path:
    return config.home() / "checksums.json"


def _key(path: Path) -> str:
    p = Path(path).resolve()
    try:
        return p.relative_to(config.home().resolve()).as_posix()
    except ValueError:
        return str(p)


def checksum_records() -> dict:
    try:
        data = json.loads(_record_file().read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def path_of(key: str) -> Path:
    p = Path(key)
    return p if p.is_absolute() else config.home() / p


def remember(dest: Path, repo: str, filename: str, expected: Optional[tuple]) -> None:
    """Note a kept download. Never stops a download: the record is a bonus."""
    try:
        entry = {"repo": repo, "file": filename, "size": Path(dest).stat().st_size, "at": int(time.time())}
        if expected:
            entry["kind"], entry["checksum"] = expected
        with config.file_lock("state.lock"):             # two downloads finishing together both get noted
            recs = checksum_records()
            recs[_key(dest)] = entry
            f = _record_file()
            tmp = f.with_name(f.name + f".{os.getpid()}.tmp")
            tmp.write_text(json.dumps(recs, indent=1, sort_keys=True), encoding="utf-8")
            os.replace(tmp, f)
    except OSError:
        pass


def moved(old: Path, new: Path) -> None:
    """A noted download was moved (a media model's file, out of its .parts folder): its note goes with it."""
    try:
        with config.file_lock("state.lock"):
            recs = checksum_records()
            entry = recs.pop(_key(old), None)
            if entry is None:
                return
            recs[_key(new)] = entry
            f = _record_file()
            tmp = f.with_name(f.name + f".{os.getpid()}.tmp")
            tmp.write_text(json.dumps(recs, indent=1, sort_keys=True), encoding="utf-8")
            os.replace(tmp, f)
    except OSError:
        pass


def _hash_file(path: Path, h) -> None:
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)


def _download_once(repo: str, filename: str, dest: Path, quiet: bool) -> Path:
    part = dest.with_suffix(dest.suffix + ".part")
    have = part.stat().st_size if part.exists() else 0
    req = _request(file_url(repo, filename))
    if have:
        req.add_header("Range", f"bytes={have}-")
    r, expected = _open(req, 60)
    with r:
        if have and r.status != 206:  # server ignored the range: start over
            have = 0
        if not expected:
            expected = published(repo, filename)
        # a large file is checked as it arrives; a small one (git checksum) is read again at the end
        digest = hashlib.sha256() if expected and expected[0] == "sha256" else None
        if digest and have:
            _hash_file(part, digest)           # what came before the connection dropped
        total = int(r.headers.get("Content-Length", 0)) + have
        need = total - have
        free = shutil.disk_usage(dest.parent).free
        if need and free < need + 200 * 1024 ** 2:
            raise OSError(28, f"Not enough disk space for {filename}: it needs {_fmt(need)} more, "
                              f"only {_fmt(free)} is free. Free some space, or pick a smaller model.")
        mode = "ab" if have else "wb"
        t0, done, last = time.time(), have, 0.0
        tty = sys.stderr.isatty()
        with open(part, mode) as f:
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
                if digest:
                    digest.update(chunk)
                done += len(chunk)
                now = time.time()
                if PROGRESS and total and (now - last > 0.2 or done == total):
                    last = now
                    PROGRESS(done, total, (done - have) / max(now - t0, 1e-6))
                elif not quiet and not PROGRESS and total and (now - last > (0.25 if tty else 10) or done == total):
                    last = now
                    speed = (done - have) / max(time.time() - t0, 1e-6)
                    line = f"  {filename}: {_fmt(done)} / {_fmt(total)} ({100 * done / total:.0f}%, {_fmt(speed)}/s)"
                    if tty:   # one row, redrawn in place: shorten the name rather than wrap
                        from .ui import ON, width
                        room = width() - 1
                        over = len(line) - room
                        if over > 0:
                            keep = max(8, len(filename) - over - 1)
                            line = f"  {filename[:keep]}…" + line[len(filename) + 2:]
                        # clear the old text: with a code where the console understands it, else spaces
                        line = ("\r\033[K" + line) if ON else ("\r" + line.ljust(room)[:room])
                    sys.stderr.write(line + ("" if tty else "\n"))
                    sys.stderr.flush()
    if not quiet and not PROGRESS:
        sys.stderr.write("\n")
    if total and part.stat().st_size != total:
        raise IOError(f"Download incomplete ({part.stat().st_size} of {total} bytes); rerun to resume.")
    if dest.name.endswith(".gguf") and not _looks_like_gguf(part):
        part.unlink()          # a web page (a Wi-Fi login or a network filter) arrived instead of the model
        raise ValueError(f"Got a web page instead of {filename} (often a Wi-Fi login page or a network filter). "
                         "Open any website to check you're online, then run the same command again.")
    if expected:
        got = digest.hexdigest() if digest else file_checksum(part, expected[0])
        if got != expected[1]:
            part.unlink()      # changed on the way (a network or disk error, or tampering): never keep it
            raise Damaged(f"{filename} didn't arrive intact (it doesn't match the checksum Hugging Face "
                          "publishes for it), so Tlav deleted it. Run the same command again to download it again.")
    os.replace(part, dest)
    remember(dest, repo, filename, expected)
    return dest
