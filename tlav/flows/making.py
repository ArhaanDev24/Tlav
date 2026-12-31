"""Steps that make something: a text read aloud, a picture. Whether it's nice only a person can say; that the file is
there, opens, and isn't silent, cut off or blank, Tlav checks itself.
"""

import array
import base64
import io
import json
import os
import re
import time
import urllib.error
import urllib.request
import wave
from pathlib import Path
from typing import Any, List, Optional, Tuple

from .. import config
from . import pictures
from .checks import Said
from .steps import KINDS, Again, Ctx, Done, File, Kind, StepError, _gone, _part, _words, field, file_name, free, inside, near, place, put

LONG = 60000                     # letters of a text that are read aloud (about an hour)


def _ask(c: Ctx, tool: Any, path: str, body: Optional[dict] = None, secs: int = 900) -> bytes:
    """Ask an engine something, and give up when the person stops it."""
    import threading
    got: dict = {}

    def go():
        try:
            req = urllib.request.Request(tool.url + path, None if body is None else json.dumps(body).encode(), dict(tool.headers, **{"Content-Type": "application/json"}))
            with config.local_open(req, timeout=secs) as r:
                got["data"] = r.read()
        except urllib.error.HTTPError as e:
            try:
                got["error"] = e.read()[:2000].decode("utf-8", "replace")
            except OSError:
                got["error"] = str(e.code)
        except (OSError, ValueError) as e:
            got["gone"] = str(e)
    t = threading.Thread(target=go, daemon=True)
    t.start()
    while t.is_alive():
        t.join(.1)
        if c.stopped():
            raise StepError("Stopped.")
    if "data" in got:
        return got["data"]
    if "gone" in got:
        raise Again("The AI engine stopped answering. Try again; if it happens again, the computer hasn't enough memory for it.")
    raise EngineSaid(got["error"])


class EngineSaid(StepError):
    pass


def _save(c: Ctx, i: dict, data: bytes) -> None:
    p = Path(i["file"])
    c.made(str(p))
    part = _part(p)
    try:
        with open(part, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        c.point("copied")
        put(part, p)
    except OSError as e:
        _gone(part)
        raise _words(e, p) from None


def _name(c: Ctx, end: str, text: str) -> str:
    name = c.text("name").strip() or " ".join(re.findall(r"\w+", text)[:6]) or "Tlav"
    return file_name(name if name.lower().endswith(end) else name + end)


# ------------------------------------------------------------------ reading aloud

def parts_of(text: str, most: int = 400) -> List[str]:
    """Whole sentences, a few at a time."""
    out, now = [], ""
    for para in re.split(r"\n\s*\n|\n(?=[-\u2022*\d])", text):
        for s in re.findall(r"[^.!?\u3002\uff01\uff1f]+[.!?\u3002\uff01\uff1f]*[\"'\u201d\u00bb)]*\s*", " ".join(para.split())) or []:
            if now and len(now) + len(s) > most:
                out.append(now.strip())
                now = ""
            now += s
            while len(now) > most * 1.5:
                at = now.rfind(" ", 0, most)
                at = at if at > most / 2 else most
                out.append(now[:at].strip())
                now = now[at:]
        if len(now) > most / 2:
            out.append(now.strip())
            now = ""
        elif now:
            now = now.rstrip() + ("" if re.search(r"[.!?:;,\u3002]\s*$", now) else ".") + " "
    if now.strip():
        out.append(now.strip())
    return [x for x in out if re.search(r"\w", x)]


def speakable(text: str) -> str:
    """Without what nobody says aloud: marks for bold, tables' lines, long web addresses."""
    text = re.sub(r"https?://(?:www\.)?([^\s/]+)\S*", r"\1", text)
    text = re.sub(r"[*_#`~|]+|^\s*[-=]{3,}\s*$", " ", text, flags=re.M)
    return re.sub(r"[ \t]+", " ", text).strip()


def _samples(data: bytes) -> Tuple[array.array, int]:
    with wave.open(io.BytesIO(data)) as w:
        if w.getsampwidth() != 2 or w.getnchannels() != 1:
            raise ValueError("another kind of sound")
        xs = array.array("h")
        xs.frombytes(w.readframes(w.getnframes()))
        return xs, w.getframerate()


def plausible(text: str, xs: array.array, rate: int) -> str:
    """Why this can't be that text read aloud, or nothing."""
    secs = len(xs) / rate
    signs = len(re.findall(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]", text))
    digits = len(re.findall(r"\d", text))
    letters = len(re.findall(r"\w", text)) - signs - digits + signs * 2.4 + digits * 4
    top = max(abs(x) for x in xs[::7]) if len(xs) else 0
    if top < 200:
        return "it is silent"
    if secs < letters / 32 - .3:
        return "it is too short for the text"
    if secs > letters / 4 + 6:
        return "it is too long for the text"
    return ""


class Speak(Kind):
    id, group, name, icon, acts, ai, proven, engine = "speak", "Create", "Read aloud", "speaker", True, True, True, "voice"
    makes = "sound"
    about = "Turns a text or a document into a sound file (WAV) that you can play or send."
    fields = [field("text", "Text", "long"), field("folder", "Folder", "folder"), field("name", "File name", "text", need=False, help_="Empty: the first words of the text.")]
    gives = {"file": "the sound file", "name": "its name"}

    @staticmethod
    def _text(c: Ctx) -> str:
        """The words, or what stands in the file."""
        if isinstance(c.set.get("text"), File):
            from .ai import source
            return speakable(source(c, "text"))
        return speakable(c.text("text", "There's no text to read aloud."))

    def prepare(self, c):
        text = self._text(c)
        if not re.search(r"\w", text):
            raise StepError("There's no text to read aloud.")
        if len(text) > LONG:
            raise StepError(f"This text is too long to read aloud ({len(text):,} letters, and {LONG:,} is the most).")
        return {"file": str(free(inside(place(c.text("folder")), _name(c, ".wav", text)))), "words": text[:200], "letters": len(text)}

    def says(self, i):
        p = Path(i["file"])
        return "Read \u201c" + i["words"][:60] + ("\u2026" if len(i["words"]) > 60 else "") + f"\u201d aloud into {p.name} in {near(p.parent)}"

    def run(self, c, i):
        text = self._text(c)
        tool = c.model("voice")
        m = tool.m
        odd = [x for x in re.findall(r"[^\W\d_]", text) if ord(x) > 0x24f]
        if (m.languages or "").strip() == "English" and len(odd) > len(text) * .1:
            raise StepError(f"{m.name}, the voice on this computer, only reads English.")
        xs, rate, first = array.array("h"), 0, ""
        parts = parts_of(text)
        for n, part in enumerate(parts):
            if len(parts) > 1:
                c.tell(f"part {n + 1} of {len(parts)}")
            body = {"input": part, "response_format": "wav"}
            if m.defaults.get("voice"):
                body["voice"] = m.defaults["voice"]
            elif first and m.clone:                            # the same voice from start to end
                body["speaker_ref_b64"] = first
            why = ""
            for _try in range(3):
                try:
                    data = _ask(c, tool, "/v1/audio/speech", body)
                    got, r = _samples(data)
                except EngineSaid as e:
                    raise StepError(f"The voice couldn't read this part: \u201c{part[:60]}\u201d. ({str(e)[:120]})") from None
                except (wave.Error, ValueError, EOFError):
                    raise Again("The voice gave no usable sound.") from None
                why = plausible(part, got, r)
                if not why:
                    break
            if why:
                raise Again(f"The voice stumbled over \u201c{part[:60]}\u201d: {why}.")
            if rate and r != rate:
                raise Again("The voice changed its kind of sound in the middle.")
            rate = r
            if not first:
                first = base64.b64encode(data).decode()
            if xs:
                xs.extend([0] * int(rate * .35))
            xs.extend(got)
        out = io.BytesIO()
        with wave.open(out, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(rate)
            w.writeframes(xs.tobytes())
        c.point("before")
        _save(c, i, out.getvalue())
        return self._done(i)

    def _done(self, i) -> Done:
        p = Path(i["file"])
        try:
            with wave.open(str(p)) as w:
                secs = w.getnframes() / w.getframerate()
            ok = secs > i["letters"] / 45 - 1
        except (OSError, wave.Error, EOFError, ZeroDivisionError):
            ok, secs = False, 0
        long = f"{int(secs) // 60}:{int(secs) % 60:02d}"
        return Done({"file": str(p), "name": p.name, "_show": {"sound": str(p), "text": i["words"], "long": long}}, said=[Said(ok, f"The sound file is there, {long} long" if ok else "The sound file isn't complete")])

    def recover(self, c, i):
        _gone(_part(Path(i["file"])))
        return self._done(i) if Path(i["file"]).exists() else None          # (it only gets its name when it's complete)


# ------------------------------------------------------------------ pictures

SHAPES = {"square": (1, 1), "wide": (3, 2), "tall": (2, 3)}


def size_for(m: Any, hw: Any, a: float) -> Tuple[int, int]:
    """Width and height this computer makes in a bearable time, in steps of 64."""
    from .. import media
    side = media.first_size(m, hw)[0] or 512
    w, h = side * a ** .5, side / a ** .5
    if a != 1:
        w, h = w * 1.06, h * 1.06
    return max(256, round(w / 64) * 64), max(256, round(h / 64) * 64)


def blank(data: bytes) -> bool:
    """One colour all over (a failed decoder gives that)."""
    about = pictures.look(data)
    return about["kind"] == "png" and len(data) < about["w"] * about["h"] * .012


class MakePicture(Kind):
    id, group, name, icon, acts, ai, engine = "make_picture", "Create", "Make a picture", "brush", True, True, "pictures"
    makes = "picture"
    about = "Paints a picture from a description, or changes one you have."
    fields = [field("prompt", "What should be on it", "long", help_="In English it works best. For example: a red bicycle in front of a bakery, morning light"),
              field("from", "Change this picture", "file", need=False, help_="Empty: a new picture."),
              field("much", "How much to change", "choice", need=False, options=[["little", "A little"], ["middle", "Medium"], ["lot", "A lot"]], default="middle"),
              field("shape", "Shape", "choice", options=[["square", "Square"], ["wide", "Wide"], ["tall", "Tall"]], default="square"),
              field("folder", "Folder", "folder"), field("name", "File name", "text", need=False, help_="Empty: the first words of the description.")]
    gives = {"file": "the picture", "name": "its name"}

    def prepare(self, c):
        prompt = " ".join(c.text("prompt", "There's no description of the picture.").split())[:2000]
        src = c.text("from").strip()
        if src and not Path(src).is_file():
            raise StepError(f"{Path(src).name} isn't there any more.")
        return {"file": str(free(inside(place(c.text("folder")), _name(c, ".png", prompt)))), "prompt": prompt, "from": src}

    def says(self, i):
        p = Path(i["file"])
        return (f"Change {Path(i['from']).name}" if i["from"] else "Paint a picture") + " (\u201c" + i["prompt"][:60] + ("\u2026" if len(i["prompt"]) > 60 else "") + f"\u201d) and save it as {p.name} in {near(p.parent)}"

    def run(self, c, i):
        from .. import hardware
        src = pictures.cut(Path(i["from"]), side=1024)[0] if i["from"] else None
        tool = c.model("pictures")
        m, d = tool.m, tool.m.defaults
        if src and not m.can_edit:
            raise StepError(f"{m.name}, the picture model on this computer, can't change pictures, only make new ones.")
        shape = SHAPES[c.set.get("shape") or "square"]
        a = shape[0] / shape[1]
        if src:
            about = pictures.look(src)
            a = max(.4, min(2.5, about["w"] / about["h"]))
        w, h = size_for(m, hardware.detect(), a)
        steps = int(d.get("steps") or 4)
        for smaller in range(3):
            body = {"prompt": i["prompt"], "width": w, "height": h, "seed": -1, "batch_count": 1, "output_format": "png",
                    "sample_params": {"sample_steps": steps, "sample_method": d.get("sampler") or "euler", "guidance": {"txt_cfg": d.get("cfg_scale") or 1}}}
            if src and m.id == "sd-turbo":
                body.update(init_image=pictures.url(src), strength={"little": .35, "lot": .75}.get(c.set.get("much"), .5))
                body["sample_params"]["sample_steps"] = max(steps, 4)
            elif src:
                body["ref_images"] = [pictures.url(src)]
            try:
                data = self._job(c, tool, body)
                break
            except EngineSaid as e:
                if re.search(r"memory|alloc|oom", str(e), re.I) and smaller < 2:
                    w, h = max(256, int(w * .72) // 64 * 64), max(256, int(h * .72) // 64 * 64)
                    c.tell("not enough memory: smaller")
                    continue
                raise Again(f"The picture couldn't be made. ({str(e)[:160]})") from None
        about = pictures.look(data)
        if not about["w"]:
            raise Again("The picture engine gave no usable picture.")
        c.point("before")
        _save(c, i, data)
        return self._done(i)

    @staticmethod
    def _job(c: Ctx, tool: Any, body: dict) -> bytes:
        job = json.loads(_ask(c, tool, "/sdcpp/v1/img_gen", body, 60))
        try:
            return MakePicture._wait(c, tool, job)
        except StepError:
            if c.stopped():                                    # the engine stops working on it too
                try:
                    config.local_open(urllib.request.Request(f"{tool.url}/sdcpp/v1/jobs/{job['id']}/cancel", b"", tool.headers), timeout=5).close()
                except (OSError, ValueError):
                    pass
            raise

    @staticmethod
    def _wait(c: Ctx, tool: Any, job: dict) -> bytes:
        quiet = 0
        while True:
            time.sleep(.4)
            if c.stopped():
                raise StepError("Stopped.")
            try:
                s = json.loads(_ask(c, tool, f"/sdcpp/v1/jobs/{job['id']}", None, 30))
                quiet = 0
            except Again:
                quiet += 1
                if quiet > 5:
                    raise
                continue
            p = s.get("progress") or {}
            if p.get("unit") == "steps" and p.get("total"):
                c.tell(f"step {p.get('completed') or 0} of {p['total']}")
            if s.get("status") == "completed":
                try:
                    return base64.b64decode(s["result"]["images"][0]["b64_json"])
                except (KeyError, IndexError, TypeError, ValueError):
                    raise Again("The picture engine gave no picture.") from None
            if s.get("status") in ("failed", "cancelled"):
                e = s.get("error")
                raise EngineSaid(str(e.get("message") if isinstance(e, dict) else e or "it was stopped"))

    def _done(self, i) -> Done:
        p = Path(i["file"])
        try:
            data = p.read_bytes()
        except OSError:
            data = b""
        about = pictures.look(data)
        ok = bool(about["w"]) and data[-8:-4] == b"IEND" and not blank(data)
        return Done({"file": str(p), "name": p.name, "_show": {"picture": str(p)}},
                    said=[Said(ok, f"The picture is there, {about['w']} \u00d7 {about['h']}" if ok else "The picture is blank: try another description" if about["w"] else "The picture isn't complete", "" if ok else "file")])

    def recover(self, c, i):
        _gone(_part(Path(i["file"])))
        return self._done(i) if Path(i["file"]).exists() else None


for _k in (Speak, MakePicture):
    KINDS[_k.id] = _k()
