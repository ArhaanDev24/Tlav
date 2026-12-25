"""Tlav's own web chat, served by llama-server (`--path`) from ~/.tlav/web.

The page lives in the package (tlav/web/index.html). Before each start Tlav
copies it next to a small tlav.json describing the model, so the browser chat
shows the same name, speed and old-computer status lines as the terminal.
"""

import json
import re
import shutil
from pathlib import Path
from typing import Optional

from . import __version__, config, season

PAGE = Path(__file__).parent / "web" / "index.html"


def prepare(info: Optional[dict] = None, host: Optional[str] = None) -> Optional[Path]:
    """Write ~/.tlav/web (page + tlav.json). Returns the folder, or None if the page is missing."""
    if not PAGE.exists():
        return None
    from .chat import VERBS, default_think
    out = config.home() / "web"
    out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(PAGE, out / "index.html")
    info = dict(info or {})
    data = {"model": info.get("model", ""), "quant": info.get("quant", ""), "ctx": int(info.get("ctx") or 4096),
            "est_tps": float(info.get("est_tps") or 0), "reasons": bool(info.get("reasons", False)),
            "where": info.get("where_long") or ("your computers" if info.get("where", "").endswith("computers")
                                                else "this computer"),
            "think_default": default_think(info), "verbs": VERBS + (season.VERBS if season.christmas() else []), "version": __version__,
            "health": bool(info.get("health")), "llib": not config.load_state().get("llib_hidden")}
    # the ones that come with Tlav; the person's own come from the helper, which asks who's there (this file is
    # read by anyone who reaches the chat)
    from . import skills
    data["skills"] = [s for s in skills.all_skills() if not s["own"]]
    if data["health"]:
        from .planner import HEALTH_NOTE
        data["health_note"] = HEALTH_NOTE
    try:
        from . import switcher
        data["switch"] = switcher.page_info(host)     # the model menu: where its helper listens
    except Exception:  # noqa: BLE001 - the chat works without it
        data["switch"] = None
    (out / "tlav.json").write_text(json.dumps(data, indent=1))
    return out


STUDIO = Path(__file__).parent / "web" / "studio.html"


def studio_switch() -> Optional[dict]:
    """The model menu on a picture/voice/music page: back to a chat model (this computer only)."""
    try:
        from . import switcher
        return switcher.page_info("127.0.0.1")
    except Exception:  # noqa: BLE001 - the page works without it
        return None


def prepare_studio(info: dict) -> Path:
    """Write ~/.tlav/studio/index.html: the page for pictures, videos, speech or music, with what it
    needs to know about the model built in (both engines serve this one file)."""
    out = config.home() / "studio"
    out.mkdir(parents=True, exist_ok=True)
    data = json.dumps(dict(info, version=__version__)).replace("</", "<\\/")   # safe inside <script>
    page = STUDIO.read_text(encoding="utf-8").replace("/*TLAV_INFO*/", data, 1)
    (out / "index.html").write_text(page, encoding="utf-8")
    return out / "index.html"


_CRASH = re.compile(r'(<script id="crash" type="application/json">)(.*?)(</script>)', re.S)


def note_crash(page: Path, note: Optional[dict]) -> bool:
    """Write why the engine stopped into the Studio page (the keeper does, before starting it again), so
    the page can tell a crash from running out of memory. False when the page has no place for it."""
    try:
        text = page.read_text(encoding="utf-8")
    except OSError:
        return False
    data = json.dumps(note).replace("</", "<\\/")
    new, n = _CRASH.subn(lambda m: m.group(1) + data + m.group(3), text, count=1)
    if not n:
        return False
    page.write_text(new, encoding="utf-8")
    return True
