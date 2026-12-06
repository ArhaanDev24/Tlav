"""What the pinned AI engine can run (tlav/data/engine_support.json, made by scripts/engine_support.py).

Models are found on Hugging Face; only those whose architecture and projector this exact engine
build knows are offered, so nobody downloads a model that then refuses to start."""
import json
from functools import lru_cache
from pathlib import Path
from typing import Optional

PATH = Path(__file__).parent / "data" / "engine_support.json"


@lru_cache(maxsize=1)
def data() -> dict:
    try:
        return json.loads(PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def runs_arch(arch: Optional[str]) -> bool:
    """A GGUF model of this `general.architecture` loads in the engine (unknown list: assume yes)."""
    archs = data().get("llm_archs")
    return True if not archs else (arch or "").lower() in archs


def knows_projector(p: Optional[str]) -> bool:
    return bool(p) and p in data().get("projectors", [])


def speed(projector: Optional[str]) -> bool:
    """This speech model can read faster or slower (llama.cpp refuses `speed` for the others)."""
    return (projector or "") in data().get("speed", [])


def sound_kind(gen_projector: Optional[str]) -> Optional[str]:
    """"music", "voice", or None for a sound projector Tlav has no page for (or the engine doesn't know)."""
    if not knows_projector(gen_projector) or gen_projector in data().get("not_voice", []):
        return None
    return "music" if gen_projector in data().get("music", []) else "voice"


def listens(projector: Optional[str]) -> bool:
    """A hearing projector the engine can write a recording down with."""
    return knows_projector(projector) and projector not in data().get("not_listen", [])
