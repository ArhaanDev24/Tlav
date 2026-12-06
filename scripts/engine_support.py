"""Write tlav/data/engine_support.json: what the pinned llama.cpp build can run.

Tlav finds models on Hugging Face and offers only those this engine really runs, so it needs to
know, for the exact build it ships (runtime.PINNED_TAG):
  - llm_archs:   the model architectures (`general.architecture` of a GGUF file)
  - projectors:  the projector types of the mmproj files (pictures, hearing, speech, music)
  - speed:       the speech projectors that accept a reading speed (others refuse it with a 400)
  - music:       the projectors that make music rather than speech
  - not_voice:   projectors that make sound but aren't a reading voice (live conversation)
  - not_listen:  hearing projectors for live transcription only (no chat to write a recording down)

Run it after changing PINNED_TAG:  python scripts/engine_support.py
(tests/test_engine_support.py fails until the file matches the pinned build.)
"""
import json
import re
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tlav import runtime  # noqa: E402

RAW = "https://raw.githubusercontent.com/ggml-org/llama.cpp/{tag}/{path}"


def get(tag: str, path: str) -> str:
    with urllib.request.urlopen(RAW.format(tag=tag, path=path), timeout=60) as r:
        return r.read().decode("utf-8")


def pairs(text: str, table: str) -> list:
    body = text.split(table, 1)[1].split("};", 1)[0]
    return re.findall(r'\{\s*\w+\s*,\s*"([^"]+)"\s*\}', body)


def build(tag: str) -> dict:
    archs = [a for a in pairs(get(tag, "src/llama-arch.cpp"), "LLM_ARCH_NAMES") if a not in ("clip", "(unknown)")]
    projectors = pairs(get(tag, "tools/mtmd/mtmd-impl.h"), "PROJECTOR_TYPE_NAMES")
    gen = get(tag, "tools/mtmd/mtmd-helper-gen.cpp")
    speed = []
    for cls, body in re.findall(r"class (\w+)_gen_audio_pipeline : public \w+ \{(.*?)\n\};", gen, re.S):
        if re.search(r"bool supports_(speed|delivery)\(\) const override \{ return true; \}", body):
            speed.append(cls if cls in projectors else cls + "_gen")
    assert speed and all(s in projectors for s in speed), speed
    music = [p for p in ("yue2_gen", "minimax_music3_gen") if p in projectors]
    return {"tag": tag, "llm_archs": sorted(set(archs)), "projectors": sorted(set(projectors)),
            "speed": sorted(speed), "music": music, "not_voice": [p for p in ("moshi_gen",) if p in projectors],
            # live-only: llama-server writes recordings down through a chat, and these have none
            "not_listen": [p for p in ("voxtral_rt",) if p in projectors]}


if __name__ == "__main__":
    data = build(runtime.PINNED_TAG)
    out = ROOT / "tlav" / "data" / "engine_support.json"
    out.write_text(json.dumps(data, indent=1) + "\n")
    print(f"{out}: {len(data['llm_archs'])} architectures, {len(data['projectors'])} projectors, speed: {data['speed']}")
