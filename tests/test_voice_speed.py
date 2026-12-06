"""The voice Create page offers Speed only for models whose engine can change the pace.

llama.cpp refuses `speed` for Qwen3-TTS ("invalid TTS input"), so the slider must not be there."""
from pathlib import Path

from tlav import media
from tlav.hardware import Hardware

STUDIO = (Path(__file__).resolve().parent.parent / "tlav" / "web" / "studio.html").read_text(encoding="utf-8")


def by_id(i):
    return next(m for m in media.CATALOG if m.id == i)


HW = Hardware(os_name="Linux", os_version="x", arch="x86_64", cpu_model="x", physical_cores=4, logical_cores=8)


def test_the_page_is_told_what_the_engine_allows():
    k, q = media.page_info(by_id("kokoro"), HW)["defaults"], media.page_info(by_id("qwen3-tts"), HW)["defaults"]
    assert k["speed"] is True and q["speed"] is False          # llama.cpp refuses a speed for Qwen3-TTS
    assert k["clone"] is False and q["clone"] is True          # Kokoro has no voice encoder: no recording to copy


def test_the_voice_to_copy_is_offered_only_when_it_works():
    assert 'voice: D.clone ? "audio/*" : ""' in STUDIO


def test_speed_is_not_an_engine_argument(tmp_path):
    hw = Hardware(os_name="Linux", os_version="x", arch="x86_64", cpu_model="x", physical_cores=4, logical_cores=8)
    args = media.engine_args(by_id("kokoro"), hw, tmp_path / "index.html", "127.0.0.1", 8080)
    assert "--speed" not in args and "True" not in args


def test_the_page_hides_speed_and_recovers_when_refused():
    assert "D.speed ? opt(\"Speed\"" in STUDIO
    assert "async function speak(body)" in STUDIO and "delete body.speed" in STUDIO
