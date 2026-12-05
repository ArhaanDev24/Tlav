"""The voice Create page offers Speed only for models whose engine can change the pace.

llama.cpp refuses `speed` for Qwen3-TTS ("invalid TTS input"), so the slider must not be there."""
from pathlib import Path

from tlav import media
from tlav.hardware import Hardware

STUDIO = (Path(__file__).resolve().parent.parent / "tlav" / "web" / "studio.html").read_text(encoding="utf-8")


def by_id(i):
    return next(m for m in media.CATALOG if m.id == i)


def test_only_kokoro_reads_at_another_speed():
    assert by_id("kokoro").defaults.get("speed") is True
    assert not by_id("qwen3-tts").defaults.get("speed")


def test_the_page_gets_told():
    hw = Hardware(os_name="Linux", os_version="x", arch="x86_64", cpu_model="x", physical_cores=4, logical_cores=8)
    assert media.page_info(by_id("kokoro"), hw)["defaults"]["speed"] is True
    assert "speed" not in media.page_info(by_id("qwen3-tts"), hw)["defaults"]


def test_speed_is_not_an_engine_argument(tmp_path):
    hw = Hardware(os_name="Linux", os_version="x", arch="x86_64", cpu_model="x", physical_cores=4, logical_cores=8)
    args = media.engine_args(by_id("kokoro"), hw, tmp_path / "index.html", "127.0.0.1", 8080)
    assert "--speed" not in args and "True" not in args


def test_the_page_hides_speed_and_recovers_when_refused():
    assert "D.speed ? opt(\"Speed\"" in STUDIO
    assert "async function speak(body)" in STUDIO and "delete body.speed" in STUDIO
