"""Tlav's list of what the engine runs belongs to the engine build it ships."""
from tlav import runtime, support


def test_the_list_matches_the_pinned_engine():
    # after changing PINNED_TAG: python scripts/engine_support.py
    assert support.data()["tag"] == runtime.PINNED_TAG


def test_it_knows_the_common_models():
    for arch in ("llama", "qwen3", "gemma3", "kokoro", "qwen3tts"):
        assert support.runs_arch(arch), arch
    assert not support.runs_arch("not-a-real-architecture")


def test_only_some_voices_read_at_another_speed():
    assert support.speed("kokoro") and not support.speed("qwen3tts_gen")
    assert support.sound_kind("kokoro") == "voice" and support.sound_kind("yue2_gen") == "music"
    assert support.sound_kind("moshi_gen") is None and support.sound_kind("made-up") is None
