"""Speech and music models found on Hugging Face: only what the engine runs, with what it can do."""
import json
from types import SimpleNamespace

import pytest

from tlav import config, gguf, hub, media, media_find

MB = 1024 ** 2

# a small Hugging Face: repo -> files (sizes), and file -> header
REPOS = {
    "ggml-org/Soprano-1.1-80M-GGUF": {"Soprano-1.1-80M-F16.gguf": 160 * MB, "Soprano-1.1-80M-Q8_0.gguf": 90 * MB,
                                      "mmproj-Soprano-1.1-80M-F16.gguf": 40 * MB},
    "ggml-org/chatterbox-GGUF": {"chatterbox-Q8_0.gguf": 600 * MB, "mmproj-chatterbox-F16.gguf": 500 * MB},
    "ggml-org/LFM2-Audio-1.5B-GGUF": {"LFM2-Audio-1.5B-Q8_0.gguf": 1200 * MB, "mmproj-LFM2-Audio-1.5B-F16.gguf": 300 * MB},
    "ggml-org/Voxtral-Mini-4B-Realtime-GGUF": {"Voxtral-Q4_K_M.gguf": 3000 * MB, "mmproj-Voxtral-Q8_0.gguf": 600 * MB},
    "audio-cpp/audio.cpp-gguf": {"talker-Q8_0.gguf": 900 * MB},                    # another engine's files: no mmproj
    "x/NewArch-TTS-GGUF": {"newarch-Q8_0.gguf": 500 * MB, "mmproj-newarch-F16.gguf": 100 * MB},
    "x/Other-Music-GGUF": {"music-Q8_0.gguf": 900 * MB, "mmproj-music-F16.gguf": 900 * MB},
}
HEADERS = {
    "mmproj-Soprano-1.1-80M-F16.gguf": {"clip.has_gen_audio_encoder": True, "clip.gen.audio.projector_type": "soprano"},
    "Soprano-1.1-80M-Q8_0.gguf": ("qwen3", 0.08e9, {}),
    "mmproj-chatterbox-F16.gguf": {"clip.gen.audio.projector_type": "chatterbox", "clip.has_audio_encoder": True},
    "chatterbox-Q8_0.gguf": ("llama", 0.5e9, {}),
    "mmproj-LFM2-Audio-1.5B-F16.gguf": {"clip.has_audio_encoder": True, "clip.projector_type": "lfm2a"},
    "LFM2-Audio-1.5B-Q8_0.gguf": ("lfm2", 1.2e9, {"tokenizer.chat_template": "{{ messages }}"}),
    "mmproj-Voxtral-Q8_0.gguf": {"clip.has_audio_encoder": True, "clip.audio.projector_type": "voxtral_rt"},
    "Voxtral-Q4_K_M.gguf": ("llama", 3.4e9, {"tokenizer.chat_template": "x"}),
    "mmproj-newarch-F16.gguf": {"clip.gen.audio.projector_type": "brand-new-tts"},
    "newarch-Q8_0.gguf": ("brand-new", 0.5e9, {}),
    "mmproj-music-F16.gguf": {"clip.gen.audio.projector_type": "minimax_music3_gen"},
    "music-Q8_0.gguf": ("qwen3", 8e9, {}),
}


def repo(rid, downloads=1000):
    return {"id": rid, "downloads": downloads, "tags": ["gguf", "en"]}


@pytest.fixture
def hf(tmp_path, monkeypatch):
    monkeypatch.setenv("TLAV_HOME", str(tmp_path))
    monkeypatch.setattr(hub, "list_sizes", lambda rid: REPOS[rid])

    def read(rid, fn):
        h = HEADERS[fn]
        if isinstance(h, dict):
            return SimpleNamespace(metadata=h, arch="clip", n_params=1)
        arch, n, meta = h
        return SimpleNamespace(metadata=meta, arch=arch, n_params=n)
    monkeypatch.setattr(gguf, "read_remote", read)
    return lambda url: [repo(r) for r in REPOS]


def test_only_what_the_engine_runs_is_offered(hf):
    found = {m["name"]: m for m in media_find.update(lister=hf)}
    assert set(found) == {"Soprano-1.1-80M", "chatterbox", "LFM2-Audio-1.5B"}
    # left out: another engine's files, an unknown architecture, a live-only transcriber, an untested music type


def test_what_a_model_can_do_comes_from_its_files(hf):
    found = {m["name"]: m for m in media_find.update(lister=hf)}
    assert found["Soprano-1.1-80M"]["kind"] == "voice" and not found["Soprano-1.1-80M"]["clone"]
    assert found["chatterbox"]["clone"]                                    # a voice encoder: copies a voice
    assert found["LFM2-Audio-1.5B"]["kind"] == "listen"
    s = found["Soprano-1.1-80M"]
    assert s["files"][0][2] == "Soprano-1.1-80M-Q8_0.gguf"                 # tested with the Q8_0
    assert media_find.re.fullmatch(s["files"][0][4], "Soprano-1.1-80M-F16.gguf")   # any compression can be chosen


def test_found_models_join_the_tested_ones(hf):
    media_find.update(lister=hf)
    ids = [m.id for m in media.all_models()]
    assert "kokoro" in ids and "hf-ggml-org-soprano-1.1-80m-gguf" in ids
    m = media.by_id("hf-ggml-org-soprano-1.1-80m-gguf")
    assert m.estimated and m.kind == "voice"
    hw = SimpleNamespace(physical_cores=4, simd="avx2", gpu=None, uses_gpu=False)
    info = media.page_info(m, hw)
    assert info["defaults"]["speed"] is False and info["defaults"]["clone"] is False


def test_offline_keeps_the_tested_models(tmp_path, monkeypatch):
    monkeypatch.setenv("TLAV_HOME", str(tmp_path))

    def down(url):
        raise OSError("offline")
    with pytest.raises(ConnectionError):
        media_find.update(lister=down)
    media_find.refresh_if_stale()                       # never fails what called it
    assert {m.id for m in media.all_models()} >= {"kokoro", "qwen3-tts", "qwen3-asr-0.6b"}


def test_an_old_or_damaged_list_is_ignored(tmp_path, monkeypatch):
    monkeypatch.setenv("TLAV_HOME", str(tmp_path))
    (config.home() / "media_models.json").write_text("{not json")
    assert media_find.found() == []
    (config.home() / "media_models.json").write_text(json.dumps({"version": 0, "models": [{"id": "x"}]}))
    assert media_find.found() == [] and media_find.age_days() is None


def test_pictures_can_come_from_any_publisher_of_the_original(tmp_path, monkeypatch):
    monkeypatch.setenv("TLAV_HOME", str(tmp_path))
    m = media.by_id("z-image-turbo")
    assert m.base == "Tongyi-MAI/Z-Image-Turbo"
    for name in ("z_image_turbo-Q4_K.gguf", "z-image-turbo-Q4_K_M.gguf", "Z-Image-Turbo-Q8_0.gguf"):
        assert media_find.re.fullmatch(m.files[0].pattern, name), name
    assert not media_find.re.fullmatch(m.files[0].pattern, "qwen3-4b-z-image-turbo-abliterated-Q4_K_M.gguf")
    # the tested repo is gone: another publisher's files serve
    files = {"z-image-turbo-Q4_K_M.gguf": 4 * 1024 ** 3}
    other = {**{f.repo: {f.path: f.mb * MB} for f in m.files}, "unsloth/Z-Image-Turbo-GGUF": files}
    other.pop("leejet/Z-Image-Turbo-GGUF")

    def lister(repo):
        if repo not in other:
            raise LookupError(repo)
        return other[repo]
    monkeypatch.setattr(media, "_search_base", lambda base: ["unsloth/Z-Image-Turbo-GGUF"])
    hw = SimpleNamespace(uses_gpu=False, gpu=None, gpu_vram_gb=0)
    got = media._resolve_in(m, "unsloth/Z-Image-Turbo-GGUF", hw, 20, lister)
    assert got.files[0].repo == "unsloth/Z-Image-Turbo-GGUF" and got.files[0].path == "z-image-turbo-Q4_K_M.gguf"
    assert "unsloth/Z-Image-Turbo-GGUF" in media.publishers(m)
