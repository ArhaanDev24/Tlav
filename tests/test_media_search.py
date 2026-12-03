"""Tlav reads the real file lists on Hugging Face to take the best version of a model for this
computer: the newest release, and each part as little compressed as the memory allows."""
import dataclasses

from tlav import config, engines, hardware, media, planner

GB = 1024 ** 3
ACE_FILES = {
    "Qwen3-Embedding-0.6B-Q8_0.gguf": 0.73 * GB, "Qwen3-Embedding-0.6B-BF16.gguf": 1.12 * GB,
    "acestep-5Hz-lm-4B-BF16.gguf": 7.8 * GB, "acestep-5Hz-lm-4B-Q8_0.gguf": 4.15 * GB,
    "acestep-5Hz-lm-4B-Q6_K.gguf": 3.2 * GB, "acestep-5Hz-lm-4B-Q5_K_M.gguf": 2.82 * GB,
    "acestep-5Hz-lm-1.7B-Q8_0.gguf": 1.84 * GB,
    "acestep-v15-xl-turbo-Q8_0.gguf": 4.94 * GB, "acestep-v15-xl-turbo-Q6_K.gguf": 3.82 * GB,
    "acestep-v15-xl-turbo-Q4_K_M.gguf": 2.78 * GB, "acestep-v15-turbo-Q8_0.gguf": 2.37 * GB,
    "acestep-v15-xl-turbo-shift1-Q8_0.gguf": 4.94 * GB,      # a variant: never mixed up with the main one
    "vae-BF16.gguf": 0.31 * GB, "README.md": 1000,
}


def _hw(ram, vram=0):
    hw = hardware.simulated(ram, cores=8, simd="avx2", gpu="cuda" if vram else None, vram_gb=vram)
    return dataclasses.replace(hw, gpu_offload=bool(vram))


def _fresh(tmp_path, monkeypatch):
    monkeypatch.setenv("TLAV_HOME", str(tmp_path))


def test_a_big_computer_gets_the_least_compressed_files(tmp_path, monkeypatch):
    _fresh(tmp_path, monkeypatch)
    m = media.by_id("ace-step-xl")
    got = media.resolve(m, _hw(64, 24), 48, lister=lambda repo: ACE_FILES, search=lambda a, w: [])
    names = sorted(f.path for f in got.files)
    assert "acestep-5Hz-lm-4B-Q8_0.gguf" in names and "acestep-v15-xl-turbo-Q8_0.gguf" in names
    assert not any("shift1" in n for n in names)


def test_less_memory_means_more_compression_and_too_little_means_no(tmp_path, monkeypatch):
    _fresh(tmp_path, monkeypatch)
    m = media.by_id("ace-step-xl")
    got = media.resolve(m, _hw(16), 7.0, lister=lambda repo: ACE_FILES, search=lambda a, w: [])
    assert got and got.ram_gb <= 7.25
    assert any(media.quant_of(f.path) in ("Q6_K", "Q5_K_M", "Q4_K_M") for f in got.files)
    assert media.resolve(m, _hw(8), 3.0, lister=lambda repo: ACE_FILES, search=lambda a, w: []) is None


def test_a_small_graphics_card_gets_parts_that_fit_it(tmp_path, monkeypatch):
    _fresh(tmp_path, monkeypatch)
    m = media.by_id("ace-step-xl")
    got = media.resolve(m, _hw(64, 6), 48, lister=lambda repo: ACE_FILES, search=lambda a, w: [])
    assert max(f.mb for f in got.files) / 1024 + m.card_work_gb <= 6 * 0.85     # the part and its working memory
    # a card too small for even the smallest parts: it runs on the processor, so nothing is squeezed for it
    got = media.resolve(m, _hw(64, 4), 48, lister=lambda repo: ACE_FILES, search=lambda a, w: [])
    assert not media.on_card(m, _hw(64, 4)) and "acestep-v15-xl-turbo-Q8_0.gguf" in [f.path for f in got.files]


def test_a_newer_release_on_hugging_face_is_used(tmp_path, monkeypatch):
    _fresh(tmp_path, monkeypatch)
    m = media.by_id("ace-step-xl")
    newer = {k.replace("v15", "v16"): v for k, v in ACE_FILES.items()}
    lists = {"Serveurperso/ACE-Step-1.6-GGUF": newer, "Serveurperso/ACE-Step-1.5-GGUF": ACE_FILES}
    search = lambda author, words: ["Serveurperso/ACE-Step-1.5-GGUF", "Serveurperso/ACE-Step-1.6-GGUF",
                                    "Serveurperso/ACE-Step-1.4-GGUF", "Serveurperso/ACE-Step-1.6-LoRA"]
    got = media.resolve(m, _hw(32, 12), 24, lister=lists.__getitem__, search=search)
    assert got.files[0].repo == "Serveurperso/ACE-Step-1.6-GGUF"
    assert any("v16-xl-turbo" in f.path for f in got.files)
    # a release named differently inside (parts Tlav can't place) is passed over for the tested one
    lists["Serveurperso/ACE-Step-1.6-GGUF"] = {"something-else.gguf": GB}
    config.save_state(media_found={})
    got = media.resolve(m, _hw(32, 12), 24, lister=lists.__getitem__, search=search)
    assert got.files[0].repo == "Serveurperso/ACE-Step-1.5-GGUF"


def test_offline_it_keeps_the_tested_files(tmp_path, monkeypatch):
    _fresh(tmp_path, monkeypatch)
    m = media.by_id("ace-step-xl")

    def offline(*a):
        raise OSError("no internet")
    assert media.resolve(m, _hw(32), 24, lister=offline, search=offline) is m


def test_the_choice_is_kept_and_old_files_are_removed(tmp_path, monkeypatch):
    _fresh(tmp_path, monkeypatch)
    m = media.resolve(media.by_id("ace-step-xl"), _hw(16), 7.0, lister=lambda repo: ACE_FILES,
                      search=lambda a, w: [])
    media.remember_choice(m)
    again = media.by_id("ace-step-xl")
    assert [f.path for f in again.files] == [f.path for f in m.files] and again.ram_gb == m.ram_gb
    m.folder().mkdir(parents=True)
    stale = m.folder() / "acestep-5Hz-lm-4B-Q8_0.gguf"
    stale.write_bytes(b"x")
    for f in m.files:
        m.local(f).write_bytes(b"GGUF")
    media.download(m)
    assert not stale.exists() and all(m.local(f).exists() for f in m.files)


def test_music_ranking_follows_the_graphics_card():
    def top(hw):
        return media.ranked("music", hw, planner.system_ram_budget_gb(hw))[0].id
    assert top(_hw(32, 12)) == "minimax-music3"           # the best one, minutes on a card that holds it
    assert top(_hw(32, 8)) == "ace-step-xl"               # 8 GB can't hold MiniMax's working memory: it would crash
    assert top(_hw(16)) == "ace-step-xl"                  # MiniMax would take most of an hour on a processor


def test_a_strong_pc_gets_the_biggest_video_model_first():
    hw = _hw(32, 8)
    assert media.ranked("video", hw, planner.system_ram_budget_gb(hw))[0].id == "ltx23"   # 22B, with sound
    weak = _hw(16)
    assert media.ranked("video", weak, planner.system_ram_budget_gb(weak))[0].id not in ("ltx23", "wan22-t2v-a14b")


def test_music_engines_are_started_with_their_model_folder(tmp_path, monkeypatch):
    _fresh(tmp_path, monkeypatch)
    m = media.by_id("minimax-music3")
    args = media.engine_args(m, _hw(32, 12), tmp_path, "127.0.0.1", 8080)
    assert args[:2] == ["--models", str(m.folder())] and "--device" not in args
    assert int(args[args.index("--max-seq") + 1]) >= 180 * 25 + 400       # its cache holds a 3-minute song, no more
    args = media.engine_args(m, _hw(32, 8), tmp_path, "127.0.0.1", 8080)
    assert args[args.index("--device") + 1] == "CPU"                       # too big for an 8 GB card
    config.save_state(studio_processor=["minimax-music3"])
    args = media.engine_args(m, _hw(32, 12), tmp_path, "127.0.0.1", 8080)
    assert args[args.index("--device") + 1] == "CPU"


def test_every_computer_type_has_a_ready_made_music_engine():
    def hw(os_name, arch):
        return dataclasses.replace(_hw(16), os_name=os_name, arch=arch)
    assert engines.asset(hw("Windows", "x86_64")).endswith("windows-x64.zip")
    assert engines.asset(hw("Linux", "x86_64")).endswith("linux-x64.tar.gz")
    assert engines.asset(hw("macOS", "arm64")).endswith("macos-arm64.tar.gz")
    assert engines.asset(hw("macOS", "x86_64")).endswith("macos-x64.tar.gz")
    assert engines.asset(hw("Linux", "aarch64")) is None       # builds it here


def test_stop_ends_a_music_engine_too(tmp_path, monkeypatch):
    import os, shutil, subprocess, time
    import pytest
    from tlav import server
    if os.name == "nt" or not os.path.exists("/bin/sh"):
        pytest.skip("needs a Unix shell")
    _fresh(tmp_path, monkeypatch)
    exe = tmp_path / "runtime" / "music" / "bin" / "ace-server"
    exe.parent.mkdir(parents=True)
    shutil.copy(os.path.realpath("/bin/sh"), exe)     # a shell works under any name (multi-call `sleep`s don't)
    def started(q):
        for _ in range(100):                       # until the program has really replaced the fork
            if server.is_engine(q.pid) and q.pid in server._strays():
                return True
            time.sleep(0.1)
        return False

    p = subprocess.Popen([str(exe), "-c", "while :; do sleep 1; done"])
    p2 = None
    try:
        assert started(p)
        config.save_state(server_pid=p.pid)
        assert server.stop() and p.wait(timeout=10) is not None
        p2 = subprocess.Popen([str(exe), "-c", "while :; do sleep 1; done"])          # one Tlav lost track of
        assert started(p2)
        assert server.stop() and p2.wait(timeout=10) is not None
    finally:
        for q in (p, p2):
            if q and q.poll() is None:
                q.kill()


def test_the_music_engines_are_taught_to_serve_tlavs_page(tmp_path):
    import pytest
    tools = tmp_path / "tools"
    tools.mkdir()
    server = tools / "ace-server.cpp"
    server.write_text("int main() {\n" + engines._ANCHOR + " (built by tools/webui/).\n    if (x) {}\n}\n")
    engines.patch(tmp_path)
    once = server.read_text()
    assert 'std::getenv("TLAV_PAGE")' in once and once.index("TLAV_PAGE") < once.index(engines._ANCHOR)
    engines.patch(tmp_path)
    assert server.read_text() == once                        # twice is the same as once
    server.write_text("int main() {}\n")                       # the engine's code moved on: say so, don't guess
    with pytest.raises(RuntimeError, match="code changed"):
        engines.patch(tmp_path)
    assert engines.PAGE_ENV == "TLAV_PAGE" and "music-engines-2" in engines.RELEASE and engines.VERSION.startswith("music-engines-2")


def test_the_song_page_only_sends_settings_the_engines_read():
    import re
    from pathlib import Path
    page = (Path(__file__).resolve().parent.parent / "tlav" / "web" / "studio.html").read_text(encoding="utf-8")
    block = page[page.index("const SONG_SETTINGS"):page.index("function songUI")]
    sent = set(re.findall(r'"(\w+)"', " ".join(re.findall(r"send: \[([^\]]*)\]", block))))
    # the fields acestep.cpp's and minimaxmusic.cpp's request parsers read (src/request.cpp at the pinned commits)
    ace = {"bpm", "keyscale", "timesignature", "vocal_language", "lm_negative_prompt", "use_cot_caption", "lm_temperature",
           "lm_cfg_scale", "inference_steps", "seed", "lm_seed", "output_format", "mp3_bitrate", "peak_clip"}
    mm = {"steps", "seed", "lm_seed", "lm_cfg", "lm_top_k", "dit_cfg", "peak_clip", "output_format", "mp3_bitrate"}
    assert sent and sent <= ace | mm, sent - (ace | mm)
    assert "lm_batch_size" not in sent          # versions are made in turn: the engines hold one at a time
    assert block.count("help:") == block.count("label:")         # every setting says what it does


def test_an_updated_tlav_fetches_its_newer_music_engine_by_itself(tmp_path, monkeypatch):
    from unittest import mock
    from tlav import cli, server, web
    _fresh(tmp_path, monkeypatch)
    m = media.by_id("ace-step")
    m.folder().mkdir(parents=True)
    got = []
    with mock.patch.object(media.MediaModel, "present", return_value=True), \
            mock.patch.object(server, "stop"), mock.patch.object(web, "prepare_studio", return_value=tmp_path / "index.html"), \
            mock.patch.object(engines, "find", side_effect=[None, "/x/ace-server"]), \
            mock.patch.object(engines, "install", side_effect=lambda hw: got.append("installed")), \
            mock.patch.object(server, "start", side_effect=lambda args, **kw: got.append(kw["exe"])), \
            mock.patch.object(config, "load_state", return_value={"server_url": "http://127.0.0.1:8080"}), \
            mock.patch.object(config, "save_state"):
        cli._start_studio(m, hw=_hw(16))
    assert got == ["installed", "/x/ace-server"]


def test_after_the_card_ran_out_of_memory_mid_song_music_moves_to_the_processor(tmp_path, monkeypatch):
    from tlav import cli
    _fresh(tmp_path, monkeypatch)
    m, said = media.by_id("ace-step-xl"), []
    config.save_state(studio_running=m.id)
    (tmp_path / "server.log").write_text("[LM-KV] FATAL: failed to allocate KV cache\n")
    cli._after_music_crash(m, _hw(32, 8), said.append)
    assert config.load_state()["studio_processor"] == [m.id] and "ran out of memory" in said[0]
    said.clear()
    cli._after_music_crash(media.by_id("minimax-music3"), _hw(32, 8), said.append)
    assert "needs a graphics card with about 10 GB" in said[0] and "ACE-Step 1.5 XL" in said[0]
