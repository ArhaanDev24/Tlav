"""Models that make pictures, videos, speech and music: picking, files, engine command lines, page."""
import pytest
import dataclasses
import json
import re
from pathlib import Path

from tlav import hardware, media, web


def _hw(ram=16, cores=4, simd="avx512f", gpu="none", os_name="Linux", **kw):
    hw = hardware.simulated(ram, cores=cores, simd=simd, gpu=gpu, os_name=os_name,
                            vram_gb=kw.pop("gpu_vram_gb", 0.0))
    return dataclasses.replace(hw, **kw)


def test_every_kind_has_models_with_real_files():
    for kind in media.KINDS:
        models = [m for m in media.CATALOG if m.kind == kind]
        assert models, kind
        for m in models:
            assert m.files and all(f.repo and f.path and f.mb > 0 for f in m.files)
            assert m.engine in ("sd", "llama", "ace", "mm") and 0 < m.quality <= 100 and m.ram_gb > 0
            for f in m.files:          # the tested file is one of the files its pattern accepts
                assert not f.pattern or re.fullmatch(f.pattern, f.path), f.path
            assert not m.min_ram_gb or m.min_ram_gb <= m.ram_gb
            roles = [f.role for f in m.files]
            assert len(set(Path(f.path).name for f in m.files)) == len(m.files)    # no two files collide locally
            if m.engine == "llama":
                assert roles.count("model") == 1 and "mmproj" in roles
    assert len({m.id for m in media.CATALOG}) == len(media.CATALOG)


def test_a_slow_computer_gets_the_quick_picture_model_and_a_fast_one_the_better_one():
    slow = _hw(cores=4)
    assert media.ranked("pictures", slow, 11.8)[0].id == "sd-turbo"         # FLUX takes ~10 min here
    card = _hw(cores=8, gpu="cuda", gpu_offload=True, gpu_vram_gb=12)
    assert card.uses_gpu
    assert media.ranked("pictures", card, 24)[0].id == "z-image-turbo"     # a graphics card: the best model
    assert media.ranked("pictures", slow, 2.0) == []                       # nothing fits in 2 GB
    assert media.too_small("pictures") == min(m.ram_gb for m in media.CATALOG if m.kind == "pictures")


def test_times_follow_the_processor():
    m = media.by_id("sd-turbo")
    assert media.estimate_seconds(m, _hw(cores=8)) < media.estimate_seconds(m, _hw(cores=4))
    assert media.estimate_seconds(m, _hw(simd="avx2")) > media.estimate_seconds(m, _hw(simd="avx512f"))
    assert media.estimate_seconds(m, _hw(gpu="metal")) < media.estimate_seconds(m, _hw())
    assert media.say_time(8) == "about 10 seconds" and media.say_time(600) == "about 10 minutes"
    assert media.say_time(1) == "a few seconds" and media.say_time(70) == "about a minute"
    assert media.say_time(9000) == "about 2.5 hours"


def test_the_engine_gets_the_right_files_and_decoder(tmp_path, monkeypatch):
    monkeypatch.setenv("TLAV_HOME", str(tmp_path))
    page = tmp_path / "studio" / "index.html"
    flux = media.by_id("flux2-klein-4b")
    cpu = media.engine_args(flux, _hw(), page, "127.0.0.1", 8080)
    assert cpu[:4] == ["--listen-ip", "127.0.0.1", "--listen-port", "8080"]
    assert "--diffusion-model" in cpu and "--llm" in cpu and "--tae" in cpu and "--vae" not in cpu
    assert cpu[cpu.index("--serve-html-path") + 1] == str(page)
    gpu = media.engine_args(flux, _hw(gpu="metal"), page, "127.0.0.1", 8080)
    assert "--vae" in gpu and "--tae" not in gpu                           # full decoder on a graphics chip
    voice = media.engine_args(media.by_id("kokoro"), _hw(), page, "127.0.0.1", 8081)
    assert voice[voice.index("--port") + 1] == "8081" and "--mmproj" in voice
    assert voice[voice.index("--path") + 1] == str(page.parent) and "--no-webui" not in voice   # the page is served
    assert voice[voice.index("--tts-voice") + 1] == "af_heart"
    music = media.engine_args(media.by_id("yue2-3b"), _hw(), page, "127.0.0.1", 8080)
    assert music[-2:] == ["-c", "24576"]


def test_the_ready_made_picture_engine_is_chosen_per_computer():
    names = ["sd-master-3d0df00-bin-win-cpu-x64.zip", "sd-master-3d0df00-bin-win-cuda12-x64.zip",
             "sd-master-3d0df00-bin-win-vulkan-x64.zip", "cudart-sd-bin-win-cu12-x64.zip",
             "sd-master-3d0df00-bin-Linux-Ubuntu-24.04-x86_64.zip",
             "sd-master-3d0df00-bin-Linux-Ubuntu-24.04-x86_64-vulkan.zip",
             "sd-master-3d0df00-bin-Linux-Ubuntu-24.04-x86_64-rocm-6.4.zip",
             "sd-master-3d0df00-bin-Darwin-macOS-15.7-arm64.zip"]
    win = _hw(os_name="Windows", arch="x86_64")
    assert media._sd_asset(names, win) == "sd-master-3d0df00-bin-win-cpu-x64.zip"
    lin = _hw(os_name="Linux", arch="x86_64")
    assert media._sd_asset(names, lin) == "sd-master-3d0df00-bin-Linux-Ubuntu-24.04-x86_64.zip"
    mac = _hw(os_name="macOS", arch="arm64", gpu="metal")
    assert media._sd_asset(names, mac) == "sd-master-3d0df00-bin-Darwin-macOS-15.7-arm64.zip"
    assert media._sd_asset(names, _hw(os_name="macOS", arch="x86_64")) is None      # Intel Mac: build it
    assert media._sd_asset(names, _hw(os_name="Linux", arch="aarch64")) is None


def test_files_are_downloaded_into_the_models_folder_even_from_subfolders(tmp_path, monkeypatch):
    from tlav import hub, runtime
    monkeypatch.setenv("TLAV_HOME", str(tmp_path))
    got = []

    def fake_hub(repo, path, dest_dir=None, quiet=False):
        dest = dest_dir / path
        assert dest.parent.exists()                                         # nested folders made first
        dest.write_bytes(b"x" * 10)
        got.append(path)
        return dest

    def fake_fetch(url, dest, what):
        dest.write_bytes(b"y")
        got.append(url)
    monkeypatch.setattr(hub, "download", fake_hub)
    monkeypatch.setattr(runtime, "_fetch", fake_fetch)
    m = media.by_id("wan21-1.3b")
    folder = media.download(m)
    assert m.present() and sorted(p.name for p in folder.iterdir()) == sorted(Path(f.path).name for f in m.files)
    assert any(u.startswith("https://raw.githubusercontent.com/") for u in got)
    assert not (folder / ".parts").exists()
    n = len(got)
    media.download(m)
    assert len(got) == n                                                    # already here: nothing fetched again


def test_the_page_knows_its_model_and_cannot_be_broken_by_a_name(tmp_path, monkeypatch):
    monkeypatch.setenv("TLAV_HOME", str(tmp_path))
    info = media.page_info(media.by_id("sd-turbo"), _hw())
    info["about"] = "evil </script><script>alert(1)</script>"
    page = web.prepare_studio(info).read_text(encoding="utf-8")
    assert "/*TLAV_INFO*/" not in page and "</script><script>alert" not in page
    raw = page.split('<script id="tlav" type="application/json">', 1)[1].split("</script>", 1)[0]
    data = json.loads(raw)
    assert data["kind"] == "pictures" and data["can_edit"] and data["estimate"].startswith("about")


def test_builds_use_no_more_parallel_jobs_than_free_memory_allows(monkeypatch):
    from tlav import runtime
    for free, cores, jobs in ((14.0, 4, 4), (3.2, 8, 2), (1.0, 8, 1), (40.0, 16, 16)):
        hw = dataclasses.replace(_hw(cores=cores), ram_available_gb=free, logical_cores=cores)
        monkeypatch.setattr(hardware, "detect", lambda hw=hw: hw)
        assert runtime.build_jobs(hw) == jobs


def test_windows_gets_the_engine_from_its_fixed_address_with_the_card_build_first():
    win_card = _hw(os_name="Windows", gpu="vulkan", gpu_offload=True, gpu_vram_gb=8)
    names = [n for n, _ in media._sd_candidates(win_card)]
    short = media.SD_TAG.rsplit("-", 1)[-1]
    # Tlav's own first (much faster on old processors), then the original ones, in case it doesn't start or is blocked
    assert names == ["tlav-picture-windows-x64-vulkan.zip", "tlav-picture-windows-x64.zip",
                     f"sd-master-{short}-bin-win-vulkan-x64.zip", f"sd-master-{short}-bin-win-cpu-x64.zip"]
    urls = [u for _, u in media._sd_candidates(_hw(os_name="Windows"))]
    assert urls == [f"{media.SD_RELEASE}/tlav-picture-windows-x64.zip",
                    f"https://github.com/{media.SD_REPO}/releases/download/{media.SD_TAG}/sd-master-{short}-bin-win-cpu-x64.zip"]


def test_no_ready_made_engine_and_no_compiler_explains_itself(tmp_path, monkeypatch):
    import pytest
    monkeypatch.setenv("TLAV_HOME", str(tmp_path))
    monkeypatch.setattr(media, "find_sd", lambda: None)
    monkeypatch.setattr(media, "_install_sd_prebuilt", lambda hw, why: why.append("GitHub answered 404") or None)
    monkeypatch.setattr(media, "_has_compiler", lambda: False)
    with pytest.raises(RuntimeError) as e:
        media.install_sd(_hw(os_name="Windows"))
    msg = str(e.value)
    assert "404" in msg and "compiler" in msg and "Traceback" not in msg


def test_cmake_is_installed_without_user_inside_tlavs_own_environment(monkeypatch):
    import subprocess
    import sys
    from tlav import runtime
    seen = []
    monkeypatch.setattr(runtime.shutil, "which", lambda name: None)
    monkeypatch.setattr(subprocess, "check_call", lambda cmd, **k: seen.append(cmd))
    monkeypatch.setattr(sys, "base_prefix", "/somewhere/else")              # we are in a venv
    runtime._ensure_cmake()
    assert "--user" not in seen[-1] and seen[-1][-1] == "cmake"
    monkeypatch.setattr(sys, "base_prefix", sys.prefix)                     # a plain Python
    runtime._ensure_cmake()
    assert "--user" in seen[-1]


def test_a_tight_graphics_card_keeps_weights_in_ram_until_needed(tmp_path, monkeypatch):
    monkeypatch.setenv("TLAV_HOME", str(tmp_path))
    page = tmp_path / "studio" / "index.html"
    z = media.by_id("z-image-turbo")
    small = media.engine_args(z, _hw(gpu="cuda", gpu_offload=True, gpu_vram_gb=6), page, "127.0.0.1", 8080)
    big = media.engine_args(z, _hw(gpu="cuda", gpu_offload=True, gpu_vram_gb=24), page, "127.0.0.1", 8080)
    assert "--offload-to-cpu" in small and "--offload-to-cpu" not in big


def test_video_offers_the_most_capable_model_each_computer_can_run():
    laptop = _hw(ram=16, cores=14, gpu="vulkan", os_name="Windows", gpu_offload=True, gpu_vram_gb=8.0)
    assert [m.id for m in media.ranked("video", laptop, 12.0)][:2] == ["wan22-ti2v-5b", "wan21-1.3b"]
    big = _hw(ram=32, cores=16, gpu="vulkan", os_name="Windows", gpu_offload=True, gpu_vram_gb=24.0)
    assert [m.id for m in media.ranked("video", big, 24.0)][:2] == ["ltx23", "wan22-t2v-a14b"]
    cpu = _hw(ram=16, cores=6, os_name="Windows")
    assert media.ranked("video", cpu, 12.0)[0].id == "wan21-1.3b"        # the big ones would take hours here


def test_video_sizes_suit_every_wan_model():
    for m in media.CATALOG:
        if m.kind == "video":
            assert m.defaults["width"] % 32 == 0 and m.defaults["height"] % 32 == 0, m.id   # Wan 2.2's decoder needs it
            step = m.defaults.get("frame_step", 4)
            assert (m.defaults["frames"] - 1) % step == 0, m.id
    a14b = media.engine_args(media.by_id("wan22-t2v-a14b"), _hw(gpu="vulkan", gpu_offload=True, gpu_vram_gb=24.0),
                             Path("/x/index.html"), "127.0.0.1", 8080)
    assert "--high-noise-diffusion-model" in a14b and "--diffusion-model" in a14b


def test_ltx_gets_its_sound_decoder_and_its_only_picture_decoder():
    m = media.by_id("ltx23")
    for hw in (_hw(), _hw(gpu="cuda", gpu_offload=True, gpu_vram_gb=8.0)):
        args = media.engine_args(m, hw, Path("/x/index.html"), "127.0.0.1", 8080)
        for flag in ("--diffusion-model", "--llm", "--embeddings-connectors", "--vae", "--audio-vae"):
            assert flag in args, flag


def test_deepseek_r1_is_in_the_running_for_reasoning():
    from tlav import catalog
    m = catalog.get("deepseek-r1-0528-qwen3-8b")
    assert "reasoning" in m.tags and m.repo.startswith("bartowski/")


def test_minimax_on_a_graphics_card_clamps_to_16_bit_range(tmp_path, monkeypatch):
    # cards that add up in 16 bits overflow in MiniMax's layers and the song turns to noise
    from tlav import config
    monkeypatch.setattr(config, "load_state", lambda: {})
    m = media.by_id("minimax-music3")
    card = media.engine_args(m, _hw(32, gpu="vulkan", gpu_offload=True, gpu_vram_gb=24.0), tmp_path, "127.0.0.1", 8080)
    assert "--clamp-fp16" in card and "CPU" not in card
    cpu = media.engine_args(m, _hw(32), tmp_path, "127.0.0.1", 8080)
    assert "--clamp-fp16" not in cpu
    small = media.engine_args(m, _hw(32, gpu="vulkan", gpu_offload=True, gpu_vram_gb=4.0), tmp_path, "127.0.0.1", 8080)
    assert "CPU" in small and "--clamp-fp16" not in small      # too small a card: the processor, no clamp
    ace = media.engine_args(media.by_id("ace-step-xl"), _hw(32, gpu="vulkan", gpu_offload=True, gpu_vram_gb=24.0), tmp_path, "127.0.0.1", 8080)
    assert "--clamp-fp16" not in ace                            # ACE-Step's engine has no such switch


def test_no_computer_asks_github_for_the_picture_engines_list(monkeypatch):
    """People behind a shared address got "too many requests" and then waited for a long build."""
    monkeypatch.setattr(media.urllib.request, "urlopen", lambda *a, **k: pytest.fail("asked the API"))
    card = dict(gpu="vulkan", gpu_offload=True, gpu_vram_gb=8)
    lin = [n for n, _ in media._sd_candidates(_hw(os_name="Linux", arch="x86_64", **card))]
    # Tlav's own first (they start on older systems), the card's before the plain one
    assert lin[:2] == ["tlav-picture-linux-x64-vulkan.tar.gz", "tlav-picture-linux-x64.tar.gz"]
    assert lin[2].endswith("x86_64-vulkan.zip") and lin[3].endswith("x86_64.zip") and len(lin) == 4
    plain = [n for n, _ in media._sd_candidates(_hw(os_name="Linux", arch="x86_64"))]
    assert plain[0] == "tlav-picture-linux-x64.tar.gz" and not any("vulkan" in n for n in plain)
    assert "Darwin" in media._sd_candidates(_hw(os_name="macOS", arch="arm64", gpu="metal"))[0][0]
    # Intel Macs: Tlav's own, for their kind of processor, from macOS 10.12 on
    for version, simd, want in (((10, 13), "avx2", None), ((10, 12), "avx", "avx"), ((12, 7), "sse", "sse"), ((10, 11), "avx", "none")):
        monkeypatch.setattr(media.runtime, "mac_version", lambda v=version: v)
        mac = dataclasses.replace(_hw(os_name="macOS", arch="x86_64"), cpu_flags={"avx2": ["avx", "avx2", "fma", "f16c", "bmi2"], "avx": ["avx"], "sse": []}[simd])
        names = [n for n, _ in media._sd_candidates(mac)]
        assert names == ([] if want == "none" else [f"tlav-picture-macos-x64-{want or 'avx2'}.tar.gz"]), version


def test_tlavs_own_picture_engine_is_unpacked_and_the_next_one_tried_when_it_wont_start(monkeypatch, tmp_path):
    import os
    import tarfile
    if os.name == "nt":
        pytest.skip("links in a .tar.gz: Linux only, like the file")
    monkeypatch.setenv("TLAV_HOME", str(tmp_path / "home"))
    src = tmp_path / "src"
    src.mkdir()
    (src / "sd-server").write_text("#!/bin/sh\n")
    (src / "libsd.so.1").write_text("x")
    (src / "libsd.so").symlink_to("libsd.so.1")
    got = []

    def fetch(url, dest, what):
        got.append(url.rsplit("/", 1)[-1])
        with tarfile.open(dest, "w:gz") as t:
            for f in src.iterdir():
                t.add(f, f.name)
    monkeypatch.setattr(media.runtime, "_fetch", fetch)
    monkeypatch.setattr(media, "_runs", lambda exe: len(got) > 1)              # the card's build doesn't start here
    hw = _hw(os_name="Linux", arch="x86_64", gpu="vulkan", gpu_offload=True, gpu_vram_gb=8)
    why = []
    exe = media._install_sd_prebuilt(hw, why)
    assert got == ["tlav-picture-linux-x64-vulkan.tar.gz", "tlav-picture-linux-x64.tar.gz"] and "doesn't start" in why[0]
    assert exe.name == "sd-server" and os.access(exe, os.X_OK) and (exe.parent / "libsd.so").is_symlink()
    assert media.LAST_SD_BUILD == ["cpu"]


def test_the_workflow_builds_the_version_tlav_asks_for():
    for name in ("picture-engine.yml", "picture-engine-mac.yml", "picture-engine-windows.yml"):
        text = (Path(__file__).parent.parent / ".github" / "workflows" / name).read_text(encoding="utf-8")
        assert f"SD_TAG: {media.SD_TAG}\n" in text and f"PICTURE_TAG: {media.SD_RELEASE.rsplit('/', 1)[-1]}\n" in text, name
        assert "tlav/oldcpu.py sd" in text and "-DGGML_LLAMAFILE=ON" in text, name


def test_a_newer_engine_of_tlavs_own_is_fetched_even_at_the_same_version(monkeypatch, tmp_path):
    from tlav import config
    monkeypatch.setenv("TLAV_HOME", str(tmp_path))
    monkeypatch.setattr(media, "find_sd", lambda: "/x/sd-server")
    lin, win = _hw(os_name="Linux", arch="x86_64"), _hw(os_name="Windows", arch="x86_64")
    chip = _hw(os_name="macOS", arch="arm64", gpu="metal")                       # Apple's own chips keep the original engine
    config.save_state(sd_tag=media.SD_TAG, sd_build="cpu")                       # what 0.22.7 and older noted
    assert media.sd_ready(chip) and not media.sd_ready(lin) and not media.sd_ready(win)
    config.save_state(sd_tag=media.sd_version(lin))
    assert media.sd_ready(lin) and media.sd_ready(win)


def test_a_slow_computer_starts_with_a_smaller_picture():
    m = media.by_id("sd-turbo")
    old, new = _hw(simd="", cores=2, arch="x86_64"), _hw(arch="x86_64")
    assert media.first_size(m, new) == (512, 512) and media.first_size(m, old) == (384, 384)
    d = media.page_info(m, old)["defaults"]
    assert (d["width"], d["height"], d["usual"]) == (384, 384, 512) and "usual" not in media.page_info(m, new)["defaults"]
    assert m.defaults["width"] == 512                                            # the catalog itself stays as it is
    assert media.first_seconds(m, old) < media.estimate_seconds(m, old) * 0.6 and media.first_seconds(m, new) == media.estimate_seconds(m, new)
    # Tlav's own engine is quicker on old processors: said so only where it is used
    for os_name in ("Linux", "Windows"):
        pc = _hw(simd="", cores=2, os_name=os_name, arch="x86_64")
        assert media.estimate_seconds(m, pc) < media.estimate_seconds(m, dataclasses.replace(pc, arch="arm64")) / 2, os_name


def test_the_engines_source_is_changed_whole_or_not_at_all(tmp_path):
    from tlav import oldcpu
    base = tmp_path / "ggml" / "src" / "ggml-cpu"
    for name, changes in oldcpu.CHANGES.items():
        (base / name).parent.mkdir(parents=True, exist_ok=True)
        (base / name).write_text("\n".join(old + ("".join(twin) and old) for old, _, *twin in changes))
    oldcpu.patch(tmp_path)
    once = {n: (base / n).read_text() for n in oldcpu.CHANGES}
    assert "tlav_ph_ps" in once["simd-mappings.h"] and "TLAV_ROWS_ONCE" in once["llamafile/sgemm.cpp"]
    oldcpu.patch(tmp_path)                                                       # again: nothing twice
    assert once == {n: (base / n).read_text() for n in oldcpu.CHANGES}
    (base / "simd-mappings.h").write_text(once["simd-mappings.h"].replace(oldcpu.MARK, "//"))
    with pytest.raises(RuntimeError, match="Update tlav/oldcpu.py"):             # the engine's code changed: said, not half done
        oldcpu.patch(tmp_path)
    assert (base / "vec.cpp").read_text() == once["vec.cpp"]
