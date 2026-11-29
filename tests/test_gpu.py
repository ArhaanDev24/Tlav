"""Graphics cards: detected, explained, used only when they help (and when the person agrees)."""
import dataclasses

from tlav import catalog, hardware, planner, runtime, tuner


def _pc(ram=16.0, name="", vram=0.0, kind="", use=True, os_name="Windows"):
    h = hardware.simulated(ram, os_name=os_name)
    return dataclasses.replace(h, gpu="vulkan" if kind == "discrete" else "none", gpu_name=name,
                               gpu_vram_gb=vram, gpu_kind=kind, gpu_offload=use)


def test_cards_are_told_apart_from_built_in_graphics():
    assert hardware.classify_gpu("NVIDIA GeForce GTX 960", 4) == "discrete"
    assert hardware.classify_gpu("AMD Radeon RX 580 Series", 8) == "discrete"
    assert hardware.classify_gpu("Intel(R) Arc(TM) A380 Graphics", 6) == "discrete"
    assert hardware.classify_gpu("Intel(R) UHD Graphics 620", 1) == "integrated"
    assert hardware.classify_gpu("AMD Radeon(TM) Graphics", 0.5) == "integrated"
    assert hardware.classify_gpu("Microsoft Basic Display Adapter", 0) == "integrated"


def test_windows_card_memory_above_4_gb_is_read_correctly():
    text = ("NVIDIA GeForce RTX 3060|12884901888||\n"
            "NVIDIA GeForce RTX 3060|||4293918720\n"           # AdapterRAM stops at 4 GB
            "Intel(R) UHD Graphics 630||134217728|")
    cards = dict(hardware.parse_windows_gpus(text))
    assert round(cards["NVIDIA GeForce RTX 3060"]) == 12 and cards["Intel(R) UHD Graphics 630"] < 0.2


def test_only_a_real_card_with_enough_memory_counts():
    assert _pc(name="GTX 960", vram=4, kind="discrete").offload_capable
    assert not _pc(name="GT 710", vram=1, kind="discrete").offload_capable
    assert not _pc(name="Intel UHD 620", vram=0, kind="integrated").offload_capable
    assert not _pc(name="GTX 960", vram=4, kind="discrete", os_name="macOS").offload_capable


def test_the_card_adds_memory_only_when_used():
    on, off = _pc(name="GTX 960", vram=4, kind="discrete"), _pc(name="GTX 960", vram=4, kind="discrete", use=False)
    assert planner.ram_budget_gb(off) == planner.system_ram_budget_gb(off) == 12.0
    assert round(planner.ram_budget_gb(on), 1) == round(12.0 + 4 * planner.GPU_VRAM_USE, 1)


def test_the_card_makes_a_model_faster_and_bigger_ones_possible():
    on, off = _pc(name="RTX 3060", vram=12, kind="discrete"), _pc(name="RTX 3060", vram=12, kind="discrete", use=False)
    model = next(m for m in catalog.load(include_discovered=False) if 7 < m.params_b < 10)
    q = catalog.QUANT_BY_NAME["Q4_K_M"]
    assert planner.estimate_tps(model, q, 16.0, on) > 2 * planner.estimate_tps(model, q, 16.0, off)
    best_on = planner.candidates(on, 16.0)[0]
    best_off = planner.candidates(off, 16.0)[0]
    assert best_on.quality > best_off.quality


def test_engine_layers_fit_the_card():
    hw = _pc(name="GTX 960", vram=4, kind="discrete")
    big = next(m for m in catalog.load(include_discovered=False) if m.params_b > 20 and not m.is_moe)
    plan = planner.evaluate(big, catalog.QUANT_BY_NAME["Q4_K_M"], dataclasses.replace(hw, ram_total_gb=64), 16.0)
    s = tuner.settings(plan, hw)
    assert s["gpu_layers"] == "auto"                             # the engine measures the card's free memory
    assert 0 < s["gpu_layers_est"] < big.layers                  # our estimate, for old engines
    assert not s["mlock"] and s["mmap"] is False                 # the card's layers don't also fill the RAM
    off = tuner.settings(plan, dataclasses.replace(hw, gpu_offload=False))
    assert off["gpu_layers"] == 0


NEW_HELP = "-ngl, --gpu-layers N  either an exact number, 'auto', or 'all'\n-fit, --fit [on|off]\n--load-mode MODE\n-fa on|off\n--spec-type draft-mtp\n-ctkd"


def test_the_card_is_filled_by_the_engine_and_the_file_is_not_mapped_into_ram():
    hw = _pc(name="RTX 3050 Laptop GPU", vram=4, kind="discrete")
    s = tuner.gpu_settings({"ctx": 4096, "threads": 4, "threads_batch": 8, "batch": 512, "ubatch": 256,
                            "mlock": True, "kv": "q8_0", "gpu_layers": 0}, hw)
    args = tuner.server_args("/nope.gguf", s, help_text=NEW_HELP)
    assert args[args.index("-ngl") + 1] == "auto" and "--fit" in args and "--fit-target" in args
    assert args[args.index("--load-mode") + 1] == "none" and "mmap+mlock" not in args
    old = tuner.server_args("/nope.gguf", dict(s, gpu_layers_est=20), help_text="-ngl N\n--no-mmap\n-fa on|off")
    assert old[old.index("-ngl") + 1] == "20" and "--no-mmap" in old


def test_a_saved_setting_follows_a_later_choice_to_use_the_card():
    saved = {"ctx": 4096, "threads": 4, "threads_batch": 8, "batch": 512, "ubatch": 256, "kv": "q8_0",
             "gpu_layers": 0, "mlock": True}                    # set up before the card was switched on
    on = tuner.gpu_settings(saved, _pc(name="GTX 1660", vram=6, kind="discrete"))
    assert on["gpu_layers"] == "auto" and not on["mlock"]
    off = tuner.gpu_settings(on, _pc(name="GTX 1660", vram=6, kind="discrete", use=False))
    assert off["gpu_layers"] == 0 and "-ngl" in tuner.server_args("/x.gguf", off, help_text=NEW_HELP)
    args = tuner.server_args("/x.gguf", off, help_text=NEW_HELP)
    assert args[args.index("-ngl") + 1] == "0"                   # never left to the engine's default


def test_the_graphics_engine_is_installed_when_the_card_is_used(tmp_path, monkeypatch):
    monkeypatch.setenv("TLAV_HOME", str(tmp_path))
    assert runtime._asset_keywords(_pc(name="GTX 960", vram=4, kind="discrete")) == ["bin-win-vulkan-x64"]
    assert "bin-win-cpu-x64" in runtime._asset_keywords(_pc(name="GTX 960", vram=4, kind="discrete", use=False))
    assert runtime._asset_keywords(_pc(name="RX 580", vram=8, kind="discrete", os_name="Linux")) == ["bin-ubuntu-vulkan-x64"]
    monkeypatch.setattr(runtime, "find", lambda tool: "/x/llama-server")
    from tlav import config
    config.save_state(runtime_gpu=False)
    assert runtime.needs_gpu_engine(_pc(name="GTX 960", vram=4, kind="discrete"))       # chose the card later
    config.save_state(runtime_gpu=True)
    assert not runtime.needs_gpu_engine(_pc(name="GTX 960", vram=4, kind="discrete"))


def test_older_tlav_hardware_reports_still_load():
    hw = hardware.from_dict({"os_name": "Windows", "ram_total_gb": 8, "gpu": "cuda", "gpu_vram_gb": 4})
    assert hw.gpu_offload is False and hw.gpu_kind == ""      # a helper's card is never used by surprise
