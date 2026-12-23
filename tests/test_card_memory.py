"""The memory check counts the graphics card for what will be on it (0.19.5): a pilot asked for 7 layers of a 24 GB
model on an 8 GB card, and the whole 8 GB were counted."""
import dataclasses
import struct

import pytest

from tlav import apps, gguf, hardware, planner, runtime

GB = 1024 ** 3


def _gguf(path, layers=10, each=1000, output=500, embed=300):
    """A real little GGUF: `layers` layers of `each` KB, with the tensors' places in the file."""
    s = lambda x: struct.pack("<Q", len(x)) + x.encode()                                      # noqa: E731
    kv = [("general.architecture", "llama"), ("llama.block_count", layers), ("llama.attention.head_count", 4),
          ("llama.embedding_length", 64), ("llama.context_length", 4096)]
    tensors = [("token_embd.weight", embed)] + [(f"blk.{i}.ffn.weight", each) for i in range(layers)] \
        + ([("output.weight", output)] if output else [])
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kv))
    for k, v in kv:
        head += s(k) + (struct.pack("<I", 8) + s(v) if isinstance(v, str) else struct.pack("<II", 4, v))
    at = 0
    for name, kb in tensors:
        head += s(name) + struct.pack("<IQIQ", 1, kb * 256, 0, at)
        at += kb * 1024
    head += b"\0" * (-len(head) % 32)
    path.write_bytes(head + b"\0" * at)
    return path


def test_layer_sizes_come_from_the_file(tmp_path):
    g = gguf.read(str(_gguf(tmp_path / "m.gguf")))
    assert g.block_bytes == {i: 1000 * 1024 for i in range(10)} and g.output_bytes == 500 * 1024
    tied = gguf.read(str(_gguf(tmp_path / "t.gguf", output=0)))
    assert tied.output_bytes == 300 * 1024 and tied.block_bytes[9] == 1000 * 1024      # the last one's end is known too


def test_layers_on_the_card_are_the_output_and_the_last_ones(tmp_path):
    f = _gguf(tmp_path / "m.gguf")
    kb = lambda n: round((apps.on_card_gb(f, n, 0.0) - planner.GPU_BUFFERS_GB) * 1024 ** 2)        # noqa: E731
    assert (kb(1), kb(7), kb(11), kb(99)) == (500, 6500, 10500, 10500) and apps.on_card_gb(f, 0, 1.0) == 0


@pytest.fixture
def pilot(tmp_path, monkeypatch):
    """32 GB of RAM (25 free), an 8 GB card (6.5 free), and a 24.4 GB model of 41 layers."""
    hw = dataclasses.replace(hardware.simulated(32, os_name="Windows"), gpu="vulkan", gpu_name="NVIDIA GeForce RTX 3050",
                             gpu_vram_gb=8.0, gpu_kind="discrete", gpu_offload=True)
    monkeypatch.setattr(hardware, "detect", lambda: hw)
    monkeypatch.setattr(apps, "free_ram_gb", lambda: (32.0, 25.0))
    monkeypatch.setattr(apps, "kv_gb", lambda path, ctx: 0.3)
    monkeypatch.setattr(runtime, "gpu_devices", lambda: ["Vulkan0: NVIDIA GeForce RTX 3050 (8192 MiB, 6656 MiB free)"])
    monkeypatch.setattr(apps, "on_card_gb", lambda path, n, kv: 0.0 if not n else 0.35 + 0.6 * n)
    f = _gguf(tmp_path / "m.gguf")
    real = type(f).stat

    def stat(self, **k):
        st = real(self, **k)
        if self != f:
            return st
        big = list(st)
        big[6] = int(24.4 * GB)
        return type(st)(big)
    monkeypatch.setattr(type(f), "stat", stat)
    return f


def test_seven_layers_count_as_seven_layers(pilot):
    r = apps.preflight(pilot, gpu_layers=7)
    assert r["gpu_need_gb"] == 4.55 and r["ram_need_gb"] == pytest.approx(25.1 - 4.2, abs=0.01)
    assert r["headroom_gb"] == pytest.approx(4.1, abs=0.01) and r["gpu_free_gb"] == 6.5 and r["gpu_gb"] == 8.0
    more = apps.preflight(pilot, gpu_layers=3)
    assert more["headroom_gb"] < r["headroom_gb"] and apps.preflight(pilot, gpu_layers=0)["gpu_need_gb"] == 0


def test_more_layers_than_the_card_has_free_is_said(pilot):
    r = apps.preflight(pilot, gpu_layers=12)
    assert r["level"] == "tight" and "12 layers need about 7.5 GB" in r["message"] and "6.5 GB" in r["message"]


def test_without_a_number_the_engine_fills_what_is_free(pilot):
    r = apps.preflight(pilot)
    assert r["gpu_need_gb"] == 5.5 and r["ram_need_gb"] == pytest.approx(25.1 - 5.15, abs=0.01)


def test_a_card_out_of_reach_counts_for_nothing(pilot, monkeypatch):
    monkeypatch.setattr(runtime, "gpu_devices", lambda: [])
    r = apps.preflight(pilot, gpu_layers=7)
    assert r["gpu_gb"] == 0 and r["ram_need_gb"] == r["need_gb"] and "can't reach a graphics card" in r["message"]


def test_the_card_is_found_among_the_engines_devices():
    both = ["Vulkan0: AMD Radeon(TM) Graphics (16100 MiB, 15000 MiB free)", "Vulkan1: NVIDIA GeForce RTX 3050 (8192 MiB, 7168 MiB free)"]
    assert runtime.device_memory(both, "NVIDIA GeForce RTX 3050") == (8.0, 7.0)
    assert runtime.device_memory(both) == (8.0, 7.0)                      # without a name: the real card, not the built-in
    assert runtime.device_memory([]) is None and runtime.device_memory(None) is None


def test_setup_plans_with_the_cards_free_memory():
    hw = dataclasses.replace(hardware.simulated(32, os_name="Windows"), gpu="vulkan", gpu_name="RTX 3050", gpu_vram_gb=8.0,
                             gpu_kind="discrete", gpu_offload=True)
    busy = dataclasses.replace(hw, gpu_vram_free_gb=3.0)
    assert planner.gpu_budget_gb(hw) == pytest.approx(6.8) and planner.gpu_budget_gb(busy) == pytest.approx(2.85)
    assert planner.gpu_budget_gb(dataclasses.replace(hw, gpu_vram_free_gb=8.0)) == pytest.approx(6.8)
    text = "NVIDIA GeForce RTX 3050, 6656\nNVIDIA T400, 1024\n"
    assert hardware.parse_vram_free(text, "NVIDIA GeForce RTX 3050") == 6.5
    assert hardware.parse_vram_free("NVIDIA-SMI has failed", "RTX 3050") == 0
