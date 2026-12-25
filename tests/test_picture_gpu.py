"""Picture models and the graphics card (December 2026 report): after a "yes" to the graphics card, the
picture engine kept the processor-only build installed before, and the memory check counted the RAM only,
so a model the card could hold was refused or warned about."""
import dataclasses
import os

import pytest

from tlav import cli, config, hardware, media


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("TLAV_HOME", str(tmp_path))
    return tmp_path


def _card(ram=8, vram=8.0, on=True):
    hw = hardware.simulated(ram, gpu="vulkan", vram_gb=vram, os_name="Windows")
    return dataclasses.replace(hw, gpu_offload=on)


def _engine_here(monkeypatch, build=None):
    """An installed picture engine at Tlav's version (as a processor-only one, unless build says so)."""
    exe = media.sd_dir() / "bin" / media.SD_EXE
    exe.parent.mkdir(parents=True, exist_ok=True)
    exe.write_text("old engine")
    monkeypatch.setattr(media, "_runs", lambda p: True)
    config.save_state(sd_bin=str(exe.parent), sd_tag=media.sd_version(_card()), **({"sd_build": build} if build else {}))
    return exe


def test_a_processor_only_engine_is_replaced_once_the_card_is_turned_on(home, monkeypatch):
    _engine_here(monkeypatch)                                    # installed before the card was turned on
    assert media.sd_ready(_card(on=False))                       # no card: it's fine as it is
    assert not media.sd_ready(_card(on=True))                    # the card was chosen: get the card's build
    config.save_state(sd_build="gpu")
    assert media.sd_ready(_card(on=True))


def test_installing_records_which_build_it_got(home, monkeypatch):
    _engine_here(monkeypatch)

    def prebuilt(hw, why):
        media.LAST_SD_BUILD[:] = ["gpu"]
        return media.sd_dir() / "bin" / media.SD_EXE
    monkeypatch.setattr(media, "_install_sd_prebuilt", prebuilt)
    media.install_sd(_card())
    st = config.load_state()
    assert st["sd_build"] == "gpu" and st["sd_gpu_tried"] == media.SD_TAG


def test_a_card_build_that_wont_start_is_tried_once_not_every_time(home, monkeypatch):
    _engine_here(monkeypatch)

    def prebuilt(hw, why):
        media.LAST_SD_BUILD[:] = ["cpu"]                         # the card's build didn't start: the processor's did
        return media.sd_dir() / "bin" / media.SD_EXE
    monkeypatch.setattr(media, "_install_sd_prebuilt", prebuilt)
    media.install_sd(_card())
    assert config.load_state()["sd_build"] == "cpu"
    assert media.sd_ready(_card())                               # no new download at the next start


def test_the_old_engine_comes_back_when_the_new_one_cant_be_had(home, monkeypatch):
    exe = _engine_here(monkeypatch)

    def offline(hw, why):
        (media.sd_dir() / "bin").mkdir(exist_ok=True)
        for p in (media.sd_dir() / "bin").iterdir():
            p.unlink()                                           # the download clears the folder first
        why.append("no connection to GitHub")
        return None
    monkeypatch.setattr(media, "_install_sd_prebuilt", offline)
    monkeypatch.setattr(media, "_has_compiler", lambda: False)
    with pytest.raises(RuntimeError):
        media.install_sd(_card())
    assert exe.read_text() == "old engine" and not (media.sd_dir() / "bin.keep").exists()


def test_the_card_holds_part_of_a_picture_model_so_less_ram_is_needed():
    flux = media.by_id("flux2-klein-4b")
    assert media.ram_need(flux, _card(on=False)) == flux.ram_gb
    assert media.ram_need(flux, _card(on=True)) < flux.ram_gb - 3                # its weights go on the 8 GB card
    z = media.by_id("z-image-turbo")
    assert media.ram_need(z, _card(on=True)) == z.ram_gb                         # too big for 8 GB: kept in RAM
    assert media.ram_need(z, _card(on=True, vram=12.0)) < z.ram_gb - 4           # a 12 GB card holds it


def test_with_the_card_a_bigger_picture_model_fits_an_8_gb_computer():
    budget = 5.5                                                  # an 8 GB PC's RAM for Tlav, roughly
    without = {m.id for m in media.ranked("pictures", _card(on=False), budget)}
    with_card = {m.id for m in media.ranked("pictures", _card(on=True), budget)}
    assert "flux2-klein-4b" not in without and "flux2-klein-4b" in with_card
    assert without <= with_card


def test_the_free_memory_warning_counts_the_card(home, monkeypatch):
    flux = media.by_id("flux2-klein-4b")
    monkeypatch.setattr(cli.hardware, "_ram", lambda: (16.0, 5.0))       # 5 GB free of 16
    assert cli._free_memory_note(flux, _card(on=False))                  # the processor alone: too little
    assert cli._free_memory_note(flux, _card(on=True)) is None           # the card holds the weights


def test_starting_a_picture_model_gets_the_cards_engine_first(home, monkeypatch):
    m = media.by_id("sd-turbo")
    monkeypatch.setattr(m.__class__, "present", lambda self: True)
    monkeypatch.setattr(cli.server, "stop", lambda: None)
    monkeypatch.setattr(media, "sd_ready", lambda hw: False)
    got = []
    monkeypatch.setattr(media, "install_sd", lambda hw: got.append(hw.uses_gpu))

    class Stop(Exception):
        pass

    def stop_here(*a, **k):
        raise Stop
    monkeypatch.setattr(cli.web, "prepare_studio", stop_here)
    with pytest.raises(Stop):
        cli._start_studio(m, 28765, hw=_card(on=True), say=lambda t: None)
    assert got == [True]


def test_a_voice_model_gets_the_cards_chat_engine_too():
    import inspect
    src = inspect.getsource(cli._setup_media)
    assert 'not runtime.find("llama-server") or runtime.needs_gpu_engine(hw)' in src
    assert "media.sd_ready(hw)" in src
