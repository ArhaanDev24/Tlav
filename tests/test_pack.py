"""Tlav on a computer with no internet: `tlav pack` on one with internet, `install.py` + `tlav unpack` there."""
import json
import os
import subprocess
import sys
import zipfile

import pytest

from tlav import __version__, cli, config, hardware, pack, runtime


def _online(tmp_path, monkeypatch):
    home = tmp_path / "online"
    monkeypatch.setenv("TLAV_HOME", str(home))
    eng = home / "runtime" / "prebuilt" / "llama-b1"
    eng.mkdir(parents=True)
    for n in ("llama-server" + runtime.EXE, "ggml-rpc-server" + runtime.EXE, "libggml-base.so.1"):
        (eng / n).write_text("#!/bin/sh\necho ok\n")
    models = config.models_dir()
    (models / "Qwen3.5-9B-Q4_K_M.gguf").write_bytes(b"GGUF" + b"\0" * 100)
    (models / "mmproj-Qwen3.5-9B-F16.gguf").write_bytes(b"GGUF" + b"\0" * 10)
    (models / "Other-1B-Q8_0.gguf").write_bytes(b"GGUF" + b"\0" * 20)
    config.save_state(runtime_bin=str(eng), runtime_source="prebuilt:b12791", runtime_gpu=False,
                      active={"path": str(models / "Qwen3.5-9B-Q4_K_M.gguf")})
    hw = hardware.simulated(16, os_name="Linux")
    monkeypatch.setattr(hardware, "detect", lambda: hw)
    return home


def test_the_wheel_holds_all_of_tlav_and_installs_with_no_internet(tmp_path):
    whl = pack.make_wheel(tmp_path)
    names = zipfile.ZipFile(whl).namelist()
    assert "tlav/cli.py" in names and "tlav/data/catalog.json" in names and "tlav/web/index.html" in names
    assert not any("__pycache__" in n for n in names)
    venv = tmp_path / "venv"
    subprocess.check_call([sys.executable, "-m", "venv", str(venv)])
    py = venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    subprocess.check_call([str(py), "-m", "pip", "install", "-q", "--no-index", "--no-deps", str(whl)],
                          env={**os.environ, "PIP_INDEX_URL": "http://127.0.0.1:9/simple"})
    out = subprocess.run([str(py), "-c", "import tlav, tlav.cli; print(tlav.__version__)"], capture_output=True,
                         text=True, cwd=str(tmp_path))
    assert out.stdout.strip() == __version__
    assert (venv / ("Scripts/tlav.exe" if os.name == "nt" else "bin/tlav")).exists()


def test_a_pack_carries_tlav_the_engine_and_the_model_in_use_with_its_picture_part(tmp_path, monkeypatch):
    _online(tmp_path, monkeypatch)
    man = pack.pack(tmp_path / "usb", say=lambda t: None)
    usb = tmp_path / "usb"
    assert (usb / "install.py").exists() and (usb / man["wheel"]).exists()
    assert sorted(man["models"]) == ["Qwen3.5-9B-Q4_K_M.gguf", "mmproj-Qwen3.5-9B-F16.gguf"]
    assert (usb / "engine" / "files" / ("ggml-rpc-server" + runtime.EXE)).exists()
    assert (man["os"], man["engine_source"]) == ("Linux", "prebuilt:b12791")
    assert json.loads((usb / pack.MANIFEST).read_text())["main_model"] == "Qwen3.5-9B-Q4_K_M.gguf"


def test_the_offline_computer_gets_the_engine_and_the_model_fitted_to_it(tmp_path, monkeypatch):
    _online(tmp_path, monkeypatch)
    pack.pack(tmp_path / "usb", say=lambda t: None)
    monkeypatch.setenv("TLAV_HOME", str(tmp_path / "offline"))
    monkeypatch.setattr(runtime, "engine_starts", lambda server: "")
    fitted = []
    monkeypatch.setattr(cli, "_activate_file", lambda f: fitted.append(f.path.name) or object())
    done = pack.unpack(tmp_path / "usb", say=lambda t: None)
    assert fitted == ["Qwen3.5-9B-Q4_K_M.gguf"] and done["fits"]
    assert (config.models_dir() / "mmproj-Qwen3.5-9B-F16.gguf").exists()
    st = config.load_state()
    assert st["runtime_source"] == "prebuilt:b12791"
    assert runtime.find("rpc-server") == str(tmp_path / "offline" / "runtime" / "packed" / ("ggml-rpc-server" + runtime.EXE))


def test_a_cluster_helper_pack_has_only_the_engine(tmp_path, monkeypatch):
    _online(tmp_path, monkeypatch)
    man = pack.pack(tmp_path / "usb", with_model=False, say=lambda t: None)
    assert man["main_model"] is None and not (tmp_path / "usb" / "models").exists()
    monkeypatch.setenv("TLAV_HOME", str(tmp_path / "offline"))
    monkeypatch.setattr(runtime, "engine_starts", lambda server: "")
    done = pack.unpack(tmp_path / "usb", say=lambda t: None)
    assert done["model"] is None and runtime.find("rpc-server")


def test_a_pack_for_another_kind_of_computer_is_refused_with_the_fix(tmp_path, monkeypatch):
    _online(tmp_path, monkeypatch)
    pack.pack(tmp_path / "usb", say=lambda t: None)
    win = hardware.simulated(16, os_name="Windows")
    monkeypatch.setattr(hardware, "detect", lambda: win)
    with pytest.raises(RuntimeError) as e:
        pack.unpack(tmp_path / "usb", say=lambda t: None)
    assert "--for windows" in str(e.value)


def test_an_engine_that_doesnt_run_there_is_said_plainly_and_removed(tmp_path, monkeypatch):
    _online(tmp_path, monkeypatch)
    pack.pack(tmp_path / "usb", say=lambda t: None)
    monkeypatch.setenv("TLAV_HOME", str(tmp_path / "offline"))
    monkeypatch.setattr(runtime, "engine_starts", lambda s: "it needs a newer Linux than this one (GLIBC_2.34)")
    with pytest.raises(RuntimeError) as e:
        pack.unpack(tmp_path / "usb", say=lambda t: None)
    assert "GLIBC_2.34" in str(e.value)
    assert not (tmp_path / "offline" / "runtime" / "packed").exists()


@pytest.mark.skipif(os.name == "nt", reason="the engine for older Macs only runs on a Mac (no .exe)")
def test_packing_for_old_macs_takes_all_three_and_the_mac_picks_its_own(tmp_path, monkeypatch):
    import io
    import tarfile
    _online(tmp_path, monkeypatch)

    def fetch(url, dest, what):
        with tarfile.open(dest, "w:gz") as t:
            data = b"#!/bin/sh\n"
            for n in ("llama-server", "ggml-rpc-server"):
                info = tarfile.TarInfo("./" + n)
                info.size = len(data)
                t.addfile(info, io.BytesIO(data))
    monkeypatch.setattr(runtime, "_fetch", fetch)
    man = pack.pack(tmp_path / "usb", target="old-mac", with_model=False, say=lambda t: None)
    assert man["engine_archives"] == [f"tlav-engine-macos-x64-{lvl}.tar.gz" for lvl in ("avx2", "avx", "sse")]
    import dataclasses
    mac = dataclasses.replace(hardware.simulated(8, os_name="macOS"), arch="x86_64", cpu_flags=["avx"])
    monkeypatch.setattr(hardware, "detect", lambda: mac)
    monkeypatch.setattr(runtime, "mac_version", lambda: (10, 13))
    monkeypatch.setenv("TLAV_HOME", str(tmp_path / "offline"))
    monkeypatch.setattr(runtime, "engine_starts", lambda server: "")
    pack.unpack(tmp_path / "usb", say=lambda t: None)
    assert config.load_state()["runtime_source"] == "old-mac:" + runtime.llama_tag()
    assert runtime.find("rpc-server")


def test_no_model_yet_says_what_to_do(tmp_path, monkeypatch):
    _online(tmp_path, monkeypatch)
    config.save_state(active=None)
    with pytest.raises(RuntimeError) as e:
        pack.pack(tmp_path / "usb", say=lambda t: None)
    assert "--no-model" in str(e.value)


def test_the_models_checksum_travels_with_it_and_a_damaged_stick_is_noticed(tmp_path, monkeypatch):
    from tlav import hub
    _online(tmp_path, monkeypatch)
    f = config.models_dir() / "Qwen3.5-9B-Q4_K_M.gguf"
    hub.remember(f, "a/b", f.name, ("sha256", hub.file_checksum(f, "sha256")))
    pack.pack(tmp_path / "usb", say=lambda t: None)
    monkeypatch.setattr(runtime, "engine_starts", lambda server: "")
    monkeypatch.setattr(cli, "_activate_file", lambda f: object())
    monkeypatch.setenv("TLAV_HOME", str(tmp_path / "offline"))
    pack.unpack(tmp_path / "usb", say=lambda t: None)
    assert hub.checksum_records()["models/" + f.name]["checksum"]
    monkeypatch.setenv("TLAV_HOME", str(tmp_path / "offline2"))
    usb = tmp_path / "usb" / "models" / f.name
    usb.write_bytes(usb.read_bytes()[:-1] + b"x")
    with pytest.raises(RuntimeError, match="damaged on its way"):
        pack.unpack(tmp_path / "usb", say=lambda t: None)
    assert not (config.models_dir() / f.name).exists()
