"""Tlav gets a working AI engine on any 64-bit PC: new or old, Windows, Linux or Mac, Intel or ARM."""
import dataclasses
import os

import pytest

from tlav import hardware, runtime


def _pc(tmp_path, monkeypatch, os_name="Linux", arch="x86_64", mac=(0,)):
    monkeypatch.setenv("TLAV_HOME", str(tmp_path))
    monkeypatch.setattr(runtime, "mac_version", lambda: mac)
    monkeypatch.setattr(runtime, "modern_llvm", lambda: None)
    return dataclasses.replace(hardware.simulated(8, os_name=os_name), arch=arch)


def test_every_common_system_gets_a_ready_made_engine_or_the_universal_one(tmp_path, monkeypatch):
    for os_name, arch, mac, want in (("Linux", "arm64", (0,), "bin-ubuntu-arm64"),
                                     ("Windows", "arm64", (0,), "bin-win-cpu-arm64"),
                                     ("macOS", "x86_64", (14, 1), "bin-macos-x64"),
                                     ("macOS", "arm64", (14, 1), "bin-macos-arm64")):
        hw = _pc(tmp_path, monkeypatch, os_name, arch, mac)
        assert want in runtime._asset_keywords(hw), (os_name, arch)
    old_mac = _pc(tmp_path, monkeypatch, "macOS", "x86_64", (10, 13))
    assert runtime._asset_keywords(old_mac) is None and runtime.llamafile_runs_here(old_mac)


def test_an_engine_that_needs_a_newer_linux_is_found_out(tmp_path):
    fake = tmp_path / "llama-server"
    fake.write_text("#!/bin/sh\necho \"./llama-server: /lib/x86_64-linux-gnu/libc.so.6: version GLIBC_2.34 not found\" >&2\nexit 1\n")
    fake.chmod(0o755)
    if os.name == "nt":
        return
    assert "GLIBC_2.34" in runtime.engine_starts(fake) and "newer Linux" in runtime.engine_starts(fake)
    good = tmp_path / "ok"
    good.write_text("#!/bin/sh\necho 'version: 1 (abc)'\n")
    good.chmod(0o755)
    assert runtime.engine_starts(good) == ""


def test_an_old_linux_without_a_compiler_gets_the_universal_engine(tmp_path, monkeypatch):
    hw = _pc(tmp_path, monkeypatch)
    got = []
    monkeypatch.setattr(runtime, "install_prebuilt",
                        lambda hw: runtime.WHY_NOT.append("the ready-made engine: it needs a newer Linux") or None)
    monkeypatch.setattr(runtime, "has_compiler", lambda: False)
    monkeypatch.setattr(runtime, "build_from_source", lambda hw: got.append("build"))
    monkeypatch.setattr(runtime, "install_llamafile", lambda: got.append("llamafile") or tmp_path)
    runtime.install(hw)
    assert got == ["llamafile"]


def test_a_failed_build_falls_back_to_the_universal_engine(tmp_path, monkeypatch):
    hw = _pc(tmp_path, monkeypatch)
    got = []
    monkeypatch.setattr(runtime, "install_prebuilt", lambda hw: None)
    monkeypatch.setattr(runtime, "has_compiler", lambda: True)

    def build(hw):
        got.append("build")
        raise RuntimeError("Building the AI engine failed:\n  gcc 7 has no <filesystem>")
    monkeypatch.setattr(runtime, "build_from_source", build)
    monkeypatch.setattr(runtime, "install_llamafile", lambda: got.append("llamafile") or tmp_path)
    runtime.install(hw)
    assert got == ["build", "llamafile"]


def test_old_windows_without_an_engine_says_what_to_do(tmp_path, monkeypatch):
    hw = _pc(tmp_path, monkeypatch, "Windows")
    monkeypatch.setattr(runtime, "install_prebuilt",
                        lambda hw: runtime.WHY_NOT.append("the ready-made engine: it doesn't start on this computer") or None)
    monkeypatch.setattr(runtime, "has_compiler", lambda: False)
    with pytest.raises(RuntimeError) as e:
        runtime.install(hw)
    assert "doesn't start" in str(e.value) and "Build Tools" in str(e.value)


def test_a_32_bit_system_is_told_plainly(tmp_path, monkeypatch):
    hw = _pc(tmp_path, monkeypatch, "Linux", "i686")
    with pytest.raises(RuntimeError, match="32-bit"):
        runtime.install(hw)


def test_a_mac_python_without_certificates_uses_pips(monkeypatch):
    import ssl
    from tlav import cli
    monkeypatch.delenv("SSL_CERT_FILE", raising=False)
    monkeypatch.setattr(cli.sys, "platform", "darwin")
    monkeypatch.setattr(ssl, "get_default_verify_paths",
                        lambda: type("P", (), {"cafile": "/nowhere/cert.pem", "capath": "/nowhere/certs"})())
    cli._ssl_certificates()
    assert os.environ.get("SSL_CERT_FILE") and os.path.exists(os.environ["SSL_CERT_FILE"])
    monkeypatch.delenv("SSL_CERT_FILE")


def test_the_universal_engine_is_not_reinstalled_after_every_update(tmp_path, monkeypatch):
    import argparse
    from tlav import cli, config
    monkeypatch.setenv("TLAV_HOME", str(tmp_path))
    config.save_state(runtime_source="llamafile:" + runtime.LLAMAFILE_TAG)
    monkeypatch.setattr(runtime, "find", lambda tool: "/x/llama-server")
    monkeypatch.setattr(runtime, "install", lambda *a, **k: pytest.fail("reinstalled"))
    cli.cmd_install_runtime(argparse.Namespace(if_changed=True, source=False, prebuilt=False))
