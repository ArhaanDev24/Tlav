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


def test_a_start_that_fails_is_tried_again_with_the_safest_settings(tmp_path, monkeypatch):
    from tlav import cli, config, server, web
    monkeypatch.setenv("TLAV_HOME", str(tmp_path))
    model = tmp_path / "m.gguf"
    model.write_bytes(b"GGUF")
    s = {"threads": 4, "threads_batch": 4, "ctx": 8192, "batch": 512, "ubatch": 256, "mlock": False,
         "gpu_layers": 0, "kv": "q8_0", "rpc": [], "tensor_split": [], "parallel": 1, "cache_ram_mb": 512,
         "mmproj": str(tmp_path / "proj.gguf")}
    config.save_state(active={"path": str(model), "settings": s, "draft_path": None, "plan": {}})
    tries = []

    def start(args, detach=False, **k):
        tries.append(args)
        if len(tries) == 1:
            raise server.EngineStopped("The model couldn't start: it stopped while starting.")
        config.save_state(server_url="http://127.0.0.1:8080", server_pid=1)
        return None
    monkeypatch.setattr(server, "start", start)
    monkeypatch.setattr(server, "stop", lambda: False)
    monkeypatch.setattr(web, "prepare", lambda info, host=None: None)
    monkeypatch.setattr(cli, "_local_hw", lambda: hardware.simulated(8, os_name="Linux"))
    monkeypatch.setattr(cli.tuner, "server_args", lambda path, s, **k: ["-c", str(s["ctx"]), "-ctk", s["kv"]]
                        + (["--mmproj", s["mmproj"]] if s.get("mmproj") else []))
    cli._launch(str(model), s, "127.0.0.1", 8080, False, detach=True, quiet=True, info={"model": "M"})
    assert len(tries) == 2 and "--mmproj" in tries[0] and "--mmproj" not in tries[1]
    kept = config.load_state()["active"]["settings"]
    assert kept["ctx"] == 2048 and kept["kv"] == "f16" and "mmproj" not in kept and kept["mtp"] is False


def test_a_crash_is_explained_in_plain_words(tmp_path):
    from tlav import server
    log = tmp_path / "server.log"
    log.write_text("0.00.1 I srv load_model: loading model\n")
    assert "out of memory" in server.why_failed(log, -9)
    assert "instruction" in server.why_failed(log, -4)
    log.write_text("0.00.1 I srv load_model: loading model\nggml_metal_init: failed to compile library\n")
    assert "failed to compile" in server.why_failed(log, 1)


def test_the_universal_engine_never_tries_the_graphics_part():
    assert "--gpu disable" in runtime.LAUNCHER


def test_an_older_launcher_is_brought_up_to_date(tmp_path, monkeypatch):
    from tlav import config
    monkeypatch.setenv("TLAV_HOME", str(tmp_path))
    (tmp_path / "bin").mkdir()
    old = tmp_path / "bin" / "llama-server"
    old.write_text('#!/bin/sh\nexec sh "$(dirname "$0")/../llamafile" --server --nologo "$@"\n')   # 0.7.0's
    config.save_state(runtime_bin=str(tmp_path / "bin"), runtime_source="llamafile:" + runtime.LLAMAFILE_TAG)
    runtime.refresh_launcher()
    assert "--gpu disable" in old.read_text()


def test_a_downloaded_file_is_known_by_its_real_model_name():
    from tlav import cli
    m, q = cli._catalog_model_for("Qwen_Qwen3.5-0.8B-Q4_K_M.gguf")
    assert m.id == "qwen3.5-0.8b" and q.name == "Q4_K_M"
    m, q = cli._catalog_model_for("Qwen2.5-0.5B-Instruct-Q4_K_M.gguf")
    assert m.id == "qwen2.5-0.5b"
    assert cli._catalog_model_for("my-own-model.gguf") is None
    # the compression levels setup downloads beyond the basic ones are known too (with the file's size)
    m, q = cli._catalog_model_for("google_medgemma-4b-it-Q6_K_L.gguf", 3_353_309_664)
    assert m.id == "medgemma-4b" and q.name == "Q6_K_L" and q.retention > 0.99 and 6.5 < q.bpw < 7.2
    assert cli._catalog_model_for("Qwen_Qwen3.5-9B-IQ4_XS.gguf", 5_000_000_000)[0].id == "qwen3.5-9b"


def test_tlav_use_lists_the_models_and_how_to_switch(tmp_path, monkeypatch, capsys):
    import argparse
    from tlav import cli, config
    monkeypatch.setenv("TLAV_HOME", str(tmp_path))
    (tmp_path / "models").mkdir()
    for n in ("Qwen2.5-0.5B-Instruct-Q4_K_M.gguf", "Qwen_Qwen3.5-0.8B-Q4_K_M.gguf"):
        (tmp_path / "models" / n).write_bytes(b"GGUF" + b"\0" * 64)
    config.save_state(active={"path": str(tmp_path / "models" / "Qwen_Qwen3.5-0.8B-Q4_K_M.gguf"), "settings": {}, "plan": {}})
    monkeypatch.setattr(cli.sys.stdin, "isatty", lambda: False)
    cli.cmd_use(argparse.Namespace(name=None))
    out = capsys.readouterr().out
    assert "Qwen2.5-0.5B" in out and "(in use)" in out and "Get a new model" in out and "tlav use NAME" in out
    import pytest
    with pytest.raises(SystemExit, match="No downloaded model matches"):
        cli.cmd_use(argparse.Namespace(name="llama"))
