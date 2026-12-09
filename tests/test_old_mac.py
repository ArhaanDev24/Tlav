"""Older Macs (before macOS 10.15): Apple's compiler can't build the engines' C++17 code."""
import dataclasses

import pytest

from tlav import hardware, runtime


def _mac(tmp_path, monkeypatch, version, llvm=None):
    monkeypatch.setenv("TLAV_HOME", str(tmp_path))
    monkeypatch.setattr(runtime, "mac_version", lambda: version)
    monkeypatch.setattr(runtime, "modern_llvm", lambda: llvm)
    monkeypatch.setattr(runtime, "_fetch_source", lambda dest: dest / "llama.cpp")
    monkeypatch.setattr(runtime, "_ensure_cmake", lambda: "cmake")
    monkeypatch.setattr(runtime, "install_old_mac", lambda hw: None)     # its download: tested below
    hw = hardware.simulated(16, os_name="macOS")
    return dataclasses.replace(hw, arch="x86_64")


def _fake_llvm(tmp_path):
    p = tmp_path / "llvm"
    (p / "bin").mkdir(parents=True)
    (p / "bin" / "clang++").write_text("")
    (p / "include" / "c++" / "v1").mkdir(parents=True)
    (p / "lib" / "c++").mkdir(parents=True)
    return p


def test_an_old_mac_without_a_new_compiler_is_told_at_once(tmp_path, monkeypatch):
    hw = _mac(tmp_path, monkeypatch, (10, 14))
    ran = []
    monkeypatch.setattr(runtime, "_run_build", lambda cmd, log, step: ran.append(cmd))
    with pytest.raises(RuntimeError) as e:
        runtime.build_from_source(hw)
    assert not ran                                       # no 10-minute build that can't work
    assert "10.14" in str(e.value) and "llamafile" in str(e.value) and "10.15" in str(e.value)
    assert "brew" not in str(e.value)                    # Homebrew no longer installs on Intel Macs


def test_an_old_mac_with_homebrew_llvm_builds_with_it(tmp_path, monkeypatch):
    llvm = _fake_llvm(tmp_path)
    hw = _mac(tmp_path, monkeypatch, (10, 14), llvm)
    ran = []
    monkeypatch.setattr(runtime, "_run_build", lambda cmd, log, step: ran.append(cmd))
    runtime.build_from_source(hw)
    configure = ran[0]
    assert f"-DCMAKE_CXX_COMPILER={llvm / 'bin' / 'clang++'}" in configure
    assert any(f.startswith("-DCMAKE_EXE_LINKER_FLAGS=") and str(llvm / "lib" / "c++") in f for f in configure)


def test_a_newer_mac_retries_with_llvm_when_apples_compiler_fails(tmp_path, monkeypatch):
    llvm = _fake_llvm(tmp_path)
    hw = _mac(tmp_path, monkeypatch, (12, 7), llvm)
    ran = []

    def build(cmd, log, step):
        ran.append(cmd)
        if len(ran) == 1:
            raise runtime.BuildFailed("apple clang failed")
    monkeypatch.setattr(runtime, "_run_build", build)
    runtime.build_from_source(hw)
    assert not any("CMAKE_CXX_COMPILER" in f for f in ran[0])        # Apple's compiler first
    assert any("CMAKE_CXX_COMPILER" in f for f in ran[1])            # then the newer one


def test_a_failed_build_shows_the_real_error_not_makes_last_lines(tmp_path, monkeypatch):
    hw = _mac(tmp_path, monkeypatch, (10, 14))
    log = tmp_path / "build.log"
    log.write_text("[ 40%] Building CXX object ggml-rpc.cpp.o\n"
                   "ggml-rpc.cpp:612:9: error: 'path' is unavailable: introduced in macOS 10.15\n"
                   "1 error generated.\nmake[3]: *** Error 1\nmake: *** [llama-server] Error 2\n")
    msg = runtime.explain_build_failure(log, hw)
    assert "10.15" in msg and "llamafile" in msg and "make[3]" not in msg and "brew" not in msg
    linux = hardware.simulated(16, os_name="Linux")
    log.write_text("x.cpp:1:2: error: something odd\nmake: *** Error 2\n")
    msg = runtime.explain_build_failure(log, linux)
    assert "error: something odd" in msg and "brew" not in msg


def test_a_mac_before_10_12_without_llvm_gets_the_universal_engine(tmp_path, monkeypatch):
    hw = _mac(tmp_path, monkeypatch, (10, 11))
    got = []
    monkeypatch.setattr(runtime, "install_llamafile", lambda: got.append("llamafile") or tmp_path)
    monkeypatch.setattr(runtime, "build_from_source", lambda hw: got.append("build"))
    runtime.install(hw)
    assert got == ["llamafile"]                          # no compiler needed, no 10-minute build
    assert "llamafile" in runtime.platform_note(hw)


def test_with_llvm_an_old_mac_still_builds_the_faster_engine(tmp_path, monkeypatch):
    hw = _mac(tmp_path, monkeypatch, (10, 13), _fake_llvm(tmp_path))
    got = []
    monkeypatch.setattr(runtime, "install_llamafile", lambda: got.append("llamafile"))
    monkeypatch.setattr(runtime, "build_from_source", lambda hw: got.append("build"))
    runtime.install(hw)
    assert got == ["build"]


def test_the_launcher_starts_llamafile_through_sh_as_a_server():
    assert 'exec sh "$(dirname "$0")/../llamafile" --server' in runtime.LAUNCHER
    assert runtime.LAUNCHER.startswith("#!/bin/sh\n")


def test_tlav_knows_llamafile_as_its_engine(monkeypatch):
    from tlav import server
    cmd = "/var/folders/x/T/.ape-1.10 /Users/a/.tlav/runtime/llamafile/bin/../llamafile --server -m m.gguf"
    monkeypatch.setattr(server.os.path, "exists", lambda p: False)       # like macOS: no /proc
    monkeypatch.setattr(server.os, "name", "posix")
    monkeypatch.setattr(server.subprocess, "run", lambda *a, **k: type("R", (), {"stdout": cmd})())
    assert server.is_engine(1234)


def test_the_old_mac_wait_flag_is_removed_exactly_once(tmp_path):
    exe = tmp_path / "llamafile"
    body = b"\x90" * 64 + runtime.ULOCK_FLAG + b"\xba\x07\x00\x00" + b"\x90" * 64
    exe.write_bytes(body)
    assert runtime.patch_for_old_mac(exe) == "patched"
    data = exe.read_bytes()
    assert runtime.ULOCK_FLAG not in data and data.count(runtime.ULOCK_NOFLAG) == 1 and len(data) == len(body)
    assert runtime.patch_for_old_mac(exe) == "already"
    twice = tmp_path / "unsure"
    twice.write_bytes(runtime.ULOCK_FLAG * 2)
    assert runtime.patch_for_old_mac(twice) == "skipped" and twice.read_bytes() == runtime.ULOCK_FLAG * 2


def test_an_engine_installed_by_an_older_tlav_is_patched_on_the_next_start(tmp_path, monkeypatch):
    from tlav import config
    monkeypatch.setenv("TLAV_HOME", str(tmp_path))
    root = tmp_path / "runtime" / "llamafile"
    (root / "bin").mkdir(parents=True)
    (root / "llamafile").write_bytes(b"\x00" * 8 + runtime.ULOCK_FLAG + b"\x00" * 8)
    (root / "bin" / "llama-server").write_text(runtime.LAUNCHER)
    config.save_state(runtime_bin=str(root / "bin"), runtime_source="llamafile:" + runtime.LLAMAFILE_TAG)
    monkeypatch.setattr(runtime, "needs_llvm_os", lambda: True)          # macOS 10.13
    runtime.refresh_launcher()
    assert runtime.ULOCK_NOFLAG in (root / "llamafile").read_bytes()


def test_an_engine_check_that_fails_is_named_not_mistaken_for_the_processor(tmp_path):
    from tlav import server
    log = tmp_path / "server.log"
    log.write_text("third_party/nsync/mu_semaphore_futex.c:111: unassert(futex_result == 0 || futex_result == -EINTR) "
                   "failed (cosmoaddr2line /Users/a/.tlav/runtime/llamafile/bin/../llamafile 12a6992)\n")
    msg = server.why_failed(log, -4)
    assert "internal check" in msg and "mu_semaphore_futex" in msg and "processor met" not in msg


# ---------------------------------------------------------------- Tlav's engine made for older Macs

import io
import tarfile

_real_install_old_mac = runtime.install_old_mac


def _engine_tar(dest, files=("llama-server", "ggml-rpc-server", "llama-cli")):
    with tarfile.open(dest, "w:gz") as t:
        for name in files + ("LICENSE-llama.cpp.txt",):
            data = b"#!/bin/sh\necho version\n"
            info = tarfile.TarInfo("./" + name)
            info.size = len(data)
            t.addfile(info, io.BytesIO(data))


def _cpu(hw, *flags):
    return dataclasses.replace(hw, cpu_flags=list(flags))


def test_each_mac_gets_the_engine_for_its_processor(tmp_path, monkeypatch):
    hw = _mac(tmp_path, monkeypatch, (10, 13))
    assert runtime.old_mac_level(_cpu(hw, "avx", "avx2", "fma", "f16c", "bmi2")) == "avx2"   # 2013 on
    assert runtime.old_mac_level(_cpu(hw, "avx", "f16c")) == "avx"                            # 2011-2012
    assert runtime.old_mac_level(_cpu(hw, "sse4_1")) == "sse"                                 # older


def test_the_engine_made_for_older_macs_covers_10_12_to_13_2_on_intel(tmp_path, monkeypatch):
    hw = _mac(tmp_path, monkeypatch, (10, 13))
    for version, fits in (((10, 11), False), ((10, 12), True), ((10, 14), True), ((12, 7), True),
                          ((13, 2), True), ((13, 3), False), ((14, 0), False)):
        monkeypatch.setattr(runtime, "mac_version", lambda v=version: v)
        assert runtime.old_mac_build_fits(hw) is fits, version
    assert not runtime.old_mac_build_fits(dataclasses.replace(hw, arch="arm64"))
    monkeypatch.setenv("TLAV_LLAMA_TAG", "latest")              # no build of an unknown release
    assert not runtime.old_mac_build_fits(hw)


@pytest.mark.skipif(runtime.EXE != "", reason="the engine for older Macs only runs on a Mac (no .exe)")
def test_an_old_mac_downloads_its_engine_with_cluster_support_no_compiler(tmp_path, monkeypatch):
    from tlav import config
    hw = _cpu(_mac(tmp_path, monkeypatch, (10, 13)), "avx")
    monkeypatch.setattr(runtime, "install_old_mac", _real_install_old_mac)     # the real download step
    urls = []
    monkeypatch.setattr(runtime, "_fetch", lambda url, dest, what: urls.append(url) or _engine_tar(dest))
    monkeypatch.setattr(runtime, "engine_starts", lambda server: "")
    monkeypatch.setattr(runtime, "install_llamafile", lambda: pytest.fail("got the universal engine"))
    monkeypatch.setattr(runtime, "build_from_source", lambda hw: pytest.fail("built it"))
    path = runtime.install(hw)
    assert urls == [f"https://github.com/ArhaanDev24/Tlav/releases/download/old-mac-engine-{runtime.PINNED_TAG}/"
                    "tlav-engine-macos-x64-avx.tar.gz"]
    assert config.load_state()["runtime_source"] == "old-mac:" + runtime.PINNED_TAG
    assert runtime.find("rpc-server") == str(path / "ggml-rpc-server")     # it can join a cluster
    assert not runtime.is_llamafile()
    assert "join a cluster" in runtime.platform_note(hw)




def test_without_that_engine_an_old_mac_still_gets_the_universal_one(tmp_path, monkeypatch):
    import urllib.error
    hw = _mac(tmp_path, monkeypatch, (10, 13))
    monkeypatch.setattr(runtime, "install_old_mac", _real_install_old_mac)

    def missing(url, dest, what):
        raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)
    monkeypatch.setattr(runtime, "_fetch", missing)
    got = []
    monkeypatch.setattr(runtime, "install_llamafile", lambda: got.append("llamafile") or tmp_path)
    runtime.install(hw)
    assert got == ["llamafile"]
    assert "none for engine build" in runtime.WHY_NOT[0]


def test_an_engine_that_doesnt_start_on_this_mac_is_not_tried_again(tmp_path, monkeypatch):
    hw = _mac(tmp_path, monkeypatch, (10, 12))
    monkeypatch.setattr(runtime, "install_old_mac", _real_install_old_mac)
    monkeypatch.setattr(runtime, "_fetch", lambda url, dest, what: _engine_tar(dest))
    monkeypatch.setattr(runtime, "engine_starts", lambda server: "it doesn't start on this computer (dyld)")
    monkeypatch.setattr(runtime, "install_llamafile", lambda: tmp_path)
    runtime.install(hw)
    assert "dyld" in runtime.WHY_NOT[0]
    assert not (tmp_path / "runtime" / "old-mac").exists()
    assert not runtime.old_mac_build_fits(hw)                  # next update: no second download


def test_with_llvm_an_old_mac_prefers_the_ready_made_engine(tmp_path, monkeypatch):
    hw = _mac(tmp_path, monkeypatch, (10, 13), _fake_llvm(tmp_path))
    got = []
    monkeypatch.setattr(runtime, "install_old_mac", lambda hw: got.append("ready-made") or tmp_path)
    monkeypatch.setattr(runtime, "build_from_source", lambda hw: got.append("build"))
    runtime.install(hw)
    assert got == ["ready-made"]


def test_an_old_mac_on_the_universal_engine_gets_the_cluster_one_after_an_update(tmp_path, monkeypatch):
    import argparse
    from tlav import cli, config
    hw = _mac(tmp_path, monkeypatch, (10, 14))
    config.save_state(runtime_source="llamafile:" + runtime.LLAMAFILE_TAG)
    monkeypatch.setattr(runtime, "find", lambda tool: "/x/llama-server")
    monkeypatch.setattr(hardware, "detect", lambda: hw)
    got = []
    monkeypatch.setattr(runtime, "install", lambda *a, **k: got.append("install") or tmp_path)
    cli.cmd_install_runtime(argparse.Namespace(if_changed=True, source=False, prebuilt=False))
    assert got == ["install"]


def test_an_old_mac_too_small_for_models_can_still_be_a_helper(tmp_path, monkeypatch):
    import argparse
    from tlav import cli, cluster, config
    hw = _mac(tmp_path, monkeypatch, (10, 13))
    hw = dataclasses.replace(hw, ram_total_gb=2.0, ram_available_gb=1.0)
    config.save_state(runtime_source="llamafile:" + runtime.LLAMAFILE_TAG)
    have = {"rpc": False}
    monkeypatch.setattr(runtime, "find", lambda tool: "/x/ggml-rpc-server" if have["rpc"] or tool != "rpc-server" else None)
    monkeypatch.setattr(hardware, "detect", lambda: hw)
    monkeypatch.setattr(runtime, "install", lambda hw: have.update(rpc=True) or tmp_path)
    monkeypatch.setattr(cluster, "worker_host", lambda host, remote: None)
    ran = []
    monkeypatch.setattr(cluster, "run_worker", lambda **k: ran.append(k))
    cli.cmd_worker(argparse.Namespace(host="0.0.0.0", remote=False, port=50052, token=None, discovery_port=50053,
                                      no_cache=False, threads=None, mem=None))
    assert have["rpc"] and len(ran) == 1


def test_a_mac_too_old_for_any_cluster_engine_says_so(tmp_path, monkeypatch):
    import argparse
    from tlav import cli, config
    hw = _mac(tmp_path, monkeypatch, (10, 11))
    config.save_state(runtime_source="llamafile:" + runtime.LLAMAFILE_TAG)
    monkeypatch.setattr(runtime, "find", lambda tool: None if tool == "rpc-server" else "/x/llama-server")
    monkeypatch.setattr(hardware, "detect", lambda: hw)
    with pytest.raises(SystemExit) as e:
        cli.cmd_worker(argparse.Namespace(host="0.0.0.0", remote=False, port=50052, token=None,
                                          discovery_port=50053, no_cache=False, threads=None, mem=None))
    assert "can't share its memory" in str(e.value)
