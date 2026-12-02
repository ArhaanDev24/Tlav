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


def test_an_old_mac_without_llvm_gets_the_universal_engine(tmp_path, monkeypatch):
    hw = _mac(tmp_path, monkeypatch, (10, 13))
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
