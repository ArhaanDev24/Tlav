"""Fixes from a pilot user's reports (December 2026): the engine download says what Git really said, an
existing llama.cpp checkout can be used, LLIB's check takes your own held-out prompts and says when it
can't tell, apps can run a model of their own, reference records reach the chat, memory is checked before
a big start, and a cluster uses the model already downloaded."""
import json
import os
import subprocess
import sys

import pytest

from tlav import cli, config, runtime


# ------------------------------------------------------------------ 1. the engine download's real error

def _git_says(monkeypatch, said, code=128):
    monkeypatch.setattr(runtime.shutil, "which", lambda name: "/usr/bin/git")
    monkeypatch.setattr(runtime.subprocess, "run", lambda cmd, *a, **k: subprocess.CompletedProcess(cmd, code, "", said))


def test_a_windows_path_limit_is_named_not_called_no_internet(tmp_path, monkeypatch):
    _git_says(monkeypatch, "error: unable to create file tools/server/webui/x.ts: Filename too long\n"
                           "fatal: unable to checkout working tree")
    with pytest.raises(RuntimeError) as e:
        runtime._fetch_source(tmp_path)
    msg = str(e.value)
    assert "core.longpaths true" in msg and "Filename too long" in msg and "no internet" not in msg
    assert not (tmp_path / "llama.cpp").exists()


def test_any_other_git_failure_shows_gits_words_a_log_and_the_way_to_use_your_own_checkout(tmp_path, monkeypatch):
    _git_says(monkeypatch, "fatal: something unusual happened", code=1)
    with pytest.raises(RuntimeError) as e:
        runtime._fetch_source(tmp_path)
    msg = str(e.value)
    assert "something unusual happened" in msg and "TLAV_LLAMA_SOURCE" in msg and runtime.PINNED_TAG in msg
    log = tmp_path / "llama-download.log"
    assert log.exists() and "something unusual happened" in log.read_text() and "git clone" in log.read_text()


def test_git_saying_nothing_still_gives_its_exit_code(tmp_path, monkeypatch):
    _git_says(monkeypatch, "", code=129)
    with pytest.raises(RuntimeError) as e:
        runtime._fetch_source(tmp_path)
    assert "exit code 129" in str(e.value)


def test_an_unknown_version_points_at_the_setting():
    e = runtime.git_failure("warning: Could not find remote branch b1 to clone.\nfatal: Remote branch b1 not found "
                            "in upstream origin", 128, "b1")
    assert "TLAV_LLAMA_TAG" in str(e) and not isinstance(e, ConnectionError)


def test_read_only_files_are_deleted_too(tmp_path):
    d = tmp_path / "llama.cpp" / ".git" / "objects"
    d.mkdir(parents=True)
    f = d / "pack-1.pack"
    f.write_text("x")
    os.chmod(f, 0o444)                     # what Git does to its packs (Windows then refuses to delete them)
    runtime._rmtree(tmp_path / "llama.cpp")
    assert not (tmp_path / "llama.cpp").exists()


# ------------------------------------------------------------------ 2. your own llama.cpp checkout

def _checkout(path):
    path.mkdir(parents=True)
    for name in ("CMakeLists.txt", "convert_hf_to_gguf.py"):
        (path / name).write_text("# llama.cpp")
    (path / "gguf-py").mkdir()
    (path / "build").mkdir()
    (path / "build" / "huge.o").write_text("x")
    return path


def test_your_own_checkout_is_copied_in_and_left_as_it_was(tmp_path, monkeypatch):
    seed = _checkout(tmp_path / "mine")
    monkeypatch.setenv("TLAV_LLAMA_SOURCE", str(seed))
    monkeypatch.setattr(runtime, "checkout_tag", lambda folder: runtime.PINNED_TAG)
    def no_clone(*a, **k):
        raise AssertionError("must not download")
    monkeypatch.setattr(runtime.subprocess, "run", no_clone)
    dest = tmp_path / "tlav"
    dest.mkdir()
    src = runtime._fetch_source(dest)
    assert (src / "convert_hf_to_gguf.py").exists() and (src / ".tlav-tag").read_text() == runtime.PINNED_TAG
    assert not (src / "build").exists()                    # its build folder isn't copied
    assert (seed / "build" / "huge.o").exists() and not (seed / ".tlav-tag").exists()   # theirs is untouched


def test_a_checkout_of_another_version_is_refused_with_the_fix(tmp_path, monkeypatch):
    seed = _checkout(tmp_path / "mine")
    monkeypatch.setenv("TLAV_LLAMA_SOURCE", str(seed))
    monkeypatch.setattr(runtime, "checkout_tag", lambda folder: "b100")
    with pytest.raises(RuntimeError) as e:
        runtime._fetch_source(tmp_path)
    assert "b100" in str(e.value) and runtime.PINNED_TAG in str(e.value)
    assert not (tmp_path / "llama.cpp").exists()


def test_a_folder_that_isnt_llama_cpp_is_refused(tmp_path, monkeypatch):
    (tmp_path / "empty").mkdir()
    monkeypatch.setenv("TLAV_LLAMA_SOURCE", str(tmp_path / "empty"))
    with pytest.raises(RuntimeError, match="isn't a llama.cpp checkout"):
        runtime._fetch_source(tmp_path)


def test_a_right_checkout_put_in_place_by_hand_is_kept(tmp_path, monkeypatch):
    _checkout(tmp_path / "llama.cpp")
    monkeypatch.setattr(runtime, "checkout_tag", lambda folder: runtime.PINNED_TAG)
    monkeypatch.delenv("TLAV_LLAMA_SOURCE", raising=False)
    def no_clone(*a, **k):
        raise AssertionError("must not download")
    monkeypatch.setattr(runtime.subprocess, "run", no_clone)
    src = runtime._fetch_source(tmp_path)
    assert (src / "convert_hf_to_gguf.py").exists() and (src / ".tlav-tag").read_text() == runtime.PINNED_TAG


def test_llib_takes_the_checkout_on_the_command_line(tmp_path, monkeypatch):
    seed = _checkout(tmp_path / "mine")
    monkeypatch.delenv("TLAV_LLAMA_SOURCE", raising=False)
    from tlav.llib import flow
    monkeypatch.setattr(flow, "list_made", lambda: None)
    args = cli.build_parser().parse_args(["llib", "list", "--llama-source", str(seed)])
    try:
        cli.cmd_llib(args)
        assert os.environ["TLAV_LLAMA_SOURCE"] == str(seed.resolve())
    finally:
        os.environ.pop("TLAV_LLAMA_SOURCE", None)
