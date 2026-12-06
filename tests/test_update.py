"""Updates: a cached daily check, one question per version, and `tlav update`."""
import argparse
import re
from pathlib import Path

import pytest

from tlav import __version__, cli, config, update


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("TLAV_HOME", str(tmp_path))
    monkeypatch.delenv("TLAV_NO_UPDATE_CHECK", raising=False)
    return tmp_path


def test_versions_compare_as_numbers():
    assert update.newer("0.10.0", "0.9.9")
    assert update.newer("1.0", "0.99.3")
    assert not update.newer("0.4.0", "0.4.0")
    assert not update.newer(None, "0.4.0") and not update.newer("", "0.4.0")


@pytest.fixture
def installed(home, monkeypatch):
    """A copy installed by the one-line installer, online, with a newer version out."""
    monkeypatch.delenv("TLAV_NO_AUTO_UPDATE", raising=False)
    monkeypatch.delenv(update.JUST_UPDATED, raising=False)
    monkeypatch.setattr(update, "installed_by_installer", lambda: True)
    monkeypatch.setattr(update, "latest_version", lambda timeout: "9.0.0")
    calls = {"install": 0, "restart": []}
    monkeypatch.setattr(update, "install_latest", lambda quiet=True: calls.__setitem__("install", calls["install"] + 1) or True)
    monkeypatch.setattr(update, "restart", lambda argv, old="": calls["restart"].append(list(argv)))
    return calls


def test_opening_tlav_updates_it_and_carries_on(installed, capsys):
    update.auto_update(["chat"])
    assert installed["install"] == 1
    assert installed["restart"] == [["chat"]]           # straight back into the same command
    out = capsys.readouterr().out
    assert "Updating Tlav" in out and "Updated to Tlav 9.0.0" in out


def test_nothing_happens_when_already_the_newest(installed, monkeypatch):
    monkeypatch.setattr(update, "latest_version", lambda timeout: __version__)
    update.auto_update(["chat"])
    assert installed["install"] == 0 and installed["restart"] == []


def test_offline_tlav_just_starts(installed, monkeypatch):
    monkeypatch.setattr(update, "latest_version", lambda timeout: None)
    update.auto_update(["open"])
    assert installed["install"] == 0 and installed["restart"] == []


def test_a_failed_update_carries_on_with_the_current_version(installed, monkeypatch, capsys):
    monkeypatch.setattr(update, "install_latest", lambda quiet=True: False)
    update.auto_update(["open"])
    assert installed["restart"] == [] and "carrying on" in capsys.readouterr().out


def test_never_updates_twice_in_a_row(installed, monkeypatch):
    monkeypatch.setenv(update.JUST_UPDATED, "1")       # the restarted process
    update.auto_update(["open"])
    assert installed["install"] == 0                     # no loop, even if the published file lags


def test_can_be_turned_off(installed, monkeypatch):
    monkeypatch.setenv("TLAV_NO_AUTO_UPDATE", "1")
    update.auto_update(["open"])
    assert installed["install"] == 0


def test_only_one_window_updates_at_a_time(installed, home):
    (home / ".updating").write_text("")                  # another Tlav is updating
    update.auto_update(["worker"])
    assert installed["install"] == 0


def test_check_on_start_is_quick(home, monkeypatch):
    seen = []
    monkeypatch.delenv("TLAV_NO_AUTO_UPDATE", raising=False)
    monkeypatch.delenv(update.JUST_UPDATED, raising=False)
    monkeypatch.setattr(update, "installed_by_installer", lambda: True)
    monkeypatch.setattr(update, "latest_version", lambda timeout: seen.append(timeout) or None)
    update.auto_update(["open"])
    assert seen and seen[0] <= 2.0


def test_windows_running_launcher_is_moved_aside_then_cleaned(tmp_path):
    (tmp_path / "tlav.exe").write_text("running")
    (tmp_path / "python.exe").write_text("python")
    moved = update.free_windows_launchers(tmp_path)
    assert len(moved) == 1 and not (tmp_path / "tlav.exe").exists() and (tmp_path / "python.exe").exists()
    update._restore_windows_launchers(moved)            # failed update: put it back
    assert (tmp_path / "tlav.exe").exists()
    update.free_windows_launchers(tmp_path)
    (tmp_path / "tlav.exe").write_text("new version")
    update.clean_old_launchers(tmp_path)                # a later start removes the old one
    assert sorted(p.name for p in tmp_path.iterdir()) == ["python.exe", "tlav.exe"]


def test_starting_commands_update_first(monkeypatch):
    from tlav import cli
    ran = []
    monkeypatch.setattr(update, "auto_update", lambda argv: ran.append(argv))
    monkeypatch.setattr(cli, "cmd_status", lambda args: None)
    monkeypatch.setattr(cli, "cmd_chat", lambda args: None)
    cli.main(["status"])
    cli.main(["chat"])
    assert ran == [["chat"]]                              # tlav chat updates; tlav status doesn't


def test_engine_is_replaced_only_when_the_pin_changed(home, monkeypatch, capsys):
    from tlav import runtime
    installed = []
    monkeypatch.setattr(runtime, "install", lambda hw, prefer="auto": installed.append(1) or Path("/x"))
    monkeypatch.setattr(runtime, "find", lambda tool: "/x/llama-server")
    monkeypatch.setattr(cli.hardware, "detect", lambda: cli.hardware.simulated(8))
    args = argparse.Namespace(if_changed=True, source=False, prebuilt=False)
    config.save_state(runtime_source="prebuilt:" + runtime.llama_tag())
    cli.cmd_install_runtime(args)
    assert not installed                       # same build: nothing to do
    config.save_state(runtime_source="prebuilt:b1")
    cli.cmd_install_runtime(args)
    assert installed                           # the new version pins another build


def test_windows_update_finishes_after_tlav_exits():
    script = update.windows_script(r"C:\Users\me\.tlav\venv\Scripts\python.exe", update.SOURCE)
    assert "ping 127.0.0.1" in script                     # waits for tlav.exe to be released
    assert "--force-reinstall" in script and update.SOURCE in script
    assert "install-runtime --if-changed" in script and "pause" in script
    script.encode("ascii")                                # cmd reads it without surprises


def test_both_version_numbers_match():
    toml = (Path(__file__).parent.parent / "pyproject.toml").read_text()
    assert re.search(r'^version = "([^"]+)"', toml, re.M).group(1) == __version__


def test_a_version_pushed_a_minute_ago_is_seen_at_once(monkeypatch):
    # the plain file address is cached for 5 minutes; GitHub's API isn't
    monkeypatch.delenv("TLAV_VERSION_URL", raising=False)
    monkeypatch.delenv("TLAV_SOURCE", raising=False)
    sha = "a" * 40
    seen = []

    def fetch(url, timeout, accept=None):
        seen.append(url)
        if url.endswith("/commits/main"):
            return '{"sha": "%s"}' % sha
        if "/contents/" in url:
            return '__version__ = "9.9.9"\n'
        return '__version__ = "0.0.1"\n'                  # the cached file: old
    monkeypatch.setattr(update, "_fetch", fetch)
    update._found["sha"] = None
    assert update.latest_version() == "9.9.9"
    assert update.source() == f"https://github.com/ArhaanDev24/Tlav/archive/{sha}.zip"   # exactly that version
    assert update.source() in update._pip_cmd()


def test_when_the_api_says_no_the_file_still_answers(monkeypatch):
    import urllib.error
    monkeypatch.delenv("TLAV_VERSION_URL", raising=False)
    seen = []

    def fetch(url, timeout, accept=None):
        seen.append(url)
        if "api.github.com" in url:
            raise urllib.error.HTTPError(url, 403, "rate limited", {}, None)
        return '__version__ = "1.2.3"\n'
    monkeypatch.setattr(update, "_fetch", fetch)
    update._found["sha"] = None
    assert update.latest_version() == "1.2.3" and "?t=" in seen[-1]     # a fresh address skips the cache
    assert update.source() == update.SOURCE

    def offline(url, timeout, accept=None):
        raise OSError("offline")
    monkeypatch.setattr(update, "_fetch", offline)
    assert update.latest_version() is None


def test_a_pip_install_is_told_about_a_new_version(monkeypatch, capsys):
    monkeypatch.delenv("TLAV_NO_AUTO_UPDATE", raising=False)
    monkeypatch.delenv("TLAV_NO_UPDATE_CHECK", raising=False)
    monkeypatch.delenv(update.JUST_UPDATED, raising=False)
    monkeypatch.setattr(update, "installed_by_installer", lambda: False)
    monkeypatch.setattr(update, "latest_version", lambda timeout: "99.0.0")
    monkeypatch.setattr(update, "install_latest", lambda **k: pytest.fail("can't replace a pip install"))
    update.auto_update(["setup"])
    assert "99.0.0 is out" in capsys.readouterr().out


def test_every_version_says_what_it_added():
    # a release without a line here would update people silently: add one to tlav/data/whats_new.json
    news = dict(update.whats_new())
    assert __version__ in news and all(len(i) < 160 for items in news.values() for i in items)


def test_after_an_update_people_see_what_is_new_since_their_version(monkeypatch, capsys):
    monkeypatch.setenv(update.JUST_UPDATED, "0.11.1")
    monkeypatch.setattr(update, "latest_version", lambda timeout: pytest.fail("no second update check"))
    update.auto_update(["setup"])
    out = capsys.readouterr().out
    assert "What's new" in out and "Tailscale" in out and "quality after compression" not in out   # 0.11.1 they had
    assert update.os.environ[update.JUST_UPDATED] == "1"          # programs it starts don't repeat it
    update.auto_update(["setup"])
    assert "What's new" not in capsys.readouterr().out


def test_whats_new_lists_versions_newest_first_within_range():
    vs = [v for v, _ in update.whats_new(since="0.10.0", upto="0.11.1")]
    assert vs == ["0.11.1", "0.11.0", "0.10.2", "0.10.1"]
    assert update.whats_new(since=__version__) == []
