"""A computer whose AI engine has no cluster support (no --rpc) is told so, with how to fix it,
instead of failing at load time with a message about mismatched builds (a field report)."""
import types

import pytest

from tlav import cli, runtime, server


def _engine(monkeypatch, help_text, llamafile=False):
    monkeypatch.setattr(runtime, "find", lambda t: "/fake/" + t)
    monkeypatch.setattr(runtime, "is_llamafile", lambda: llamafile)
    monkeypatch.setattr(runtime, "help_text", lambda t: help_text)


def test_leads_a_cluster_only_when_the_engine_knows_rpc(monkeypatch):
    _engine(monkeypatch, "  --rpc SERVERS   comma separated list of RPC servers\n  --port N")
    assert runtime.can_lead_cluster()
    _engine(monkeypatch, "  --port N\n  --threads N")
    assert not runtime.can_lead_cluster(), "an engine built without cluster support"
    _engine(monkeypatch, "  --rpc SERVERS", llamafile=True)
    assert not runtime.can_lead_cluster(), "the universal engine never leads a cluster"
    monkeypatch.setattr(runtime, "find", lambda t: None)
    assert not runtime.can_lead_cluster(), "no engine at all"


@pytest.mark.parametrize("os_name, needle", [
    ("Linux", "sudo apt install build-essential"),
    ("Windows", "Visual Studio Build Tools"),
    ("macOS", "xcode-select --install"),
])
def test_the_fix_names_the_compiler_and_the_build_command(monkeypatch, os_name, needle):
    monkeypatch.setattr(runtime, "is_llamafile", lambda: False)
    hw = types.SimpleNamespace(os_name=os_name, arch="x86_64")
    monkeypatch.setattr(runtime, "old_mac_build_fits", lambda h: False)
    msg = runtime.no_cluster_help(hw)
    assert needle in msg and "tlav install-runtime --source" in msg
    assert "same AI engine build" in msg


def test_old_macs_get_their_own_engine_instead(monkeypatch):
    monkeypatch.setattr(runtime, "is_llamafile", lambda: True)
    monkeypatch.setattr(runtime, "old_mac_build_fits", lambda h: True)
    msg = runtime.no_cluster_help(types.SimpleNamespace(os_name="macOS", arch="x86_64"))
    assert "tlav install-runtime" in msg and "--source" not in msg


def test_the_engine_log_from_the_report_gets_the_right_reason(tmp_path):
    log = tmp_path / "server.log"
    log.write_text("load_backend: loaded CPU backend\nerror: invalid argument: --rpc\n")
    reason = server.why_failed(str(log), 1)
    assert "made without cluster support" in reason
    assert "tlav doctor" in reason
    assert "same AI engine build" not in reason, "not the mismatched-builds advice"


def test_a_cluster_launch_stops_before_sending_layers(monkeypatch, tmp_path):
    """The launch says what's wrong before trying to start the engine with --rpc."""
    _engine(monkeypatch, "  --port N")
    started = []
    monkeypatch.setattr(server, "start", lambda *a, **k: started.append(a))
    monkeypatch.setattr(cli, "_local_hw", lambda: types.SimpleNamespace(os_name="Linux", arch="x86_64"))
    src = open(cli.__file__).read()
    i = src.index('if s.get("rpc") and not runtime.can_lead_cluster():')
    assert i < src.index("links = anim.Links("), "checked before the layers are sent"
    assert not started
