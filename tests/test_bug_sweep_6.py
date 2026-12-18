"""Regression tests for the sixth whole-codebase bug hunt (0.13.6)."""
import json
import os
import stat
import threading

import pytest

from tlav import cluster, compress, config, hardware, hub, pack, remove, runtime, server, service, switcher, update

_ENSURE = switcher.ensure        # the real one (tests otherwise never start the helper)


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("TLAV_HOME", str(tmp_path))
    return tmp_path


# ---- the model menu's helper

def test_the_helper_never_stops_itself(home, monkeypatch):
    """Opened to the network, picking a picture model made the helper call ensure("127.0.0.1"), which
    stopped "the other helper" by its pid: its own. The chat was gone and nothing started."""
    ended = []
    monkeypatch.setattr(server, "_end", lambda pid: ended.append(pid))
    monkeypatch.setattr(server, "pid_alive", lambda pid: True)
    monkeypatch.setattr(switcher, "_answers", lambda port, bound=None: True)
    config.save_state(switch_pid=os.getpid(), switch_port=8970, switch_host="0.0.0.0")
    assert _ENSURE("127.0.0.1") == {"port": 8970, "key": True}
    switcher.stop()
    assert ended == []


def test_back_to_the_chat_where_it_was_opened(home, monkeypatch):
    """A picture page in between ran on 127.0.0.1: the chat came back closed to the phones it was open to."""
    from tlav import cli
    models = home / "models"
    models.mkdir()
    (models / "Alpha-Q4_K_M.gguf").write_bytes(b"GGUF" + b"\0" * 2048)
    config.save_state(chat_host="0.0.0.0", server_host="127.0.0.1", studio_running=None,
                      server_url="http://127.0.0.1:8080")
    hosts = []
    monkeypatch.setattr(cli, "_local_hw", lambda: type("HW", (), {"ram_total_gb": 16})())
    monkeypatch.setattr(cli, "_activate_file", lambda f: None)
    monkeypatch.setattr(cli, "_start_active", lambda port, host="127.0.0.1": hosts.append(host))
    sw = switcher.Switch()
    sw._run(next(m for m in cli._chat_models()), "Alpha")
    assert hosts == ["0.0.0.0"]


def test_a_page_on_port_80_with_the_same_name_gets_in_and_others_dont():
    assert switcher._web_origin("http://192.168.1.20", "192.168.1.20:8970")
    assert switcher._web_origin("https://box.tail1234.ts.net", "box.tail1234.ts.net:8970")
    assert not switcher._web_origin("https://evil.example", "192.168.1.20:8970")
    assert not switcher._web_origin("ftp://192.168.1.20", "192.168.1.20:8970")


# ---- smaller fixes

def test_the_ssh_tunnel_names_a_server_port_that_isnt_22(monkeypatch):
    monkeypatch.setenv("SSH_CONNECTION", "1.2.3.4 50000 10.0.0.5 2222")
    assert server.ssh_tunnel(8080).startswith("ssh -p 2222 -L 8080:127.0.0.1:8080 ")
    monkeypatch.setenv("SSH_CONNECTION", "1.2.3.4 50000 10.0.0.5 22")
    assert server.ssh_tunnel(8080).startswith("ssh -L 8080:")


def test_generic_picture_part_names_get_the_models_name():
    assert hub.mmproj_local_name("ggml-org/gemma-3-4b-it-GGUF", "mmproj-model-f16.gguf") == "mmproj-gemma-3-4b-it-f16.gguf"
    assert hub.mmproj_local_name("unsloth/x-GGUF", "mmproj-F16.gguf") == "mmproj-x-F16.gguf"
    # "mmproj" in the middle: it gets it in front, so it is never listed as a chat model
    assert hub.mmproj_local_name("a/llava-GGUF", "llava-v1.5-7b-mmproj-q4.gguf").startswith("mmproj-")
    named = "mmproj-google_medgemma-4b-it-f16.gguf"
    assert hub.mmproj_local_name("bartowski/google_medgemma-4b-it-GGUF", named) == named


def test_saves_from_several_threads_never_lose_or_break_the_state(home):
    errors = []

    def save(k):
        try:
            for i in range(25):
                config.save_state(**{f"k{k}": i})
        except Exception as e:  # noqa: BLE001
            errors.append(e)
    ts = [threading.Thread(target=save, args=(k,)) for k in range(6)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    st = json.loads((home / "state.json").read_text())
    assert not errors and all(st[f"k{k}"] == 24 for k in range(6))
    assert not list(home.glob(".state.*.tmp"))


def test_a_helper_never_moves_onto_another_with_the_same_name(home, monkeypatch):
    """Two Raspberry Pis are both called raspberrypi: the one that was down was 'found' at the other's
    address, so --rpc listed one computer twice and the saved list kept it."""
    saved = [{"endpoint": "192.168.1.20:50052", "hostname": "raspberrypi"},
             {"endpoint": "192.168.1.21:50052", "hostname": "raspberrypi"}]
    monkeypatch.setattr(cluster, "saved_workers", lambda: [dict(w) for w in saved])
    monkeypatch.setattr(cluster, "save_workers", lambda ws: None)
    monkeypatch.setattr(cluster, "reachable", lambda w: 1.0)
    monkeypatch.setattr(cluster, "scan", lambda **kw: [{"endpoint": "192.168.1.20:50052", "hostname": "raspberrypi"}])
    down = [saved[1]]               # .21 is stopped (tlav passes only the helpers that are down)
    assert cluster.relocate(down) == {}
    # the router gave the stopped one a new address: it is found there
    monkeypatch.setattr(cluster, "scan", lambda **kw: [{"endpoint": "192.168.1.20:50052", "hostname": "raspberrypi"},
                                                       {"endpoint": "192.168.1.35:50052", "hostname": "raspberrypi"}])
    assert cluster.relocate(down) == {"192.168.1.21:50052": "192.168.1.35:50052"}


def test_compressing_never_reuses_or_deletes_a_downloaded_file(tmp_path, monkeypatch):
    """{model}-{quant}.gguf is how unsloth and bartowski name ready-made files: compress took the model
    in use for its own result and could delete it as the worse variant."""
    src = tmp_path / "Qwen3-4B-BF16.gguf"
    src.write_bytes(b"GGUF" + b"\0" * 100)
    mine = tmp_path / "Qwen3-4B-Q4_K_M.gguf"
    mine.write_bytes(b"GGUF downloaded")
    monkeypatch.setattr(runtime, "require", lambda tool: "/bin/quantize")

    def made(cmd, log, on_text=None):
        open(cmd[-3], "wb").write(b"GGUF" + b"\1" * 64)
        return compress.subprocess.CompletedProcess(cmd, 0)
    monkeypatch.setattr(compress, "_stream", made)
    out = compress.quantize(src, "Q4_K_M", 2)
    assert out != mine and "-tlav-" in out.name and mine.read_bytes() == b"GGUF downloaded"


def test_uninstall_knows_the_keepers_files():
    assert {"engine.pid", "engine.exit", "keeper.log"} <= set(remove.OWN_ENTRIES)


@pytest.mark.skipif(os.name == "nt", reason="file modes")
def test_service_files_are_this_users_only(tmp_path):
    p = tmp_path / "tlav-server.service"
    p.write_text("old")
    os.chmod(p, 0o644)
    service._write_private(p, "Environment=HF_TOKEN=hf_secret\n")
    assert stat.S_IMODE(p.stat().st_mode) == 0o600 and "hf_secret" in p.read_text()


def test_the_windows_startup_task_runs_forever_and_on_battery():
    xml = service.windows_task_xml([r"C:\Program Files\Python\python.exe", "-m", "tlav", "run", "--detach"])
    assert "<ExecutionTimeLimit>PT0S</ExecutionTimeLimit>" in xml
    assert "<DisallowStartIfOnBatteries>false</DisallowStartIfOnBatteries>" in xml
    assert "<StopIfGoingOnBatteries>false</StopIfGoingOnBatteries>" in xml
    assert "<LogonTrigger>" in xml and "-m tlav run --detach" in xml
    assert "<Command>C:\\Program Files\\Python\\python.exe</Command>" in xml


def test_the_offline_installer_keeps_an_apostrophe_in_the_path():
    assert "replace(\"'\", \"''\")" in pack.INSTALL_PY
    compile(pack.INSTALL_PY, "install.py", "exec")


def test_a_broken_nvidia_driver_message_is_no_card(monkeypatch):
    monkeypatch.setattr(hardware, "_NVIDIA", None)
    monkeypatch.setattr(hardware.shutil, "which", lambda name: "/usr/bin/nvidia-smi")
    monkeypatch.setattr(hardware, "_run", lambda cmd, *a, **k: "NVIDIA-SMI has failed because it couldn't "
                        "communicate with the NVIDIA driver. Make sure that the latest NVIDIA driver is installed.")
    assert hardware._nvidia_cards() == []
    monkeypatch.setattr(hardware, "_NVIDIA", None)
    monkeypatch.setattr(hardware, "_run", lambda cmd, *a, **k: "NVIDIA GeForce RTX 3060, 12288\n")
    assert hardware._nvidia_cards() == [("NVIDIA GeForce RTX 3060", 12.0)]
    monkeypatch.setattr(hardware, "_NVIDIA", None)


@pytest.mark.skipif(os.name == "nt", reason="a stand-in vswhere")
def test_visual_studio_build_tools_count_as_a_compiler(tmp_path, monkeypatch):
    inst = tmp_path / "Microsoft Visual Studio" / "Installer"
    inst.mkdir(parents=True)
    vswhere = inst / "vswhere.exe"
    vswhere.write_text("#!/bin/sh\necho 'C:\\BuildTools'\n")
    vswhere.chmod(0o755)
    monkeypatch.setenv("ProgramFiles(x86)", str(tmp_path))
    assert runtime._vs_build_tools()
    vswhere.write_text("#!/bin/sh\nexit 0\n")
    assert not runtime._vs_build_tools()


def test_the_windows_update_window_keeps_a_non_english_user_folder():
    script = update.windows_script(r"C:\Users\José\AppData\Python\python.exe", "tlav")
    assert "chcp 65001" in script and "José" in script
    script.encode("utf-8")
