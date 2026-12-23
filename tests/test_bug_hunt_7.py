"""The deep bug hunt of 0.21.5: each of these failed on the code before it."""
import os
import re
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from tlav import apps, cli, cluster, config, gguf, hub, remove, server, service


# ---------------------------------------------------------------- never someone else's files

def test_an_empty_tlav_home_is_the_usual_one(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path / "me"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "me"))
    monkeypatch.setenv("TLAV_HOME", "")
    monkeypatch.chdir(tmp_path)
    assert config.home() == tmp_path / "me" / ".tlav" == remove._home()


def _uninstall(monkeypatch):
    monkeypatch.setattr(remove, "_remove_services", lambda: [])
    monkeypatch.setattr(remove, "_windows_path_cleanup", lambda *a: False)
    monkeypatch.setattr(remove, "_launcher", lambda: None)
    monkeypatch.setattr(server, "stop", lambda: False)
    return remove.uninstall()


def test_uninstall_leaves_a_folder_that_was_never_tlavs(monkeypatch, tmp_path):
    work = tmp_path / "project"
    for d in ("models", "bin", "web"):
        (work / d).mkdir(parents=True)
        (work / d / "mine.txt").write_text("my work")
    monkeypatch.setenv("TLAV_HOME", str(work))
    notes = _uninstall(monkeypatch)
    assert all((work / d / "mine.txt").exists() for d in ("models", "bin", "web"))
    assert any("isn't Tlav's" in n for n in notes)


def test_uninstall_still_empties_a_folder_that_is(monkeypatch, tmp_path):
    monkeypatch.setenv("TLAV_HOME", str(tmp_path / "t"))
    config.save_state(purpose="everyday")
    (config.models_dir() / "a.gguf").write_bytes(b"GGUF")
    _uninstall(monkeypatch)
    assert not (tmp_path / "t").exists()


@pytest.fixture
def two_sizes(monkeypatch, tmp_path):
    monkeypatch.setenv("TLAV_HOME", str(tmp_path / "t"))
    d = config.models_dir()
    for n in ("Qwen_Qwen3.5-9B-Q4_K_M.gguf", "Qwen_Qwen3.5-9B-Q8_0.gguf", "mmproj-Qwen_Qwen3.5-9B-f16.gguf"):
        (d / n).write_bytes(b"GGUF" * 100)
    return d


def test_both_sizes_of_a_model_have_the_picture_part(two_sizes):
    files = remove.model_files()
    assert len(files) == 2 and all([e.name for e in f.extras] == ["mmproj-Qwen_Qwen3.5-9B-f16.gguf"] for f in files)
    assert sum(f.size for f in files) == 1200                       # and it is counted once


def test_deleting_one_size_keeps_the_picture_part_for_the_other(two_sizes):
    proj = two_sizes / "mmproj-Qwen_Qwen3.5-9B-f16.gguf"
    a, b = remove.model_files()
    assert remove.delete_models([a]) == 400 and proj.exists() and b.path.exists()
    assert remove.delete_models(remove.model_files()) == 800 and not proj.exists()


def test_a_changed_copy_doesnt_take_the_originals_picture_part(two_sizes):
    (two_sizes / "Qwen_Qwen3.5-9B-abliterated-Q4_K_M.gguf").write_bytes(b"GGUF")
    copy = next(f for f in remove.model_files() if "abliterated" in f.path.name)
    assert copy.extras == []


@pytest.mark.parametrize("what", ["uninstall", "delete"])
def test_a_model_that_is_still_loading_is_stopped_too(monkeypatch, two_sizes, what):
    stopped = []
    monkeypatch.setattr(server, "status", lambda: {"running": False})
    path = two_sizes / "Qwen_Qwen3.5-9B-Q8_0.gguf"
    config.save_state(active={"path": str(path), "settings": {}, "plan": {}}, mode="chat")
    if what == "uninstall":
        monkeypatch.setattr(remove, "_remove_services", lambda: [])
        monkeypatch.setattr(remove, "_launcher", lambda: None)
        monkeypatch.setattr(server, "stop", lambda: stopped.append(1) or True)
        remove.uninstall()
    else:
        monkeypatch.setattr(server, "stop", lambda: stopped.append(1) or True)
        remove.delete_models([f for f in remove.model_files() if f.path == path])
    assert stopped


# ---------------------------------------------------------------- helpers and starting at login

def test_a_helper_started_before_the_network_waits_for_it(monkeypatch):
    ips = ["127.0.0.1", "127.0.0.1", "192.168.1.7"]
    monkeypatch.setattr(cluster, "lan_ip", lambda: ips.pop(0) if len(ips) > 1 else ips[0])
    waits = []
    monkeypatch.setattr(cluster.time, "sleep", lambda s: waits.append(s))
    monkeypatch.setattr(cluster.sys, "stdin", SimpleNamespace(isatty=lambda: False))
    assert cluster._wait_for_network(None, False) == "192.168.1.7" and len(waits) == 2


def test_a_helper_moves_only_when_its_address_is_gone(monkeypatch):
    monkeypatch.setattr(cluster, "lan_ip", lambda: "10.8.0.2")           # a VPN came up: the old one still works
    assert cluster._new_address("127.0.0.1") is None or cluster._new_address("127.0.0.1") == "10.8.0.2"
    monkeypatch.setattr(cluster, "_mine", lambda ip: True)
    assert cluster._new_address("192.168.1.7") is None
    monkeypatch.setattr(cluster, "_mine", lambda ip: False)
    assert cluster._new_address("192.168.1.7") == "10.8.0.2"
    monkeypatch.setattr(cluster, "lan_ip", lambda: "127.0.0.1")           # the Wi-Fi is off for a moment: stay
    assert cluster._new_address("192.168.1.7") is None


def test_installing_the_service_again_restarts_it(monkeypatch, tmp_path):
    ran = []
    monkeypatch.setattr(service.platform, "system", lambda: "Linux")
    monkeypatch.setattr(service, "_paths", lambda role: {"Linux": tmp_path / f"tlav-{role}.service"})
    monkeypatch.setattr(service.subprocess, "run", lambda cmd, **k: ran.append(cmd[2:]) or SimpleNamespace(returncode=0))
    service.install("server", "127.0.0.1", 9999)
    assert ["restart", "tlav-server.service"] in ran and ["enable", "tlav-server.service"] in ran


def test_the_workers_port_is_passed_on(monkeypatch, tmp_path):
    got = []
    monkeypatch.setattr(service, "install", lambda role, **k: got.append((role, k)) or "ok")
    parse = cli.build_parser().parse_args
    cli.cmd_service(parse(["service", "install", "--worker", "--port", "50099"]))
    assert got[0][1]["port"] == 50099
    assert "50099" in service._command("worker", None, 50099) and "--port" not in service._command("worker", None, None)


def test_a_percent_sign_in_a_folder_is_a_letter_to_systemd(monkeypatch):
    monkeypatch.setenv("TLAV_HOME", "/home/me/100%data")
    unit = service.systemd_unit("server", ["/home/me/100%data/venv/bin/python", "-m", "tlav", "$HOME"])
    assert "ExecStart=/home/me/100%%data/venv/bin/python -m tlav $$HOME" in unit
    assert "Environment=TLAV_HOME=/home/me/100%%data" in unit


# ---------------------------------------------------------------- downloads and apps

def test_file_names_with_spaces_and_accents_can_be_downloaded(monkeypatch):
    seen = []

    def urlopen(req, timeout=0):
        seen.append(req.full_url)
        raise OSError("enough")
    monkeypatch.setattr(hub.urllib.request, "urlopen", urlopen)
    hub.file_size("a/b", "Mon modèle Q4.gguf")
    hub.published("a/b", "mes fichiers/Mon modèle.gguf")
    monkeypatch.setattr(hub, "_open", lambda req, t: seen.append(req.full_url) or (_ for _ in ()).throw(OSError("enough")))
    with pytest.raises(OSError):
        hub._download_once("a/b", "Mon modèle Q4.gguf", Path(os.devnull), True)
    try:
        gguf.read_remote("a/b", "Mon modèle Q4.gguf")
    except Exception:  # noqa: BLE001
        pass
    assert len(seen) >= 3 and all(re.fullmatch(r"[\x21-\x7e]+", u) for u in seen), seen
    assert "Mon%20mod%C3%A8le%20Q4.gguf" in seen[0] and "/mes%20fichiers" in seen[1]


def test_stopping_one_app_never_loses_another_that_starts(monkeypatch, tmp_path):
    monkeypatch.setenv("TLAV_HOME", str(tmp_path / "t"))
    apps._save({"old": {"pid": 1}})
    load = apps._load
    monkeypatch.setattr(apps, "_load", lambda: (load(), time.sleep(0.15))[0])       # read... and a slow moment

    def begin():
        with config.file_lock("apps.lock", wait=30, stale=30):
            data = load()
            data["new"] = {"pid": 2}
            apps._save(data)
    t = threading.Thread(target=apps._forget, args=("old",))
    t.start()
    time.sleep(0.05)
    begin()
    t.join()
    assert load() == {"new": {"pid": 2}}


def test_forgetting_never_drops_a_newer_start_of_the_same_app(monkeypatch, tmp_path):
    monkeypatch.setenv("TLAV_HOME", str(tmp_path / "t"))
    apps._save({"a": {"pid": 22}})
    apps._forget("a", pid=11)
    assert apps._load() == {"a": {"pid": 22}}


def test_an_engine_download_survives_a_hiccup(monkeypatch, tmp_path):
    from tlav import runtime
    import urllib.error
    tries = []

    def once(url, dest, what):
        tries.append(1)
        if len(tries) < 3:
            raise ConnectionError("dropped")
        dest.write_text("engine")
    monkeypatch.setattr(runtime, "_fetch_once", once, raising=False)
    monkeypatch.setattr(time, "sleep", lambda s: None)
    runtime._fetch("http://127.0.0.1:9/x", tmp_path / "e", "AI engine")
    assert len(tries) == 3 and (tmp_path / "e").exists()
    tries.clear()

    def missing(*a):
        tries.append(1)
        raise urllib.error.HTTPError("u", 404, "no", {}, None)
    monkeypatch.setattr(runtime, "_fetch_once", missing, raising=False)
    with pytest.raises(urllib.error.HTTPError):
        runtime._fetch("http://127.0.0.1:9/x", tmp_path / "f", "AI engine")
    assert len(tries) == 1                               # there is none: asking again doesn't help


def test_uninstall_says_so_when_it_removes_nothing(monkeypatch, tmp_path):
    (tmp_path / "models").mkdir()
    monkeypatch.setenv("TLAV_HOME", str(tmp_path))
    with pytest.raises(SystemExit, match="nothing was removed"):
        cli.cmd_uninstall(SimpleNamespace(yes=True, keep_models=False))


# ---------------------------------------------------------------- the chat and going online

def _chat(monkeypatch, answers):
    from tlav import chat
    asked = []

    def stream(url, prompt, temperature, budget, think, on_text):
        asked.append((temperature, [dict(m) for m in prompt]))
        a = chat.Answer()
        a.text, a.finished, a.seconds = answers.pop(0), True, 1.0
        return a
    monkeypatch.setattr(chat, "stream", stream)
    return chat.Chat("http://127.0.0.1:9", {"model": "m", "ctx": 8192}), asked


def test_an_empty_answer_is_asked_again_and_never_passed_over(monkeypatch, capsys):
    c, asked = _chat(monkeypatch, ["", "Canberra."])
    c.temperature = 0.2
    c.ask("Capital of Australia?")
    assert len(asked) == 2 and asked[1][0] >= 0.7 and asked[1][1][-1] == asked[0][1][-1]
    assert [m["content"] for m in c.messages if m["role"] != "system"] == ["Capital of Australia?", "Canberra."]
    c, asked = _chat(monkeypatch, ["", ""])
    capsys.readouterr()
    c.ask("Capital of Australia?")
    out = capsys.readouterr().out
    assert len(asked) == 2 and "gave no answer" in out and "0 tokens" not in out
    assert not [m for m in c.messages if m["role"] != "system"]


@pytest.mark.parametrize("q,lang", [("capital of Australia", "en"), ("\u092d\u093e\u0930\u0924 \u0915\u0940 \u0930\u093e\u091c\u0927\u093e\u0928\u0940", "hi"), ("\u6771\u4eac\u30bf\u30ef\u30fc", "ja"),
                                    ("\u6fb3\u5927\u5229\u4e9a", "zh"), ("caf\u00e9 \u00e0 Paris", "en")])
def test_wikipedia_is_asked_in_the_questions_language(monkeypatch, q, lang):
    from tlav import online
    seen = []
    monkeypatch.setattr(online, "_get_json", lambda url: seen.append(url) or {"query": {"search": [{"title": "A b"}]}})
    assert online._wikipedia(q, 3)[0]["url"] == f"https://{lang}.wikipedia.org/wiki/A_b" and f"//{lang}." in seen[0]


def test_saving_never_replaces_another_chat(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("TLAV_HOME", str(tmp_path / "t"))
    c, _ = _chat(monkeypatch, [])
    say = lambda text: [{"role": "user", "content": text}, {"role": "assistant", "content": "ok"}]  # noqa: E731
    c.messages = say("Rome")
    c.command("save", "trip")
    c.messages += say("and Naples")
    c.command("save", "trip")                                  # the same chat, further on: updated
    assert len(list(c.chats_dir().glob("trip*.json"))) == 1
    c.command("new", "")
    c.messages = say("Paris")
    c.command("save", "trip")
    assert "trip-2" in capsys.readouterr().out
    assert c.load("trip") and c.messages[2]["content"] == "and Naples"
    assert c.load("trip-2") and c.messages[0]["content"] == "Paris"
    c.command("load", "trip")
    c.messages += say("and Pisa")
    c.command("save", "")                                      # opened under a name: saved there again
    assert c.load("trip") and len(c.messages) == 6
    c.command("save", "last")
    c.autosave()
    assert len(list(c.chats_dir().glob("chat-*.json"))) == 1    # not where Tlav's own copy would replace it


@pytest.mark.parametrize("why", [RuntimeError("damaged"), KeyboardInterrupt(), SystemExit("no memory")])
def test_a_model_that_cant_start_leaves_the_old_one_set_up(monkeypatch, two_sizes, capsys, why):
    old, new = (next(f for f in remove.model_files() if s in f.path.name) for s in ("Q4", "Q8"))
    config.save_state(active={"path": str(old.path), "settings": {}, "plan": {}}, mode="chat")
    monkeypatch.setattr(cli, "_activate_file", lambda f: config.save_state(active={"path": str(f.path), "settings": {}, "plan": {}}) and None)

    def start(*a, **k):
        raise why
    monkeypatch.setattr(cli, "_start_active", start)
    with pytest.raises(type(why)):
        cli._use_file(new)
    assert config.load_state()["active"]["path"] == str(old.path) and "is your model again" in capsys.readouterr().out


def test_a_far_helper_started_at_login_gets_to_wait(monkeypatch):
    from tlav import remote, runtime
    ran = []
    monkeypatch.setattr(remote, "private_ip", lambda *a: None)
    monkeypatch.setattr(runtime, "find", lambda t: "/x/" + t)
    monkeypatch.setattr(cluster, "run_worker", lambda **k: ran.append(k["far"]))
    args = cli.build_parser().parse_args(["worker", "--remote"])
    monkeypatch.setattr(cli.sys, "stdin", SimpleNamespace(isatty=lambda: False))
    cli.cmd_worker(args)
    assert ran == [True]
    monkeypatch.setattr(cli.sys, "stdin", SimpleNamespace(isatty=lambda: True))
    with pytest.raises(RuntimeError):                      # a person is told what to do
        cli.cmd_worker(args)


def test_a_helper_that_stays_away_doesnt_close_the_chat(monkeypatch, capsys):
    import urllib.error
    from tlav import chat

    def gone(*a, **k):
        raise urllib.error.URLError("refused")

    def restart():
        sys.exit("Cluster worker(s) not reachable: 192.0.2.2:50052. Start `tlav worker` there first.")
    monkeypatch.setattr(chat, "stream", gone)
    monkeypatch.setattr(chat.server, "healthy", lambda url: False)
    c = chat.Chat("http://127.0.0.1:9", {"model": "m", "ctx": 8192, "where": "2 computers"}, restart=restart)
    c.messages = [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}]
    c.ask("And now?")                                       # (it ended the whole program, conversation and all)
    out = capsys.readouterr().out
    assert "192.0.2.2:50052. Start `tlav worker` there first" in out and len(c.messages) == 2


# ---------------------------------------------------------------- packing, LLIB

def test_packing_never_touches_a_folder_of_your_own(monkeypatch, tmp_path):
    from tlav import pack
    monkeypatch.setenv("TLAV_HOME", str(tmp_path / "t"))
    d = tmp_path / "stuff"
    (d / "engine").mkdir(parents=True)
    (d / "engine" / "thesis.txt").write_text("mine")
    with pytest.raises(RuntimeError, match="engine"):
        pack.pack(d, with_model=False, say=lambda t: None)
    assert (d / "engine" / "thesis.txt").read_text() == "mine" and len(list(d.iterdir())) == 1      # nothing added either
    e = tmp_path / "scripts"
    e.mkdir()
    (e / "install.py").write_text("my own")
    with pytest.raises(RuntimeError, match="install.py"):
        pack.pack(e, with_model=False, say=lambda t: None)
    assert (e / "install.py").read_text() == "my own"


def test_a_pack_that_was_interrupted_can_be_made_again(monkeypatch, tmp_path):
    from tlav import pack
    monkeypatch.setenv("TLAV_HOME", str(tmp_path / "t"))
    for _ in range(2):                                      # no engine here: it stops halfway, both times for that reason
        with pytest.raises(RuntimeError, match="no AI engine yet"):
            pack.pack(tmp_path / "usb", with_model=False, say=lambda t: None)


def test_llib_app_says_why_a_model_cant_start(monkeypatch, tmp_path):
    from tlav.llib import app
    monkeypatch.setenv("TLAV_HOME", str(tmp_path / "t"))
    config.save_state(active={"path": "/old.gguf", "settings": {}, "plan": {}}, mode="chat")
    f = SimpleNamespace(path=tmp_path / "x-tlav-llib-Q4_K_M.gguf", name="x-tlav-llib-Q4_K_M.gguf", size=1)
    monkeypatch.setattr(cli, "_chat_models", lambda *a, **k: [f])
    monkeypatch.setattr(cli, "_usual_helpers", lambda f: [])
    monkeypatch.setattr(cli, "_activate_file", lambda f, *a: config.save_state(active={"path": str(f.path)}))

    def start(*a):
        if config.load_state()["active"]["path"] != "/old.gguf":
            sys.exit("The model couldn't start: not enough memory")
    monkeypatch.setattr(cli, "_start_active", start)
    with pytest.raises(RuntimeError, match="not enough memory.*The model you had is back"):     # (the page got no answer at all)
        app.use_model(f.path.name)
    assert config.load_state()["active"]["path"] == "/old.gguf"


def test_llib_tools_are_repaired_after_an_interrupted_first_setup(monkeypatch, tmp_path):
    from tlav.llib import env
    monkeypatch.setenv("TLAV_HOME", str(tmp_path / "t"))
    monkeypatch.setattr(env, "llama_source", lambda: tmp_path)
    monkeypatch.setattr(env, "find_python", lambda: sys.executable)
    monkeypatch.setattr(env, "_pip", lambda *a: None)
    py = env.venv_python()
    py.parent.mkdir(parents=True)
    py.write_text("")                                       # Ctrl+C while it was made: a Python, but no pip
    made = []
    real = env.subprocess.run

    def run(cmd, **k):
        if "venv" in cmd:
            made.append(cmd)
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        return SimpleNamespace(returncode=0 if made else 1, stdout="", stderr="") if "pip" in cmd else real(cmd, **k)
    monkeypatch.setattr(env.subprocess, "run", run)
    env.ensure(say=lambda t: None)
    assert len(made) == 1 and env.ready()


def test_training_learns_every_answer_of_a_chat(monkeypatch):
    import importlib.util
    from unittest import mock
    fake = {n: mock.MagicMock() for n in ("torch", "torch.distributed", "peft", "transformers")}
    with mock.patch.dict(sys.modules, fake):
        spec = importlib.util.spec_from_file_location("tw", Path(cli.__file__).parent / "llib" / "train_worker.py")
        tw = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(tw)

    class Tok:
        chat_template = None

        def __call__(self, text, add_special_tokens=False):
            return {"input_ids": [ord(c) for c in text]}
    msgs = [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"},
            {"role": "user", "content": "Name?"}, {"role": "assistant", "content": "Tlav"}]
    ids, labels = tw.encode(Tok(), {"messages": msgs}, 512)
    assert len(ids) == len(labels) and "".join(chr(x) for x in labels if x != -100) == "Hello\nTlav\n"
    ids, labels = tw.encode(Tok(), {"messages": msgs[:2]}, 512)       # one question, one answer: as before
    assert "".join(chr(x) for x in labels if x != -100) == "Hello\n" and labels[:4] == [-100] * 4


def test_llib_app_takes_c_sharp_and_many_long_names():
    from tlav.llib import app
    picks = ",".join(f"c#{i}=some-owner-name/a-rather-long-model-name-for-a-skill-{i}-0.5b-instruct" for i in range(6))
    assert app.argv_for("build", {"family": "Qwen/Qwen2.5-0.5B-Instruct", "picks": picks})[-1] == picks
    for bad in ("--model", "a\nb", "x;y", "$(id)"):
        with pytest.raises(ValueError):
            app.argv_for("build", {"skills": bad})


def test_starting_a_chat_leaves_llibs_quiz_running(monkeypatch, tmp_path):
    monkeypatch.setenv("TLAV_HOME", str(tmp_path / "t"))
    ended = []
    monkeypatch.setattr(server, "_strays", lambda skip=None: [4242, 4343])
    monkeypatch.setattr(server, "_end", ended.append)
    config.save_state(llib_check=[4242, os.getpid()])
    server.stop()
    assert ended == [4343]
    monkeypatch.setattr(server, "pid_alive", lambda pid: False)       # LLIB itself is gone: its engine is a leftover
    server.stop()
    assert ended == [4343, 4242, 4343]
