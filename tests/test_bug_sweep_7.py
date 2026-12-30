"""Bugs found by the sweep of the whole program after 0.23.0. Each test failed before its fix."""
import json
import os
import socket
import threading

import pytest

from tlav import config, server


@pytest.fixture
def not_http():
    """Another program on a port Tlav remembers, one that doesn't speak HTTP (an SSH server, say)."""
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    s.listen(8)

    def serve():
        while True:
            try:
                c, _ = s.accept()
            except OSError:
                return
            with c:
                c.settimeout(1)
                try:
                    c.recv(4096)
                    c.sendall(b"SSH-2.0-OpenSSH_9.6\r\n")
                except OSError:
                    pass
    threading.Thread(target=serve, daemon=True).start()
    yield s.getsockname()[1]
    s.close()


def test_another_program_on_a_remembered_port_is_no_crash(not_http):
    from tlav.hands import app
    url = f"http://127.0.0.1:{not_http}"
    assert server.get_json(url + "/ping") is None and server.healthy(url) is False
    config.save_state(hands_port=not_http)
    assert app.running_at() is None and app.quit_running() is False


@pytest.mark.parametrize("bad", ["x", -1, 99999999, [1], True])
def test_a_damaged_hands_port_counts_as_not_set(bad):
    from tlav.hands import app
    f = config.home() / "state.json"
    f.write_text(json.dumps({"hands_port": bad, "hands_mode": 7, "llib_check": "y"}))
    assert app.running_at() is None and app.quit_running() is False
    server.stop()


def test_settings_survive_a_moment_when_they_cant_be_read(monkeypatch):
    """Windows: a virus scanner has the file open. Reading fails for a moment; saving then must not start from nothing."""
    config.save_state(purpose="code", port=1234)
    real, left = config.Path.read_text, [3]

    def read_text(self, *a, **k):
        if self.name == "state.json" and left[0] > 0:
            left[0] -= 1
            raise PermissionError(13, "in use")
        return real(self, *a, **k)
    monkeypatch.setattr(config.Path, "read_text", read_text)
    config.save_state(mode="chat")
    assert config.load_state()["purpose"] == "code" and config.load_state()["port"] == 1234 and config.load_state()["mode"] == "chat"
    left[0] = 10 ** 9                         # never readable: say so, and leave the file alone
    with pytest.raises(OSError):
        config.save_state(mode="web")
    left[0] = 0
    assert config.load_state()["purpose"] == "code" and not [f for f in os.listdir(config.home()) if f.endswith((".tmp", ".lock"))]


@pytest.fixture
def web_server():
    import http.server

    class H(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _go(self):
            n = int(self.headers.get("Content-Length") or 0)
            self.rfile.read(n)
            data = json.dumps({"ok": 1, "choices": [{"message": {"content": "hi"}}]}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        do_GET = do_POST = _go
    s = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    yield s.server_address[1]
    s.shutdown()


def test_llib_reaches_its_own_computers_past_a_work_proxy(web_server, monkeypatch, tmp_path):
    from tlav.llib import check, cluster_train
    for k in ("HTTP_PROXY", "http_proxy"):
        monkeypatch.setenv(k, "http://127.0.0.1:9")              # a proxy that can't reach the home network
    for k in ("NO_PROXY", "no_proxy"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr("urllib.request._opener", None)
    assert check._ask(web_server, "hello", 5) == "hi"
    assert cluster_train._call(f"127.0.0.1:{web_server}", "/probe", None)["ok"] == 1
    h = cluster_train._Helper.__new__(cluster_train._Helper)
    h.token, h.halt = None, threading.Event()
    h._get(f"http://127.0.0.1:{web_server}/x", tmp_path / "x.bin")
    assert (tmp_path / "x.bin").exists()
    from tlav import online
    assert online._get_json(f"http://127.0.0.1:{web_server}/search", local=True)["ok"] == 1          # the person's own SearXNG


def test_uninstall_lists_everything_it_will_delete(tmp_path, monkeypatch):
    from tlav import remove, skills
    monkeypatch.setenv("TLAV_HOME", str(tmp_path / "home"))
    home = config.home()
    (home / "models").mkdir(exist_ok=True)
    config.save_state(purpose="code")
    skills.save("recipes", "my recipes", "Cook well.", replace=True)
    for name in remove.OWN_ENTRIES:
        p = home / name
        if not p.exists():
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("x")
    listed = {str(p) for _label, paths, _n in remove.plan() for p in paths}
    small = {"state.lock", "apps.lock", "flows.lock", ".updating", "engine.pid", "engine.exit"}                # numbers and marks of a moment
    assert [n for n in remove.OWN_ENTRIES if str(home / n) not in listed and n not in small] == []
    assert any("skills" in label.lower() for label, _p, _n in remove.plan())


@pytest.mark.parametrize("about", ['He said "hi" to me', '"Quoted"', "back\\slash", "a: b # c", "plain words", "it's 'fine'"])
def test_a_skills_description_stays_as_written(about):
    from tlav import skills
    skills.save("recipes", about, "Cook well.", replace=True)
    assert skills.get("recipes")["description"] == about
    skills.save("recipes", skills.get("recipes")["description"], "Cook better.", replace=True)
    assert skills.get("recipes")["description"] == about


def test_the_update_lock_is_gone_when_tlav_starts_again(monkeypatch):
    from tlav import ui, update
    seen = []
    monkeypatch.delenv(update.JUST_UPDATED, raising=False)
    monkeypatch.setattr(update, "disabled", lambda: False)
    monkeypatch.setattr(update, "installed_by_installer", lambda: True)
    monkeypatch.setattr(update, "latest_version", lambda timeout=2.0: "99.0.0")
    monkeypatch.setattr(update, "install_latest", lambda quiet=True: True)
    monkeypatch.setattr(update, "restart", lambda argv, old="": seen.append((config.home() / ".updating").exists()))
    if (config.home() / ".updating").exists():
        (config.home() / ".updating").unlink()
    for on in (True, False):
        monkeypatch.setattr(ui, "ON", on)
        update.auto_update([])
    assert seen == [False, False]


def test_an_odd_message_doesnt_silence_a_helper():
    import time
    from tlav import cluster
    assert cluster.parse(b"[" * 4000) is None
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    r = cluster.DiscoveryResponder({"hostname": "helper"}, port=port, bind="127.0.0.1")
    r.start()
    try:
        c = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        c.settimeout(3)
        for odd in (b"[" * 4000, b'{"a":' * 700, b"\xff\xfe", b""):
            c.sendto(odd, ("127.0.0.1", port))
        time.sleep(.2)
        c.sendto(cluster.make_query(), ("127.0.0.1", port))
        assert cluster.parse(c.recvfrom(4096)[0])["hostname"] == "helper"
        c.close()
    finally:
        r.stop()


def test_a_graphics_card_that_was_taken_out_doesnt_count():
    """Windows keeps its driver's entry: only the cards it sees now are in Win32_VideoController."""
    from tlav import hardware
    gb = 1024 ** 3
    text = f"NVIDIA GeForce RTX 3090|{24 * gb}||\nNVIDIA GeForce GTX 1650|{4 * gb}||\nNVIDIA GeForce GTX 1650|||{4 * gb - 1}|now\n"
    assert hardware.parse_windows_gpus(text) == [("NVIDIA GeForce GTX 1650", 4.0)]
    assert len(hardware.parse_windows_gpus(text.split("\nNVIDIA GeForce GTX 1650|||")[0])) == 2          # (when Windows doesn't say what it sees)


def test_an_edited_pdf_shows_its_new_text():
    """Changed and saved again: the old page is still in the file, and it used to win."""
    from pathlib import Path
    from tlav import pdf
    text = pdf.pdf_text((Path(__file__).parent / "files" / "edited.pdf").read_bytes())
    assert text == "The new price is 250 euros"


def test_a_pdf_that_unpacks_to_gigabytes_is_refused():
    import time
    import zlib
    from tlav import pdf
    z = zlib.compressobj(9)
    bomb = b"".join(z.compress(b" " * (1 << 20)) for _ in range(300)) + z.flush()
    data = b"%PDF-1.4\n1 0 obj\n<< /Filter /FlateDecode /Length " + str(len(bomb)).encode() + b" >>\nstream\n" + bomb + b"\nendstream\nendobj\n"
    t = time.time()
    with pytest.raises((pdf.Bad, pdf.Scanned)):
        pdf.pdf_text(data)
    assert time.time() - t < 5 and pdf._unpack("/Filter /FlateDecode", bomb) is None


def test_excel_sheets_keep_their_own_names():
    """A chart on a sheet of its own moved every name one further."""
    from pathlib import Path
    from tlav import chat
    text = chat.office_text(Path(__file__).parent / "files" / "chartsheet.xlsx")
    assert text == "Sheet: R&D costs\n70\n\nSheet: Sales\n東京, 500"


def test_windows_clipboard_gets_every_letter(monkeypatch):
    from tlav import chat
    got = []
    monkeypatch.setattr(chat.shutil, "which", lambda c: c if c == "clip" else None)
    monkeypatch.setattr(chat.subprocess, "run", lambda cmd, input, **k: got.append(input))
    assert chat.copy_text("café 東京") and got[0].decode("utf-16") == "café 東京"


def test_ctrl_c_outside_an_answer_keeps_the_chat(monkeypatch, capsys):
    """While a file was being squeezed or the model restarted, it threw the person out and the chat was lost."""
    from tlav import chat
    c = chat.Chat("http://127.0.0.1:9", {"model": "m"})
    c.messages = [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]
    c.pending = [{"name": "f.txt", "text": "x"}]
    lines = iter(["question", None])

    def read():
        x = next(lines)
        if x is None:
            raise EOFError
        return x

    def ask(text, **k):
        c.pending = []
        c.messages.append({"role": "user", "content": text})
        raise KeyboardInterrupt
    kept = []
    for name, f in (("read", read), ("ask", ask), ("check_reasons", lambda: 0), ("header", lambda: 0), ("news", lambda: 0),
                    ("autosave", lambda: kept.append(list(c.messages)))):
        monkeypatch.setattr(c, name, f)
    monkeypatch.setattr(chat, "_setup_readline", lambda: None)
    monkeypatch.setattr(chat, "_watch_terminal", lambda f: None)
    monkeypatch.setattr(chat.server, "healthy", lambda url: True)
    c.loop()
    assert [m["content"] for m in kept[-1]] == ["a", "b"] and c.pending and "Stopped" in capsys.readouterr().out


def test_a_superscript_two_isnt_a_choice(monkeypatch):
    """The key beside 1 on French keyboards: Python calls it a digit, but it isn't a number."""
    from tlav import chat, screen
    c = chat.Chat("http://127.0.0.1:9", {"model": "m"})
    monkeypatch.setattr("builtins.input", lambda *a: "\u00b2")
    assert c.menu() is None
    keys = iter(["\u00b2", "2", "enter"])

    class Keys:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            pass

        def read(self, wait=0):
            return next(keys)
    monkeypatch.setattr(screen, "Keys", Keys)
    assert screen.choose([screen.Item("a"), screen.Item("b")]) in (0, 1)


def test_a_document_is_learned_whole():
    """An example holds 512 tokens; what a longer piece had after that was never learned."""
    from tlav.llib import data
    text = ("Short words here. " * 90).strip() + "\n\n" + ("A long paragraph that goes on. " * 200).strip()
    assert max(map(len, data.chunks(text))) <= data.CHUNK_CHARS
    assert "".join("".join(data.chunks(text)).split()) == "".join(text.split())
    hindi = "यह एक लंबा वाक्य है जो चलता रहता है। " * 300
    assert max(map(len, data.chunks(hindi))) <= 700 and all(c.endswith("।") for c in data.chunks(hindi))


def test_odd_line_ends_dont_cut_an_example(tmp_path):
    import json
    from tlav.llib import check, data
    text = "one\u2028two\x85three\u2029four"
    saved = data.save([{"text": text}], tmp_path / "e.jsonl").read_text(encoding="utf-8")
    assert [json.loads(x) for x in saved.splitlines()] == [{"text": text}]          # (a helper with an older Tlav reads it so)
    f = tmp_path / "h.jsonl"
    f.write_text("\n".join(json.dumps({"prompt": p + text}, ensure_ascii=False) for p in "ab"), encoding="utf-8")
    assert len(check.load_heldout(f)["cases"]) == 2


def test_a_quiz_isnt_asked_before_the_model_is_loaded(tmp_path, monkeypatch):
    import sys
    from tlav.llib import check
    monkeypatch.setattr(check, "LOAD_SECONDS", 0.5)
    monkeypatch.setattr(check.runtime, "require", lambda n: sys.executable)
    popen = check.subprocess.Popen
    monkeypatch.setattr(check.subprocess, "Popen", lambda cmd, **k: popen([sys.executable, "-c", "import time; time.sleep(30)"], **k))
    with pytest.raises(RuntimeError, match="didn't finish loading"):
        with check.served(tmp_path / "m.gguf", 1):
            pass


def test_word_files_show_only_what_the_document_shows():
    """What tracked changes deleted was read as if it still stood there ("The price is 100250 euros")."""
    from pathlib import Path
    from tlav import chat
    text = chat.office_text(Path(__file__).parent / "files" / "tracked.docx")
    assert text.split("\n")[:2] == ["Offer", "The price is 250 euros."] and text.count("Boxed note") == 1


def test_a_setting_saved_as_empty_stops_nothing(monkeypatch, tmp_path):
    """Every setting Tlav checks can be saved as "nothing" (hands_port is, when Hands closes)."""
    monkeypatch.setenv("TLAV_HOME", str(tmp_path / "home"))
    keys = [k for ks in config._TYPES.values() for k in ks]
    config.save_state(**{k: None for k in keys})
    assert not any(config.load_state().get(k) for k in keys) and config.default_port()
    config.save_state(hands_port=0)
    assert "hands_port" not in config.load_state()


def test_a_broken_answer_and_an_odd_name_get_plain_words(monkeypatch):
    import http.client
    from tlav import cli, finder
    for e, words in ((http.client.InvalidURL("URL can't contain control characters"), "owner/model"), (http.client.IncompleteRead(b"x", 9), "internet")):
        monkeypatch.setattr(finder, "model_from_repo", lambda repo, e=e: (_ for _ in ()).throw(e))
        monkeypatch.setattr(cli, "_nodes", lambda args: [])
        monkeypatch.setattr(cli, "cmd_setup", lambda args: finder.model_from_repo(args.hf))
        with pytest.raises(SystemExit) as stop:
            cli.main(["setup", "--hf", "a b", "--yes"])
        assert words in str(stop.value)


@pytest.mark.parametrize("text", ["null", "[]", '{"models": [null, 5, {"id": 5}], "version": 1}', '{"name": 5, "parts": [1]}', "[" * 100000, "{"],
                         ids=["null", "list", "odd models", "odd recipe", "deep", "cut off"])
def test_damaged_files_stop_nothing(text, monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("TLAV_HOME", str(tmp_path / "home"))
    from tlav import media, media_find
    from tlav.llib import flow, made
    for f in ("state.json", "media_models.json", "models/x-tlav-llib-Q4_K_M.llib.json"):
        p = config.home() / f
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    assert config.load_state() == ({} if text[0] != "{" or text == "{" else config.load_state())
    assert media_find.found() == [] and media_find.age_days() is None and media.all_models()
    assert made() == []
    flow.list_made()
