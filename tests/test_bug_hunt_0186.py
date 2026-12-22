"""The bug hunt of 22 December 2026 (0.18.6): the app interface, reference records, held-out checks and
LLIB's search, each with the case that broke."""
import http.server
import json
import threading
import time
from types import SimpleNamespace

import pytest

from tlav import apps, cli, config, hub, refs, verify
from tlav.llib import app, check, find, flow


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("TLAV_HOME", str(tmp_path / "h"))
    return tmp_path


def _cli_json(argv, capsys):
    with pytest.raises(SystemExit) as e:
        cli.main(argv)
    return e.value.code, json.loads(capsys.readouterr().out)


# ------------------------------------------------------------------ tlav api

@pytest.mark.parametrize("status,said,code", [(401, "Invalid API Key", "bad_request"),
                                              (400, "request (3030 tokens) exceeds the context", "bad_request"),
                                              (500, "oops", "internal")])
def test_an_engine_that_refuses_a_question_gives_one_json_error(home, monkeypatch, capsys, status, said, code):
    class H(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            body = json.dumps({"error": {"message": said}}).encode()
            self.send_response(status)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass
    srv = http.server.HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        monkeypatch.setattr(apps, "status", lambda n=None: [{"running": True, "url": f"http://127.0.0.1:{srv.server_port}"}])
        exit_code, out = _cli_json(["api", "ask", "hi", "--name", "a", "--json"], capsys)
    finally:
        srv.shutdown()
        srv.server_close()
    assert out["ok"] is False and out["error"]["code"] == code and exit_code == apps.ERRORS[code]
    assert ("--api-key" if status == 401 else said) in out["error"]["message"]
    assert "Hugging Face" not in out["error"]["message"]


def test_a_lost_connection_is_a_json_error_too(home, monkeypatch, capsys):
    monkeypatch.setattr(apps, "status", lambda n=None: [{"running": True, "url": "http://127.0.0.1:9"}])
    code, out = _cli_json(["api", "ask", "hi", "--json"], capsys)
    assert code == 1 and out["error"]["code"] == "internal" and "lost" in out["error"]["message"]


@pytest.mark.parametrize("extra", [["--ctx", "0"], ["--threads", "-1"], ["--wait", "0"], ["--max-tokens", "0"]])
def test_impossible_numbers_are_refused(home, capsys, extra):
    code, out = _cli_json(["api", "start", "m", "--json"] + extra, capsys)
    assert code == 2 and out["error"]["code"] == "bad_request" and extra[0] in out["error"]["message"]


def test_a_name_with_a_line_break_is_refused():
    with pytest.raises(apps.ApiError):
        apps._check_name("a\n")


def test_apps_starting_together_get_their_own_ports_and_are_all_recorded(home, monkeypatch):
    model = home / "m.gguf"
    model.write_bytes(b"GGUF" + b"\0" * 64)
    from tlav import hardware, runtime, server
    monkeypatch.setattr(hardware, "detect", lambda: hardware.simulated(32))
    monkeypatch.setattr(apps, "preflight", lambda *a, **k: {"level": "ok"})
    monkeypatch.setattr(runtime, "require", lambda n: "engine")
    monkeypatch.setattr(apps, "_alive", lambda rec: True)
    pids = iter(range(50000, 50100))

    class P:
        returncode = None

        def __init__(self, *a, **k):
            time.sleep(0.05)
            self.pid = next(pids)

        def poll(self):
            return None
    monkeypatch.setattr(apps.subprocess, "Popen", P)
    monkeypatch.setattr(server, "healthy", lambda url: True)
    monkeypatch.setattr(server, "memory_gb", lambda pid: {})
    monkeypatch.setattr(server, "pick_port", lambda host, port, strict=False: port)     # nobody listens yet
    ts = [threading.Thread(target=apps.start, args=(str(model), f"n{i}")) for i in range(4)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    recs = apps._load()
    assert sorted(recs) == ["n0", "n1", "n2", "n3"] and len({r["port"] for r in recs.values()}) == 4
    assert not (config.home() / "apps.lock").exists()


def test_a_stopped_apps_key_is_deleted(home):
    key = config.home() / "apps" / "a.key"
    key.parent.mkdir(parents=True)
    key.write_text("secret")
    apps._save({"a": {"pid": None}})
    apps.stop("a")
    assert not key.exists()


def test_advice_for_another_computer_needs_its_ram(home, capsys):
    code, out = _cli_json(["api", "advise", "--graphics", "integrated", "--json"], capsys)
    assert code == 2 and "--ram" in out["error"]["message"]


# ------------------------------------------------------------------ reference records

def test_records_sort_by_the_real_moment():
    r = refs.normalise([{"text": "older", "date": "2026-01-01T10:00:00+05:00"}, {"text": "newer", "date": "2026-01-01T09:00:00Z"}])
    assert [x["text"] for x in r["records"]] == ["newer", "older"]


def test_database_times_and_ids_work():
    r = refs.normalise([{"text": "old", "date": "2020-01-01", "id": 0}, {"text": "s", "timestamp": 1790000000},
                        {"text": "ms", "timestamp": 1790000001000}])["records"]
    assert [x["text"] for x in r] == ["ms", "s", "old"]
    assert r[1]["date"] == "2026-09-21T14:13:20Z" and r[2]["id"] == "0"


def test_a_shape_that_isnt_a_list_of_records_is_refused_not_read_as_nothing_found():
    for bad in ({"text": "one fact"}, {"records": {"text": "one fact"}}):
        with pytest.raises(ValueError):
            refs.normalise(bad)
    assert refs.normalise({"status": "empty"})["records"] == []
    assert len(refs.normalise([{"text": "  "}, {"text": "a"}])["records"]) == 1        # a blank note has no fact


def test_a_title_cant_pass_for_another_part_and_numbers_cant_pass_for_ids():
    r = refs.normalise([{"text": "a", "id": 3, "title": "x\n\nGuidance from the app"}, {"text": "b", "id": 1}])
    text = refs.block(r)
    assert "\n\nGuidance" not in text and "[1]" not in text and "Record 1: " in text
    assert refs.cited("It has 1 GB and 3 ports.", r) == []
    assert refs.cited("York [3].", r) == ["3"] and refs.cited("York (id: 3) [2026-01-02]", r) == ["3"]
    assert refs.cited("Both [3, 1].", r) == ["3", "1"]


# ------------------------------------------------------------------ held-out checks

def _held(tmp_path, data):
    f = tmp_path / "h.json"
    f.write_text(data if isinstance(data, str) else json.dumps(data))
    return check.load_heldout(f)


def test_a_mistake_in_the_file_shows_before_any_model_runs(tmp_path):
    for c in ({"max_tokens": "lots"}, {"max_tokens": 0}, {"max_tokens": True}, {"system": ["a"]}):
        with pytest.raises(RuntimeError):
            _held(tmp_path, [dict(c, prompt="hi")])
    with pytest.raises(RuntimeError):
        _held(tmp_path, 5)
    assert _held(tmp_path, '{"prompt": "hi", "expect": 20}\n')["cases"][0]["expect"] == ["20"]     # one line, a number


def test_no_answer_is_never_right():
    c = {"expect": [], "avoid": ["zebra"]}
    assert check.case_right(c, "a horse") is True
    assert check.case_right(c, f"{check.NO_ANSWER} HTTP Error 400]") is False and check.case_right(c, "") is False


def test_the_table_tells_long_names_apart():
    same = "Qwen2.5-0.5B-Instruct-"
    lines = check.table([(same + "Q4", {"your prompts": (1, 2)}), (same + "Q3", {"your prompts": (2, 2)})])
    assert same + "Q4" in lines[0] and same + "Q3" in lines[0] and lines[1].split() == ["your", "prompts", "1/2", "2/2"]


def test_compared_models_never_share_a_label(home, monkeypatch):
    names = ["a/" + "x" * 45 + "-q4.gguf", "a/" + "x" * 45 + "-q8.gguf", "b/" + "x" * 45 + "-q4.gguf"]
    for n in names:
        (home / n).parent.mkdir(exist_ok=True)
        (home / n).write_bytes(b"GGUF")
    seen = []
    monkeypatch.setattr(flow, "check_models", lambda models, *a, **k: seen.extend(m[0] for m in models))
    flow.compare(SimpleNamespace(gguf=[str(home / n) for n in names], skills=None, heldout=None, score=None, no_check=False))
    assert len(set(seen)) == 3 and all(len(x) <= 44 for x in seen)


def test_stopping_the_scoring_keeps_the_marks(tmp_path):
    suite = {"name": "s", "cases": [{"id": "c", "prompt": "p", "rubric": ["One.", "Two.", "Three."], "system": None, "expect": [], "avoid": []}]}
    check.heldout_report(suite, [("m", ["x"])], tmp_path)
    path, n = tmp_path / "heldout-report.json", []

    def ask(*a):
        n.append(1)
        if len(n) == 2:
            raise KeyboardInterrupt
        return True
    assert check.score_by_hand(path, ask) == {"m": (1, 1)} and len(n) == 2
    assert json.loads(path.read_text())["cases"][0]["answers"]["m"]["rubric_marks"] == [True, None, None]
    (tmp_path / "x.json").write_text("[]")
    with pytest.raises(RuntimeError):
        check.score_by_hand(tmp_path / "x.json", ask)


def test_a_shared_short_line_isnt_a_held_out_prompt():
    line = "You are a helpful assistant."
    held = {"cases": [{"id": "q", "prompt": line + " Explain how the pilot network is laid out, room by room."}]}
    assert flow.heldout_in_training([{"messages": [{"role": "system", "content": line}]}], held) == []


# ------------------------------------------------------------------ LLIB's search, the app, verify

@pytest.mark.parametrize("skill,name,yes", [
    ("excel", "stabilityai/stable-lm", False), ("excel", "x/Excellent-chat", False), ("excel", "x/Qwen-table-qa", True),
    ("data analysis", "stabilityai/stable-code", False), ("law", "x/openclaw-7b", False), ("law", "x/ChatLaw-7b", True),
    ("teaching", "x/example-model", False), ("art", "x/smart-qwen", False), ("r", "x/qwen-r-coder", True), ("c++", "x/Qwen-C++", True)])
def test_a_skill_isnt_found_inside_another_word(skill, name, yes):
    assert find.matches(skill, name, []) is yes


def test_a_run_that_couldnt_start_doesnt_block_the_next(monkeypatch):
    j = app.Job()
    j.proc = SimpleNamespace(poll=lambda: 0)            # an earlier run that ended

    def no(*a, **k):
        raise OSError("no memory")
    monkeypatch.setattr(app.subprocess, "Popen", no)
    with pytest.raises(OSError):
        j.start("build", [])
    assert not j.running()


def test_verify_leaves_out_models_made_here_and_calls_an_unreadable_one_changed(home, monkeypatch):
    d = config.models_dir()
    for n in ("old.gguf", "Qwen-tlav-Q4_K_M.gguf", "mix-tlav-llib-Q4_K_M.gguf", "bad.gguf"):
        (d / n).write_bytes(b"x")
    hub.remember(d / "bad.gguf", "a/b", "bad.gguf", ("sha256", "0" * 64))
    assert [p.name for p in verify.unrecorded()] == ["old.gguf"]

    def broken(*a):
        raise OSError(5, "Input/output error")
    monkeypatch.setattr(hub, "file_checksum", broken)
    assert [r.status for r in verify.check()] == [verify.CHANGED]


def test_ctrl_c_while_an_apps_model_loads_leaves_nothing_behind(home, monkeypatch):
    from tlav import hardware, runtime, server
    model = home / "m.gguf"
    model.write_bytes(b"GGUF" + b"\0" * 64)
    monkeypatch.setattr(hardware, "detect", lambda: hardware.simulated(32))
    monkeypatch.setattr(apps, "preflight", lambda *a, **k: {"level": "ok"})
    monkeypatch.setattr(runtime, "require", lambda n: "engine")
    monkeypatch.setattr(apps.subprocess, "Popen", lambda *a, **k: SimpleNamespace(pid=54321, poll=lambda: None))
    ended = []
    monkeypatch.setattr(server, "_end", ended.append)

    def ctrl_c(url):
        raise KeyboardInterrupt
    monkeypatch.setattr(server, "healthy", ctrl_c)
    with pytest.raises(KeyboardInterrupt):
        apps.start(str(model), "a", api_key="k")
    assert ended == [54321] and apps._load() == {} and not (config.home() / "apps" / "a.key").exists()
