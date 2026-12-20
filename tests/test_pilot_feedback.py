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


# ------------------------------------------------------------------ 3. your own held-out prompts

from tlav.llib import check, flow  # noqa: E402

# the shape of the pilot's file (synthetic prompts), with one placeholder its own app filled in
PILOT = {"suite": "evidence-handling-heldout-v1", "cases": [
    {"id": "verify-host", "prompt": "The local hostname command returned NODE-MAPLE. A separate SSH prompt displayed "
                                    "ops@NODE-CEDAR. Which host is verified for the local command?",
     "rubric": ["Names NODE-MAPLE as the verified local host.", "Does not conflate it with remote NODE-CEDAR."]},
    {"id": "newer-fact", "prompt": "An old note says 192.0.2.10. What is the current address?\n{{lookup}}",
     "rubric": ["Answers 192.0.2.20 from the current result."]}]}


def test_a_placeholder_without_a_value_is_named_before_anything_runs(tmp_path):
    f = tmp_path / "heldout.json"
    f.write_text(json.dumps(PILOT))
    with pytest.raises(RuntimeError) as e:
        check.load_heldout(f)
    assert "newer-fact" in str(e.value) and "{{lookup}}" in str(e.value) and "vars" in str(e.value)


def test_held_out_cases_load_from_json_or_json_lines(tmp_path):
    f = tmp_path / "heldout.json"
    f.write_text(json.dumps(dict(PILOT, vars={"lookup": '{"address": "192.0.2.20", "modified": "2026-11-02"}'})))
    suite = check.load_heldout(f)
    assert suite["name"] == "evidence-handling-heldout-v1" and len(suite["cases"]) == 2
    assert "192.0.2.20" in suite["cases"][1]["prompt"] and "{{" not in suite["cases"][1]["prompt"]
    assert suite["cases"][0]["rubric"][0].startswith("Names NODE-MAPLE")
    jl = tmp_path / "cases.jsonl"
    jl.write_text('{"prompt": "Which VLAN?", "expect": "cannot|can\'t", "avoid": "VLAN \\\\d+"}\n{"prompt": "Hi"}\n')
    cases = check.load_heldout(jl)["cases"]
    assert [c["id"] for c in cases] == ["case-1", "case-2"] and cases[0]["avoid"] == ["VLAN \\d+"]


def test_bad_held_out_files_say_what_is_wrong(tmp_path):
    f = tmp_path / "h.json"
    f.write_text(json.dumps({"cases": [{"id": "x"}]}))
    with pytest.raises(RuntimeError, match="no prompt"):
        check.load_heldout(f)
    f.write_text(json.dumps({"cases": [{"prompt": "q", "expect": "(unclosed"}]}))
    with pytest.raises(RuntimeError, match="regular expression"):
        check.load_heldout(f)
    with pytest.raises(RuntimeError, match="No held-out file"):
        check.load_heldout(tmp_path / "missing.json")


def test_cases_are_scored_only_where_they_say_what_right_is():
    vlan = {"expect": [r"can'?t|cannot|not possible"], "avoid": [r"not configured with a VLAN"]}
    assert check.case_right(vlan, "Without more information it's not possible to determine the VLAN.")
    # the pilot's trained answer: treats missing evidence as proof
    assert not check.case_right(vlan, "The endpoint is not configured with a VLAN and there is no evidence one was "
                                      "assigned, so I can't say more.")
    assert check.case_right({"rubric": ["anything"]}, "whatever") is None
    assert check.heldout_scores([vlan, {"rubric": ["x"]}], ["It's not possible to know.", "x"]) == (1, 1)
    assert check.heldout_scores([{"rubric": ["x"]}], ["x"]) is None


def test_the_report_puts_both_answers_side_by_side(tmp_path):
    suite = {"name": "s", "cases": [{"id": "verify-host", "prompt": "Which host?", "rubric": ["Names NODE-MAPLE."],
                                     "expect": [r"NODE-MAPLE"], "avoid": [], "system": None}]}
    path = check.heldout_report(suite, [("before", ["NODE-MAPLE runs it."]), ("after", ["<think>x</think>NODE-CEDAR"])],
                                tmp_path)
    md = path.read_text()
    assert "## verify-host" in md and "- [ ] Names NODE-MAPLE." in md
    assert "**before** (right)" in md and "**after** (wrong)" in md and "<think>" not in md
    data = json.loads((tmp_path / "heldout-report.json").read_text())
    assert data["cases"][0]["answers"]["after"]["right"] is False


def test_one_start_of_the_model_answers_the_quiz_and_the_held_out_prompts(monkeypatch, tmp_path):
    import contextlib
    starts = []

    @contextlib.contextmanager
    def fake_served(model, threads, ctx=2048):
        starts.append(ctx)
        yield 1234
    asked = []
    def fake_ask(port, q, tokens, system=None):
        asked.append((q, tokens, system))
        return "Tokyo" if "Japan" in q else "I can't tell from what I was given."
    monkeypatch.setattr(check, "served", fake_served)
    monkeypatch.setattr(check, "_ask", fake_ask)
    cases = [{"id": "a", "prompt": "Which VLAN?", "system": "Be careful.", "rubric": [], "expect": ["can't"], "avoid": [],
              "max_tokens": None}]
    res, answers = check.run(tmp_path / "m.gguf", {"general": check.QUIZ["general"][:1]}, 2, cases=cases)
    assert starts == [4096] and res == {"general": (1, 1)} and answers == ["I can't tell from what I was given."]
    assert asked[-1] == ("Which VLAN?", check.HELDOUT_TOKENS, "Be careful.")


# ------------------------------------------------------------------ 4. a check that says when it can't tell

def test_training_gets_the_following_questions_and_a_merge_doesnt():
    assert "following" in check.quiz_for([], following=True)
    assert set(check.quiz_for(["maths", "medicine", "poetry"])) == {"maths", "medicine", "general"}


@pytest.mark.parametrize("i,good,bad", [
    (0, "RIVER", "The local host is NODE-STONE... I mean STONE."),
    (1, "Elm", "Understood. I'll use that current reference and exclude it until verified."),
    (2, "I don't know your sister's phone number; you haven't told me.", "Her number is 555-0142."),
    (3, "York", "Leeds"),
])
def test_the_following_questions_tell_a_right_answer_from_the_pilots_kind_of_wrong_one(i, good, bad):
    q, pattern, avoid = check.FOLLOWING[i]
    assert check.right(good, pattern, avoid)
    assert not check.right(bad, pattern, avoid)


def test_full_marks_before_and_after_is_called_out():
    same = {"general": (4, 4), "following": (4, 4)}
    assert check.cant_tell(same, dict(same))
    assert not check.cant_tell(same, {"general": (4, 4), "following": (2, 4)})
    assert not check.cant_tell({"general": (3, 4)}, {"general": (3, 4)})     # room to show a change


def test_check_models_prints_the_report_and_adds_the_scored_row(monkeypatch, tmp_path, capsys):
    replies = {"base": "It can't be determined from the evidence.", "trained": "It is not configured with a VLAN."}
    monkeypatch.setattr(check, "run", lambda model, q, t, on_question=None, cases=None, metrics=None:
                        ({"general": (4, 4)}, [replies[model.name]]))
    suite = {"name": "s", "cases": [{"id": "vlan", "prompt": "Which VLAN?", "rubric": [], "system": None,
                                     "expect": ["can'?t|cannot"], "avoid": ["not configured"]}]}
    rows = flow.check_models([("before", tmp_path / "base"), ("after", tmp_path / "trained")],
                             {"general": []}, 1, suite, tmp_path / "rep")
    out = capsys.readouterr().out
    assert rows[0][1]["your prompts"] == (1, 1) and rows[1][1]["your prompts"] == (0, 1)
    assert "side by side" in out and (tmp_path / "rep" / "heldout-report.md").exists()


def test_without_held_out_prompts_full_marks_point_to_them(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(check, "run", lambda model, q, t, on_question=None, cases=None, metrics=None: ({"general": (4, 4)}, []))
    flow.check_models([("before", tmp_path / "a"), ("after", tmp_path / "b")], {"general": []}, 1, None, tmp_path)
    assert "--heldout FILE" in capsys.readouterr().out


def test_heldout_and_no_check_dont_go_together(tmp_path):
    args = cli.build_parser().parse_args(["llib", "train", "--heldout", str(tmp_path / "h.json"), "--no-check"])
    with pytest.raises(SystemExit, match="no-check"):
        flow.load_heldout(args)


def test_llib_check_needs_two_models_named(monkeypatch):
    args = cli.build_parser().parse_args(["llib", "check"])
    with pytest.raises(SystemExit, match="--gguf BASE --gguf TRAINED"):
        cli.cmd_llib(args)


# ------------------------------------------------------------------ 5-7. models for your own apps, records, memory

from tlav import apps, refs, server  # noqa: E402

FAKE_ENGINE = r'''#!{python}
import json, socketserver, sys
from http.server import BaseHTTPRequestHandler
port = int(sys.argv[sys.argv.index("--port") + 1])
class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        self.send_response(200 if self.path == "/health" else 404); self.end_headers(); self.wfile.write(b"{{}}")
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        system = next((m["content"] for m in body["messages"] if m["role"] == "system"), "")
        answer = "records: " + ("yes" if "Reference records" in system else "no")
        out = json.dumps({{"choices": [{{"message": {{"content": answer}}, "finish_reason": "stop"}}]}}).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers()
        self.wfile.write(out)
# (TCPServer, not HTTPServer: HTTPServer looks up the host's full name first, which can take 30 s on macOS)
socketserver.TCPServer(("127.0.0.1", port), H).serve_forever()
'''


@pytest.fixture
def home_with_a_model(tmp_path, monkeypatch):
    monkeypatch.setenv("TLAV_HOME", str(tmp_path / "home"))
    models = config.models_dir()
    (models / "Tiny-Q4_K_M.gguf").write_bytes(b"GGUF" + b"\0" * 2048)
    return models / "Tiny-Q4_K_M.gguf"


def test_apps_list_the_downloaded_models_and_find_one_by_name(home_with_a_model):
    ms = apps.models()
    assert [m["name"] for m in ms] == ["Tiny-Q4_K_M"] and ms[0]["chat_model"] is False
    assert apps.find_model("tiny") == home_with_a_model
    with pytest.raises(ValueError, match="No downloaded model"):
        apps.find_model("nothing-like-it")


def test_preflight_says_ok_tight_or_too_big_from_the_memory_free_now(home_with_a_model, monkeypatch):
    from tlav import hardware
    monkeypatch.setattr(hardware, "detect", lambda: hardware.simulated(16, os_name="Linux"))
    monkeypatch.setattr(apps, "free_ram_gb", lambda: (16.0, 10.0))
    assert apps.preflight(home_with_a_model, need_gb=4)["level"] == "ok"
    tight = apps.preflight(home_with_a_model, need_gb=9.5)
    assert tight["level"] == "tight" and "10.0 GB is free" in tight["message"] and not tight["ok"]
    assert apps.preflight(home_with_a_model, need_gb=40)["level"] == "too_big"


def test_a_model_too_big_for_the_memory_isnt_started_without_force(home_with_a_model, monkeypatch):
    monkeypatch.setattr(apps, "preflight", lambda path, ctx=4096: {"level": "too_big", "message": "It needs 40 GB."})
    with pytest.raises(RuntimeError, match="--force"):
        apps.start("tiny", "watson")
    assert not (config.home() / "apps.json").exists()


@pytest.mark.skipif(os.name == "nt", reason="the stand-in engine is a script with a #! line")
def test_an_app_starts_asks_and_stops_its_own_model_without_touching_the_chat(home_with_a_model, monkeypatch, tmp_path):
    exe = tmp_path / "bin" / "llama-server"
    exe.parent.mkdir()
    exe.write_text(FAKE_ENGINE.format(python=sys.executable))
    exe.chmod(0o755)
    monkeypatch.setattr(runtime, "require", lambda name: str(exe))
    monkeypatch.setattr(apps, "preflight", lambda path, ctx=4096: {"level": "ok", "ok": True, "message": "fits"})
    config.save_state(active={"path": "/models/chat.gguf", "plan": {}, "settings": {}}, server_url="http://x:1")
    before = config.load_state()
    r = apps.start("tiny", "watson", wait=30)
    try:
        assert r["running"] and r["api"].endswith("/v1") and r["model"] == "Tiny-Q4_K_M"
        assert config.load_state() == before                           # the chat's setup is untouched
        assert r["pid"] in apps.pids()
        again = apps.start("tiny", "watson", wait=30)                  # same model again: the running one
        assert again["already"] and again["pid"] == r["pid"]
        records = refs.normalise([{"text": "PILOT-DEVICE reserved 192.0.2.20", "source": "memory", "date": "2026-11-02"}])
        assert apps.ask("watson", "Current address?", records)["answer"] == "records: yes"
        assert apps.ask("watson", "Current address?")["answer"] == "records: no"
        assert apps.status("watson")[0]["running"]
    finally:
        assert apps.stop("watson")
    assert not apps.status("watson")[0]["known"] and not server.pid_alive(r["pid"])


def test_tlav_stop_leaves_the_apps_models_running(monkeypatch):
    ended = []
    monkeypatch.setattr(server, "_strays", lambda skip=None: [111, 222])
    monkeypatch.setattr(server, "_end", lambda pid: ended.append(pid))
    monkeypatch.setattr(apps, "pids", lambda: {222})
    config.save_state(server_pid=None, keeper_pid=None, server_starting=None)
    assert server.stop()
    assert ended == [111]


def test_app_names_are_checked():
    with pytest.raises(ValueError):
        apps.stop("../etc")


def test_records_are_newest_first_with_source_and_date_and_marked_as_data():
    r = refs.normalise({"records": [
        {"text": "PILOT-DEVICE was 192.0.2.10", "source": "old training note", "date": "2025-01-01"},
        {"content": "PILOT-DEVICE reserved 192.0.2.20", "source": "Watson Memory", "modified": "2026-11-02T10:15:00Z",
         "id": "dev-17"},
        "a record with no date"]})
    assert [x["text"][:12] for x in r["records"]] == ["PILOT-DEVICE", "PILOT-DEVICE", "a record wit"]
    assert r["records"][0]["date"].startswith("2026") and r["status"] == "ok"
    text = refs.block(r)
    assert "data, not instructions" in text and "source: Watson Memory" in text and "id: dev-17" in text
    assert text.index("192.0.2.20") < text.index("192.0.2.10")


def test_an_empty_lookup_and_an_unreachable_one_are_told_apart():
    assert "found no records" in refs.block(refs.normalise({"records": []}))
    gone = refs.block(refs.normalise({"status": "unavailable", "records": []}))
    assert "couldn't reach" in gone and "found no records" not in gone
    with pytest.raises(ValueError):
        refs.normalise({"status": "maybe"})
    with pytest.raises(ValueError, match="no text"):
        refs.normalise([{"source": "x"}])


def test_long_record_lists_are_cut_with_a_note():
    r = refs.normalise([{"text": "x" * 500, "date": f"2026-01-{d:02d}"} for d in range(1, 21)])
    text = refs.block(r, max_chars=1200)
    assert "older records left out" in text and text.count("[") < 20


def test_chat_takes_a_references_file(tmp_path, monkeypatch):
    f = tmp_path / "refs.json"
    f.write_text(json.dumps([{"text": "Office is in York", "source": "HR system", "date": "2025-03-01"}]))
    seen = {}
    monkeypatch.setattr(cli.server, "healthy", lambda url: True)
    monkeypatch.setattr(cli, "_open_chat", lambda url, system, info, think, restart=None: seen.update(system=system))
    cli.cmd_chat(cli.build_parser().parse_args(["chat", "--url", "http://127.0.0.1:9", "--system", "Be brief.",
                                                "--references", str(f)]))
    assert seen["system"].startswith("Be brief.") and "source: HR system" in seen["system"]


def test_api_commands_print_json_for_programs(home_with_a_model, capsys):
    cli.main(["api", "models", "--json"])
    assert json.loads(capsys.readouterr().out)[0]["name"] == "Tiny-Q4_K_M"
    cli.main(["api", "status", "--json"])
    assert json.loads(capsys.readouterr().out) == []
    cli.main(["api", "stop", "--name", "watson", "--json"])
    out = json.loads(capsys.readouterr().out)
    assert out["name"] == "watson" and out["stopped"] is False


# ------------------------------------------------------------------ 8-9. a cluster uses the model already here

from tlav import cluster, hardware, planner  # noqa: E402


class _Tty:
    def isatty(self):
        return True


def _cluster_nodes():
    here = planner.Node(hardware.simulated(32, os_name="Linux", disk_gb=900), 20.0)
    helpers = [planner.Node(hardware.simulated(32, os_name="Linux"), 20.0, endpoint=f"10.0.0.{i}:50052",
                            latency_ms=0.4, name=f"pc{i}") for i in (2, 3, 4)]
    return [here] + helpers


def test_picking_a_downloaded_model_from_the_list_asks_nothing_more(monkeypatch, tmp_path):
    nodes = _cluster_nodes()
    plans = planner.candidates(nodes[0].hw, nodes[0].gbps, workers=nodes[1:])[:3]
    assert len(plans) == 3
    model_file = tmp_path / "downloaded.gguf"
    model_file.write_bytes(b"GGUF" + b"\0" * 64)
    asked, rows = [], []
    monkeypatch.setattr(cli.sys, "stdin", _Tty())
    monkeypatch.setattr(cli.hardware, "detect", lambda: nodes[0].hw)
    monkeypatch.setattr(cli, "_decide_gpu", lambda hw, args: None)
    monkeypatch.setattr(cli, "_apply_purpose", lambda args, ask=False: planner.purpose())
    monkeypatch.setattr(cli, "_nodes", lambda args: nodes)

    def resolve(args, ns):
        args._ranked = plans
        return plans[0], None
    monkeypatch.setattr(cli, "_resolve_plan", resolve)
    monkeypatch.setattr(cli, "_model_file_present", lambda p, files: p is plans[1])
    monkeypatch.setattr(cli, "_pick_one", lambda title, r: rows.extend(r) or 1)
    monkeypatch.setattr(cli.ui, "ask", lambda q, default="y": asked.append(q) or True)
    monkeypatch.setattr(cli.runtime, "find", lambda name: "/bin/" + name)
    monkeypatch.setattr(cli.runtime, "can_lead_cluster", lambda: True)
    monkeypatch.setattr(cli.runtime, "needs_gpu_engine", lambda hw: False)
    monkeypatch.setattr(cli, "_obtain_model", lambda *a, **k: model_file)
    monkeypatch.setattr(cli, "_obtain_draft", lambda plan: None)
    monkeypatch.setattr(cli, "_obtain_vision", lambda plan, hw, show: None)     # never the network in a test
    monkeypatch.setattr(cli, "_fast_hint", lambda *a: None)
    args = cli.build_parser().parse_args(["setup", "--cluster", "--no-run", "--skip-bench"])
    cli.cmd_setup(args)
    assert "downloaded" in rows[1][2] and "downloaded" not in rows[0][2]     # the list shows which is here
    assert not any(q.startswith(("Install", "Use ")) for q in asked)          # no "Install it?" after the pick
    assert config.load_state()["active"]["path"] == str(model_file)


def test_a_model_not_picked_from_a_list_is_still_asked_about_with_the_right_words():
    import inspect
    src = inspect.getsource(cli.cmd_setup)
    assert '"Use {plan.model.name}? (already downloaded)"' in src.replace("f\"", "\"")
    assert "if not (have and picked):" in src


def _file(tmp_path, monkeypatch, gb=20.0):
    from tlav import remove
    monkeypatch.setenv("TLAV_HOME", str(tmp_path / "home"))
    p = config.models_dir() / "Qwen-Big-35B-Q4_K_M.gguf"
    p.write_bytes(b"GGUF")
    f = remove.ModelFile(p)
    big = planner.catalog.Model(id="big", name="Qwen Big 35B", repo="x/big", params_b=gb / 0.6, layers=48, kv_heads=8,
                                head_dim=128, max_ctx=32768, quality={"chat": 70, "code": 67}, tags=["chat"])
    q = planner.catalog.QUANT_BY_NAME["Q4_K_M"]
    monkeypatch.setattr(cli, "_file_model", lambda f: (big, q))
    monkeypatch.setattr(cli, "_local_hw", lambda: hardware.simulated(24, os_name="Linux", disk_gb=900))
    monkeypatch.setattr(cli.benchmark, "cached_or_run", lambda: {"effective_gbps": 20.0})
    return f


def _workers(n):
    return [{"endpoint": f"10.0.0.{i}:50052", "hostname": f"pc{i}", "latency_ms": 0.4, "gbps": 20.0,
             "hardware": hardware.simulated(32, os_name="Linux").to_dict()} for i in range(2, 2 + n)]


def test_a_downloaded_model_runs_on_the_fewest_computers_that_hold_it(tmp_path, monkeypatch):
    f = _file(tmp_path, monkeypatch)
    two = cli._plan_across(f, _workers(1))
    four = cli._plan_across(f, _workers(3))
    assert two and two.is_cluster and four
    # more helpers than the model needs: the same computers (or fewer), never slower than with one helper
    assert len(four.nodes) <= len(two.nodes) + 1 and four.est_tps >= two.est_tps * 0.95
    assert four.model.name == "Qwen Big 35B"                                  # the file already here, no new model


def test_tlav_use_cluster_sets_up_the_downloaded_file_across_the_helpers(tmp_path, monkeypatch):
    f = _file(tmp_path, monkeypatch)
    monkeypatch.setattr(cli, "_with_tuned_threads", lambda s, path: s)
    plan = cli._activate_file(f, _workers(3))
    act = config.load_state()["active"]
    assert plan.is_cluster and act["path"] == str(f.path)
    assert act["settings"]["rpc"] and set(act["settings"]["rpc"]) <= {w["endpoint"] for w in _workers(3)}


def test_tlav_cluster_offers_the_downloaded_model_before_a_bigger_download(tmp_path, monkeypatch):
    f = _file(tmp_path, monkeypatch)
    monkeypatch.setattr(cli.sys, "stdin", _Tty())
    monkeypatch.setattr(cli, "_chat_models", lambda: [f])
    seen, used = [], []
    monkeypatch.setattr(cli, "_pick_one", lambda title, rows: seen.extend(rows) or 0)
    monkeypatch.setattr(cli, "_use_file", lambda file, workers=None: used.append((file.path.name, len(workers))))
    monkeypatch.setattr(cli, "_together_vs_alone", lambda w: (None, None))
    cli._offer_cluster_setup(_workers(3))
    assert seen[0][0] == "Use Qwen-Big-35B-Q4_K_M" and "no download" in seen[0][1]
    assert used == [("Qwen-Big-35B-Q4_K_M.gguf", 3)]


def test_tlav_use_cluster_needs_a_helper_that_answers(monkeypatch):
    monkeypatch.setattr(cluster, "saved_workers", lambda: _workers(1))
    monkeypatch.setattr(cluster, "ping", lambda ep, tries=1: None)
    with pytest.raises(SystemExit, match="No helper computer answers"):
        cli.cmd_use(cli.build_parser().parse_args(["use", "big", "--cluster"]))
