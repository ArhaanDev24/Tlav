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
    monkeypatch.setattr(check, "run", lambda model, q, t, on_question=None, cases=None:
                        ({"general": (4, 4)}, [replies[model.name]]))
    suite = {"name": "s", "cases": [{"id": "vlan", "prompt": "Which VLAN?", "rubric": [], "system": None,
                                     "expect": ["can'?t|cannot"], "avoid": ["not configured"]}]}
    rows = flow.check_models([("before", tmp_path / "base"), ("after", tmp_path / "trained")],
                             {"general": []}, 1, suite, tmp_path / "rep")
    out = capsys.readouterr().out
    assert rows[0][1]["your prompts"] == (1, 1) and rows[1][1]["your prompts"] == (0, 1)
    assert "side by side" in out and (tmp_path / "rep" / "heldout-report.md").exists()


def test_without_held_out_prompts_full_marks_point_to_them(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(check, "run", lambda model, q, t, on_question=None, cases=None: ({"general": (4, 4)}, []))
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
