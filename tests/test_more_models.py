"""More models to choose from: LLIB understands skills in people's own words, Tlav looks at each
publisher's newest releases and more labs, and setup lists every model that runs, not only three."""
import pytest

from tlav import cli, config, discover, hardware, planner
from tlav.llib import find


def _m(rid, downloads=10):
    return {"id": rid, "tags": ["safetensors"], "downloads": downloads, "pipeline_tag": "text-generation"}


FAM = find.Family("a/small", "Small", 1.0, ["a/small"])
HUB = {"code": [_m("x/small-coder", 50)], "math": [_m("y/small-math", 9)], "data": [], "analy": [], "sql": [], "table": []}


def hub(root, word=""):
    return HUB.get(word, [])


@pytest.mark.parametrize("typed,means", [("Data Analysis", "data analysis"), ("data science", "data analysis"),
                                         ("Mathematics", "maths"), ("coding", "code"), ("cyber security", "security"),
                                         ("chemistry", "chemistry"), ("  Law ", "law")])
def test_skills_in_peoples_own_words(typed, means):
    assert find.understand(typed) == means


def test_a_skill_of_several_words_matches_names_with_dashes():
    # "data analysis" used to look for the words with a space, which no model's name has
    assert find.matches("data analysis", "someone/qwen-data-analyst-1.5b", [])
    assert find.matches("underwater basket weaving", "x/underwater_basket-weaving-7b", [])


def test_data_analysis_gets_the_closest_models_when_none_is_made_for_it():
    picks = find.picks_for(FAM, "data analysis", hub)
    assert [(p.id, p.via) for p in picks] == [("x/small-coder", "code"), ("y/small-math", "maths")]
    assert find.closest("chemistry") == ["science"] and find.closest("maths") == []


def test_a_model_made_for_the_skill_itself_comes_first():
    own = dict(HUB, data=[_m("z/small-data-analyst", 3)])
    picks = find.picks_for(FAM, "data analysis", lambda root, w="": own.get(w, []))
    assert picks[0].id == "z/small-data-analyst" and not picks[0].via


def test_a_stand_in_another_skill_already_brings_is_not_offered_twice():
    o = find.options(["data analysis", "code"], 16, [FAM], get=hub)[0]
    assert [p.id for p in o["picks"]["code"]] == ["x/small-coder"]
    assert [p.id for p in o["picks"]["data analysis"]] == ["y/small-math"]
    assert o["covered"] == 2 and o["exact"] == 1


def test_build_reads_typed_skills_the_same_way():
    from tlav.llib import flow
    assert flow.parse_skills("1, Data Science, coding") == ["medicine", "data analysis", "code"]


def test_each_publishers_newest_releases_are_looked_at():
    urls = []
    discover.list_candidates(lister=lambda url: urls.append(url) or [])
    for a in discover.QUANTIZERS:
        assert any(f"author={a}" in u and "sort=createdAt" in u for u in urls)
        assert any(f"author={a}" in u and "sort=downloads" in u and "limit=200" in u for u in urls)


def test_new_labs_and_only_real_models():
    # Meta's Muse models are published as meta-models (checked: a verified organisation, "Meta Inc.")
    for org in ("meta-models", "openbmb", "thinkingmachines"):
        assert org in discover.LABS
    tags = lambda base: ["base_model:quantized:" + base]
    ok = {"id": "bartowski/Muse-Glimmer-1.5-30B-GGUF", "pipeline_tag": "image-text-to-text", "tags": tags("meta-models/Muse-Glimmer-1.5-30B")}
    helper = {"id": "bartowski/Qwen4-35B-A3B-DFlash2-GGUF", "pipeline_tag": "text-generation", "tags": tags("Qwen/Qwen4-35B-A3B-DFlash2")}
    assert discover.acceptable(ok) == "meta-models/Muse-Glimmer-1.5-30B"
    assert discover.acceptable(helper) is None                     # a speed-up helper isn't a model to chat with
    assert discover.FORMAT >= 6                                    # older lists are looked up again


class _Tty:
    def isatty(self):
        return True


def test_setup_offers_more_models_than_the_best_three(monkeypatch, tmp_path):
    hw = hardware.simulated(32, os_name="Linux", disk_gb=900)
    nodes = [planner.Node(hw, 20.0)]
    plans = planner.candidates(hw, 20.0)
    unique = list({p.model.id: p for p in reversed(plans)}.values())
    assert len(unique) > 6
    model_file = tmp_path / "m.gguf"
    model_file.write_bytes(b"GGUF" + b"\0" * 64)
    lists = []
    monkeypatch.setattr(cli.sys, "stdin", _Tty())
    monkeypatch.setattr(cli.hardware, "detect", lambda: hw)
    monkeypatch.setattr(cli, "_decide_gpu", lambda hw, args: None)
    monkeypatch.setattr(cli, "_apply_purpose", lambda args, ask=False: planner.purpose())
    monkeypatch.setattr(cli, "_nodes", lambda args: nodes)

    def resolve(args, ns):
        args._ranked = plans
        return plans[0], None
    monkeypatch.setattr(cli, "_resolve_plan", resolve)
    monkeypatch.setattr(cli, "_model_file_present", lambda p, files: False)
    answers = iter([3, 1])                    # "More models", then the second of the longer list

    def pick(title, rows, back=False):
        if not title.startswith("Which model?"):
            return 0                          # other questions (how computers join): the first answer
        lists.append((title, rows))
        return next(answers)
    monkeypatch.setattr(cli, "_pick_one", pick)
    monkeypatch.setattr(cli.ui, "ask", lambda q, default="y": True)
    monkeypatch.setattr(cli.runtime, "find", lambda name: "/bin/" + name)
    monkeypatch.setattr(cli.runtime, "needs_gpu_engine", lambda hw: False)
    monkeypatch.setattr(cli, "_obtain_model", lambda *a, **k: model_file)
    monkeypatch.setattr(cli, "_obtain_draft", lambda plan: None)
    monkeypatch.setattr(cli, "_obtain_vision", lambda plan, hw, show: None)
    monkeypatch.setattr(cli, "_fast_hint", lambda *a: None)
    cli.cmd_setup(cli.build_parser().parse_args(["setup", "--no-run", "--skip-bench"]))
    first, second = lists[0][1], lists[1][1]
    assert len(first) == 4 and first[3][0] == "More models"
    names = [r[0] for r in second]
    assert len(names) == len(set(names)) and not set(names) & {r[0] for r in first[:3]}   # each model once
    assert config.load_state()["active"]["plan"]["model"] == next(p for p in plans if p.model.name == names[1]).model.id


def test_a_closed_pipe_is_told_apart_from_a_real_error(monkeypatch):
    assert cli._closed_pipe(BrokenPipeError())
    assert not cli._closed_pipe(FileNotFoundError(2, "no such file", "x.gguf"))
    monkeypatch.setattr(cli.os, "name", "nt")

    class Gone:
        def flush(self):
            raise OSError(22, "Invalid argument")
    monkeypatch.setattr(cli.sys, "stdout", Gone())
    assert cli._closed_pipe(OSError(22, "Invalid argument"))          # Windows says this for a closed pipe
