"""Skills: the files, adding them, and using one in the terminal chat (the web chat: tests/web_check.js)."""
import io
from types import SimpleNamespace

import pytest

from tlav import chat, online, skills


@pytest.fixture(autouse=True)
def home(monkeypatch, tmp_path):
    monkeypatch.setenv("TLAV_HOME", str(tmp_path / "t"))
    return tmp_path / "t"


def test_the_ones_that_come_with_tlav():
    ours = skills.all_skills()
    assert [s["name"] for s in ours] and all(s["description"] and s["example"] and not s["own"] for s in ours)
    for s in ours:
        assert len(s["text"]) < 900, "short enough for a model with a 2,048 memory"
        assert s["name"] not in skills.TAKEN


def test_names_the_chat_already_uses_are_kept_free():
    import re
    from pathlib import Path
    words = {c for c, _, _ in chat.COMMANDS} | set(re.findall(r'"([a-z?]+)"', "".join(
        ln for ln in Path(chat.__file__).read_text(encoding="utf-8").splitlines() if "elif name in (" in ln or "if name in (" in ln)))
    assert words - {"?"} <= skills.TAKEN, words - skills.TAKEN
    for bad in ("read", "Web", "writing", "", "a", "!!", "1abc"):
        with pytest.raises(skills.SkillError):
            skills.check_name(bad)


@pytest.mark.parametrize("text,name,about,body", [
    ("---\nname: Meeting Notes\ndescription: Turns notes\n  into minutes\n---\n# How\nDo it", "meeting-notes", "Turns notes into minutes", "# How\nDo it"),
    ("---\r\nname: x-y\r\ndescription: >\r\n  Long\r\n  one\r\n---\r\nGo", "x-y", "Long one", "Go"),
    ("\ufeff---\nname: 'abc'\ndescription: \"a: b\"\n---\nGo", "abc", "a: b", "Go"),
    ("# Just text\nmore", "file", "Just text", "# Just text\nmore"),
])
def test_reading_a_skill_md(text, name, about, body):
    s = skills.parse(text, "file")
    assert (s["name"], s["description"], s["text"]) == (name, about, body)


def test_what_isnt_a_skill_is_refused():
    for bad in ("", "---\nname: a\n---\n", "\0\1", "x" * (skills.MAX_CHARS + 1)):
        with pytest.raises(skills.SkillError):
            skills.parse(bad, "a")


def test_keeping_and_removing_your_own(home):
    s = skills.save("Recipes", "Cook: from leftovers", "Use only what I have.")
    assert s["name"] == "recipes" and skills.get("/RECIPES")["description"] == "Cook: from leftovers"
    with pytest.raises(skills.SkillError, match="already have"):
        skills.save("recipes", "", "again")
    skills.save("recipes", "", "Changed.", replace=True)
    assert skills.get("recipes")["text"] == "Changed."
    (home / "skills" / "recipes" / "photo.txt").write_text("mine")
    assert skills.remove("recipes") and not skills.get("recipes") and not skills.remove("recipes")
    assert (home / "skills" / "recipes" / "photo.txt").exists()                   # what Tlav didn't make stays
    assert not skills.remove("..") and not skills.remove("")
    (home / "skills" / "read").mkdir()
    (home / "skills" / "read" / "SKILL.md").write_text("takes over a command")
    assert not skills.get("read")


def _site(monkeypatch, files):
    """A pretend internet: address -> bytes."""
    asked = []

    def fetch(url, **k):
        asked.append(url)
        if url not in files:
            raise online.OnlineError(f"{url} isn't there (404).")
        return {"data": files[url]}
    monkeypatch.setattr(online, "fetch", fetch)
    return asked


RAW = "https://raw.githubusercontent.com/a/b"


@pytest.mark.parametrize("link,at", [
    ("https://github.com/a/b/tree/main/skills/notes", f"{RAW}/main/skills/notes/SKILL.md"),
    ("github.com/a/b/blob/main/notes/SKILL.md", f"{RAW}/main/notes/SKILL.md"),
    ("https://github.com/a/b/blob/main/more/notes.md", f"{RAW}/main/more/notes.md"),
    (f"{RAW}/main/notes/SKILL.md", f"{RAW}/main/notes/SKILL.md"),
    ("https://example.com/notes.md", "https://example.com/notes.md"),
    ("https://example.com/notes/SKILL.md", "https://example.com/notes/SKILL.md"),
])
def test_from_a_link(monkeypatch, link, at):
    asked = _site(monkeypatch, {at: b"---\ndescription: d\n---\nDo it"})
    s = skills.fetch(link)
    assert asked == [at] and s["name"] == "notes" and s["text"] == "Do it"
    assert not skills.get("notes")                                              # looked at, not added
    _site(monkeypatch, {at: b"<!doctype html><p>hi"})
    if "example" in link:
        with pytest.raises(skills.SkillError, match="web page"):
            skills.fetch(link)


def test_a_repository_with_many_skills_asks_which(monkeypatch):
    import json
    tree = {"tree": [{"type": "blob", "path": p} for p in ("README.md", "skills/one/SKILL.md", "skills/two/SKILL.md", "skills/two/x.md")]}
    files = {"https://api.github.com/repos/a/b/git/trees/HEAD?recursive=1": json.dumps(tree).encode(),
             f"{RAW}/HEAD/skills/two/SKILL.md": b"See references/style.md and ../../secret.md", f"{RAW}/HEAD/skills/two/references/style.md": b"Be brief"}
    _site(monkeypatch, files)
    with pytest.raises(skills.Several) as e:
        skills.fetch("https://github.com/a/b")
    assert e.value.names == ["one", "two"]
    s = skills.fetch("https://github.com/a/b", "two")
    assert s["name"] == "two" and s["text"].endswith("## From references/style.md\n\nBe brief")
    # GitHub's list says no: its zip does
    zipped = _zip({"b-main/skills/one/SKILL.md": "1", "b-main/skills/two/SKILL.md": "2", "b-main/other/three/SKILL.md": "3"})
    _site(monkeypatch, {"https://codeload.github.com/a/b/zip/HEAD": zipped, "https://codeload.github.com/a/b/zip/main": zipped})
    with pytest.raises(skills.Several) as e:
        skills.fetch("https://github.com/a/b")
    assert e.value.names == ["one", "three", "two"] and skills.fetch("https://github.com/a/b", "two")["text"] == "2"
    with pytest.raises(skills.Several) as e:
        skills.fetch("https://github.com/a/b/tree/main/skills")
    assert e.value.names == ["one", "two"]
    _site(monkeypatch, files)
    tree["tree"] = tree["tree"][:1]
    files["https://api.github.com/repos/a/b/git/trees/HEAD?recursive=1"] = json.dumps(tree).encode()
    with pytest.raises(skills.SkillError, match="no SKILL.md"):
        skills.fetch("https://github.com/a/b")


def _zip(files):
    import zipfile
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w", zipfile.ZIP_DEFLATED) as z:
        for n, t in files.items():
            z.writestr(n, t)
    return b.getvalue()


def test_an_uploaded_package():
    s = skills.from_bytes(_zip({"notes/SKILL.md": "Follow style.md, not ../up.md", "notes/style.md": "Be brief", "up.md": "no", "notes/run.py": "x"}), "notes.skill")
    assert s["name"] == "notes" and "## From style.md\n\nBe brief" in s["text"] and s["text"].count("## From") == 1
    assert skills.from_bytes(_zip({"SKILL.md": "Do it"}), "my notes.zip")["name"] == "my-notes"
    two = _zip({"a-one/SKILL.md": "1", "b-two/SKILL.md": "2", "__MACOSX/a-one/SKILL.md": "x"})
    with pytest.raises(skills.Several) as e:
        skills.from_bytes(two, "x.zip")
    assert e.value.names == ["a-one", "b-two"] and skills.from_bytes(two, "x.zip", "b-two")["text"] == "2"
    assert skills.from_bytes(b"Do it", "SKILL.md")["text"] == "Do it"
    for bad in (_zip({"readme.md": "x"}), b"PK\3\4broken", _zip({"SKILL.md": "x" * 5_000_000}), b"\x89PNG\0\0", b"x" * 300_000):
        with pytest.raises(skills.SkillError):
            skills.from_bytes(bad, "x.zip")


def test_from_a_file_or_folder(tmp_path):
    (tmp_path / "notes").mkdir()
    (tmp_path / "notes" / "SKILL.md").write_text("Do it")
    (tmp_path / "p.zip").write_bytes(_zip({"packed/SKILL.md": "Do it"}))
    assert skills.fetch(str(tmp_path / "p.zip"))["name"] == "packed"
    assert skills.fetch(str(tmp_path / "notes"))["name"] == skills.fetch(str(tmp_path / "notes" / "SKILL.md"))["name"] == "notes"
    with pytest.raises(skills.SkillError):
        skills.fetch(str(tmp_path / "nothing"))


def test_a_long_skill_leaves_room_for_the_question():
    text = "\n\n".join(f"Rule {i}: " + "word " * 30 for i in range(100))
    kept, left = skills.fit(text, 500)
    assert len(kept) <= 1750 and kept.endswith("word") and 0.8 < left < 1 and text.startswith(kept)
    assert skills.fit("short", 500) == ("short", 0.0)


# ---------------------------------------------------------------- in the terminal chat

@pytest.fixture
def talk(monkeypatch):
    sent = []

    def stream(url, prompt, temperature, budget, think, on_text):
        sent.append([dict(m) for m in prompt])
        a = chat.Answer()
        a.text, a.finished = "Done.", True
        return a
    monkeypatch.setattr(chat, "stream", stream)
    monkeypatch.setattr(chat, "count_tokens", lambda url, text: None)
    c = chat.Chat("http://127.0.0.1:9", {"model": "m", "ctx": 8192})
    return SimpleNamespace(c=c, sent=sent)


def test_a_skill_goes_with_its_message_only(talk, capsys):
    talk.c.command("writing", "make this friendlier: send it now")
    first = talk.sent[0][-1]["content"]
    assert first.startswith(skills.get("writing")["text"]) and first.endswith("make this friendlier: send it now")
    talk.c.ask("And shorter?")
    assert talk.sent[1][-1]["content"] == "And shorter?" and len(talk.sent[1]) == 3
    talk.c.command("save", "s")
    talk.c.command("load", "s")
    assert talk.c.messages[0]["skill"] == "writing"
    talk.c.messages = talk.c.messages[:2]
    capsys.readouterr()
    talk.c._show_end()
    out = capsys.readouterr().out
    assert "/writing make this friendlier" in out and "Add no facts" not in out
    talk.c.retry()
    assert talk.sent[-1][-1]["content"] == first and talk.c.messages[0]["typed"] == "make this friendlier: send it now"


def test_a_skill_with_a_file_or_the_chat_itself(talk, tmp_path, capsys):
    talk.c.command("summarise", "")
    assert not talk.sent and "/summarise" in capsys.readouterr().out              # nothing to work on yet: says how
    f = tmp_path / "n.txt"
    f.write_text("The vault opens on 4 May.")
    talk.c.command("file", str(f))
    talk.c.command("summarise", "")
    got = talk.sent[0][-1]["content"]
    assert "The vault opens on 4 May." in got and skills.get("summarise")["text"] in got and got.endswith("Do this for the attached file.")
    talk.c.command("summarise", "")
    assert talk.sent[1][-1]["content"].endswith("Do this for our conversation so far.")


def test_skills_are_listed_and_a_typo_finds_them(talk, capsys):
    skills.save("recipes", "Cook from leftovers", "Go")
    talk.c.command("skills", "")
    out = capsys.readouterr().out
    assert "/writing" in out and "/recipes" in out and "Cook from leftovers" in out
    talk.c.command("skills", "recipes")
    assert "Go" in capsys.readouterr().out
    talk.c.command("writng", "")
    assert "Did you mean /writing?" in capsys.readouterr().out and not talk.sent


def test_the_package_and_the_offline_pack_carry_them(tmp_path):
    import zipfile
    from pathlib import Path
    from tlav import pack
    assert "data/skills/*.md" in (Path(chat.__file__).parent.parent / "pyproject.toml").read_text()
    names = zipfile.ZipFile(io.BytesIO(pack.make_wheel(tmp_path).read_bytes())).namelist()
    assert {f"tlav/data/skills/{s['name']}.md" for s in skills.all_skills()} <= set(names)


# ---------------------------------------------------------------- the web chat's helper, and the news

def test_the_page_can_change_skills_and_another_device_cant(monkeypatch):
    from tlav import switcher
    code, got = switcher.own_skills("save", {"name": "Recipes", "description": "Cook", "text": "Run scripts/x.py"}, far=False)
    assert code == 200 and got["skill"]["more"] and [s["name"] for s in got["skills"] if s["own"]] == ["recipes"]
    assert switcher.own_skills("save", {"name": "recipes", "text": "x"}, far=False)[0] == 422
    assert switcher.own_skills("save", {"name": "recipes", "text": "x", "replace": True}, far=False)[0] == 200
    for what in ("save", "remove", "look", "read"):
        assert switcher.own_skills(what, {"name": "recipes", "text": "x"}, far=True)[0] == 403
    for link in ("/etc/passwd", "~/.ssh/id", "file:///etc/passwd", ""):              # a page may not read this computer's files
        assert switcher.own_skills("look", {"link": link}, far=False)[0] == 422
    assert switcher.own_skills("read", {"name": "my notes.md", "data": "RG8gaXQ="}, far=False)[1]["skill"]["name"] == "my-notes"
    import base64
    two = base64.b64encode(_zip({"a-one/SKILL.md": "1", "b-two/SKILL.md": "2"})).decode()
    assert switcher.own_skills("read", {"name": "x.zip", "data": two}, far=False) == (200, {"several": ["a-one", "b-two"]})
    assert switcher.own_skills("read", {"name": "x.zip", "data": two, "pick": "a-one"}, far=False)[1]["skill"]["text"] == "1"
    assert switcher.own_skills("read", {"name": "x.zip", "data": "!"}, far=False)[0] == 422
    assert switcher.own_skills("remove", {"name": "recipes"}, far=False)[0] == 200
    assert switcher.own_skills("remove", {"name": "recipes"}, far=False)[0] == 404


def test_your_own_skills_arent_in_the_file_everyone_can_read(home):
    import json
    from tlav import web
    skills.save("secret-plan", "Mine", "Private")
    data = json.loads((web.prepare({"model": "m"}) / "tlav.json").read_text())
    assert [s["name"] for s in data["skills"]] == [s["name"] for s in skills.all_skills() if not s["own"]] and "Private" not in json.dumps(data)


@pytest.mark.parametrize("wide,colour", [(100, True), (60, True), (40, True), (100, False)])
def test_the_news_is_shown_once_and_fits(talk, monkeypatch, capsys, wide, colour):
    import re
    monkeypatch.setattr(chat, "width", lambda: wide)
    monkeypatch.setattr(chat, "_COLOR", colour)
    monkeypatch.setattr(chat.sys, "stdin", SimpleNamespace(isatty=lambda: True))
    talk.c.news()
    out = re.sub(r"\x1b\[[0-9;]*m", "", capsys.readouterr().out)
    assert "/writing" in out
    if "╭" in out:
        assert len({len(ln) for ln in out.strip("\n").split("\n")}) == 1 and all(len(ln) <= wide for ln in out.split("\n"))
    talk.c.news()
    assert capsys.readouterr().out == ""


# ---------------------------------------------------------------- /tlav

def _ways():
    import json
    from pathlib import Path
    return json.loads((Path(__file__).parent / "ways.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("q,way", _ways()["ways"])
def test_which_way_a_question_goes(q, way):
    from tlav import best
    assert best.way(q) == way
    assert best.way(q, files=True) == "steps"


@pytest.mark.parametrize("text,n", _ways()["numbers"])
def test_the_number_an_answer_ends_on(text, n):
    from tlav import best
    assert best.number(text) == n


def test_which_answer_most_tries_agree_on():
    from tlav import best
    assert best.agree(["Answer: 5", "Answer: 7", "Answer: 7.0"]) == (1, 2)
    assert best.agree(["Answer: 5", "Answer: 6", "Answer: 7"]) == (0, 1)
    assert best.agree(["no idea", "hm", "?"]) == (0, 0) and best.agree(["no idea", "Answer: 3", "?"]) == (1, 1)


@pytest.fixture
def tries(monkeypatch):
    """A chat whose model gives these answers, one after another."""
    def make(*answers):
        left, sent = list(answers), []

        def stream(url, prompt, temperature, budget, think, on_text):
            sent.append(([dict(m) for m in prompt], temperature, getattr(on_text, "settings", None)))
            a = chat.Answer()
            a.text, a.finished = left.pop(0), True
            return a
        monkeypatch.setattr(chat, "stream", stream)
        monkeypatch.setattr(chat, "count_tokens", lambda url, text: None)
        return chat.Chat("http://127.0.0.1:9", {"model": "m", "ctx": 8192}), sent
    return make


@pytest.mark.parametrize("answers,kept,said", [
    (("a\nAnswer: 12", "b\nAnswer: 12", "c\nAnswer: 12"), "a\nAnswer: 12", "all three tries got the same result"),
    (("a\nAnswer: 12", "b\nAnswer: 9", "c\nAnswer: 12"), "a\nAnswer: 12", "two of three"),
    (("a\nAnswer: 12", "b\nAnswer: 9", "c\nAnswer: 9"), "b\nAnswer: 9", "here is theirs"),
    (("a\nAnswer: 12", "b\nAnswer: 9", "c\nAnswer: 7"), "a\nAnswer: 12", "don't trust this one"),
])
def test_a_sum_is_worked_out_three_times(tries, capsys, answers, kept, said):
    c, sent = tries(*answers)
    c.command("tlav", "Tom has 3 boxes with 5 eggs each and breaks 3. How many are left?")
    out = " ".join(capsys.readouterr().out.split())
    assert len(sent) == 3 and said in out and c.messages[-1]["content"] == c.last == kept and len(c.messages) == 2
    assert sent[1][0] == sent[2][0] == sent[0][0] and sent[1][2] != sent[2][2]           # the same question, another roll of the dice
    assert sent[0][0][-1]["content"].endswith("Answer: <the answer>") and c.messages[0]["typed"].startswith("Tom has")


def test_facts_are_looked_up_after_one_yes(tries, monkeypatch, capsys):
    from tlav import config, ui
    asked, searched = [], []
    monkeypatch.setattr(chat.sys, "stdin", SimpleNamespace(isatty=lambda: True))
    monkeypatch.setattr(ui, "ask", lambda *a, **k: asked.append(a) or True)
    monkeypatch.setattr(online, "install_in_background", lambda: False)
    monkeypatch.setattr(online, "search", lambda q, *a, **k: searched.append(q) or {
        "note": "", "results": [{"title": "Dracula", "url": "https://x.org/d", "site": "x.org", "date": "", "n": 1, "text": "By Bram Stoker."}]})
    c, sent = tries("Bram Stoker [1].", "Jules Verne.", "You did.", "hm")
    c.command("tlav", "Who wrote Dracula?")
    assert searched == ["Who wrote Dracula?"] and "By Bram Stoker." in sent[0][0][-1]["content"] and c.messages[0]["skill"] == "tlav"
    c.command("tlav", "Who wrote Around the World in Eighty Days?")
    assert len(asked) == 1 and len(searched) == 2
    c.command("tlav", "Who stole my wallet?")                                     # about the person: never sent
    assert len(searched) == 2 and "Who stole my wallet?" in sent[-1][0][-1]["content"]
    # the search turned it away: answered all the same, and said so
    monkeypatch.setattr(online, "search", lambda *a, **k: (_ for _ in ()).throw(online.OnlineError("not now")))
    capsys.readouterr()
    c.command("tlav", "Who wrote Emma?")
    assert "not looked up" in capsys.readouterr().out and len(sent) == 4
    online.allow(False)
    c.command("skills", "")
    assert config.load_state()["best_online"] == "on" and not c._may_look_up()    # `tlav web off` counts for /tlav too


def test_a_no_is_remembered(tries, monkeypatch):
    from tlav import ui
    asked = []
    monkeypatch.setattr(chat.sys, "stdin", SimpleNamespace(isatty=lambda: True))
    monkeypatch.setattr(ui, "ask", lambda *a, **k: asked.append(a) or False)
    monkeypatch.setattr(online, "search", lambda *a, **k: 1 / 0)
    c, sent = tries("Stoker", "Verne")
    c.command("tlav", "Who wrote Dracula?")
    c.command("tlav", "Who wrote Nana?")
    assert len(asked) == 1 and len(sent) == 2 and online.allowed() is None        # /search still asks for itself
