"""The LLIB app's page: it fills and centres the window at any width, the run page doesn't redraw what
hasn't changed, and a search that couldn't reach Hugging Face says so instead of "try other words"."""
import json
import re
from pathlib import Path

from tlav.llib import app, find

PAGE = (Path(__file__).resolve().parent.parent / "tlav" / "web" / "llib.html").read_text(encoding="utf-8")
CSS = PAGE.split("<style>")[1].split("</style>")[0]


def rule(selector: str) -> str:
    m = re.search(r"(?m)^" + re.escape(selector) + r" \{([^}]*)\}", CSS)
    assert m, selector
    return m.group(1)


def test_the_app_is_centred_and_the_page_fills_its_column():
    # users saw everything pushed to one side: the page was capped at 980px and left-aligned beside the
    # sidebar, leaving a wide empty band on big screens
    main = rule("main")
    assert "max-width: 980px" not in main and "max-width" not in main
    a = rule(".app")
    assert "margin: 0 auto" in a and "max-width: var(--wide)" in a
    assert re.search(r"--wide: \d{4}px", CSS)
    # the pet stays by the app's corner on a very wide screen, not at the far edge of the window
    assert "var(--wide)" in rule(".pet")


def test_narrow_windows_still_get_one_column_and_buttons_that_wrap():
    small = CSS[CSS.index("@media (max-width: 860px)"):]
    assert ".app { grid-template-columns: 1fr; }" in small
    assert ".mrow .acts { display: flex; flex-wrap: wrap" in small     # three actions fit a phone
    assert "@media (max-width: 1040px) { .run { grid-template-columns: 1fr;" in CSS


def test_the_run_page_only_changes_what_changed():
    draw = PAGE[PAGE.index("  function drawRun() {"):PAGE.index("  // the run's picture")]
    assert 'rSteps").innerHTML' not in draw and "stagesInto(" in draw   # rows rose again on every poll
    assert "log.textContent !== text" in draw
    st = PAGE[PAGE.index("  const status = () => {"):PAGE.index("  const load = async")]
    assert "html === statusWas" in st                              # the running dot kept restarting


def test_a_search_with_no_answer_from_the_hub_is_offline_not_empty():
    fam = find.Family("a/small", "Small", 1.0, ["a/small"])          # no known lab models: only the hub

    def down(root, word=""):
        raise OSError("no network")
    assert find.search(["maths"], 64, families=[fam], get=down) == ([], True)
    calls = {"n": 0}

    def some(root, word=""):
        calls["n"] += 1
        if calls["n"] == 1:
            raise OSError("busy")
        return []
    opts, offline = find.search(["maths", "code"], 64, families=[fam], get=some)
    assert calls["n"] > 1 and not offline


def test_the_page_hears_about_it(monkeypatch):
    monkeypatch.setattr(find, "search", lambda skills, ram, families=None: ([], True))
    out = app.families_for(["maths"])
    assert out == {"offline": True, "options": []}
    json.dumps(out)
    assert "r.offline" in PAGE and "Couldn't reach Hugging Face" in PAGE
