"""Every chat model Tlav lists shows its quality after compression and how it will run here."""
import dataclasses

from tlav import catalog, cli, hardware, planner


def plans():
    return planner.candidates(hardware.simulated(16), 20.0)


def test_the_facts_of_a_plan():
    p = plans()[0]
    f = cli._facts(p)
    assert p.quality < p.quality_original                       # compression costs a little
    assert abs(p.quality_original * p.quant.retention - p.quality) < 1e-6
    assert f"{p.quant.retention * 100:.1f}%" in f["quality_line"] and "uncompressed" in f["quality_line"]
    assert "tokens/s" in f["speed_line"] and "100 words in ~" in f["speed_line"]
    assert "context" in f["runs_line"] and "GB" in f["runs_line"]
    assert [cli._feel(t) for t in (20, 8, 3, 1)] == ["fast", "comfortable", "steady", "slow"]


def test_estimated_models_are_marked():
    p = plans()[0]
    p = dataclasses.replace(p, model=dataclasses.replace(p.model, estimated=True))
    assert cli._facts(p)["quality"].startswith("~") and "~" in cli._facts(p)["quality_line"]


def test_the_graphics_card_is_named():
    p = dataclasses.replace(plans()[0], gpu_layers=10)
    assert "card 10/" in cli._facts(p)["runs_line"]


def test_every_listed_model_shows_it(monkeypatch, capsys):
    ps = plans()
    for wide in (True, False):
        monkeypatch.setattr(cli.sys.stdout, "isatty", lambda: True, raising=False)
        monkeypatch.setattr(cli.ui, "width", lambda: 140 if wide else 80)
        cli._print_plans(ps, 7)
        out = capsys.readouterr().out
        shown = ps[:7]
        assert len(shown) >= 3
        for p in shown:
            assert f"({p.quality_original:.0f}" in out or f"({p.quality_original:.0f} uncompressed" in out
        assert out.count("%") >= len(shown)


def test_the_setup_picker_shows_one_short_line_per_model(monkeypatch, capsys):
    monkeypatch.setattr("builtins.input", lambda *_: "2")
    ps = plans()[:3]
    k = cli._pick_one("Which model?", [cli._choice_row(p, t) for p, t in zip(ps, ["recommended", "fastest", ""])])
    out = capsys.readouterr().out
    lines = [ln for ln in out.splitlines() if ln.strip()[:1].isdigit()]
    assert k == 1 and len(lines) == 3
    for p, ln in zip(ps, lines):
        assert p.model.name in ln and "GB" in ln and "tokens/s" in ln and "quality" in ln
        assert not any(w in ln for w in ("uncompressed", "keeps", "context", "100 words", p.quant.name))
        assert len(ui_plain(ln)) <= 100


def ui_plain(s):
    import re
    return re.sub(r"\x1b\[[0-9;]*m", "", s)


def test_json_has_the_facts():
    d = plans()[0].to_dict()
    assert {"quality_original", "retention", "bpw", "seconds_per_100_words"} <= set(d)
    assert catalog.QUANT_BY_NAME[d["quant"]].retention == d["retention"] or abs(d["retention"] - catalog.QUANT_BY_NAME[d["quant"]].retention) < 1e-3
