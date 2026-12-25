"""Christmas 2026: on from 24 to 28 December, then gone by itself, in the terminal and on the page alike."""
import re
from datetime import date
from pathlib import Path

from tlav import chat, season

PAGE = (Path(__file__).parent.parent / "tlav" / "web" / "index.html").read_text(encoding="utf-8")


def test_it_comes_and_goes_by_itself(monkeypatch):
    monkeypatch.delenv("TLAV_XMAS", raising=False)
    on = [d for d in range(20, 32) if season.christmas(date(2026, 12, d))]
    assert on == [24, 25, 26, 27, 28]
    assert not season.christmas(date(2027, 1, 1)) and not season.christmas(date(2027, 12, 25))
    monkeypatch.setenv("TLAV_XMAS", "off")
    assert not season.christmas(date(2026, 12, 25))


def test_the_page_uses_the_same_days():
    first, last = re.search(r"n >= (\d{8}) && n <= (\d{8})", PAGE).groups()
    assert (first, last) == (f"{season.FIRST:%Y%m%d}", f"{season.LAST:%Y%m%d}")


def test_the_terminal_wears_a_hat_only_then_and_it_fits(monkeypatch, capsys):
    monkeypatch.setattr(chat, "_COLOR", True)
    c = chat.Chat.__new__(chat.Chat)
    c.info, c.ctx, c.think, c.reasons = {"model": "M", "quant": "Q4_K_M"}, 8192, False, False
    for w in (40, 60, 120):
        monkeypatch.setattr(chat, "width", lambda w=w: w)
        monkeypatch.setattr(season, "christmas", lambda today=None: True)
        c.header()
        out = re.sub(r"\x1b\[[0-9;]*m", "", capsys.readouterr().out)
        assert "Merry Christmas" in out and max(map(len, out.splitlines())) < w
        monkeypatch.setattr(season, "christmas", lambda today=None: False)
        c.header()
        assert "Christmas" not in capsys.readouterr().out
