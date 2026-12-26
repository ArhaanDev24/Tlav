"""Tlav Hands: files stay inside the person's own folders, nothing is lost, everything can be undone."""
import os
import platform
import sys

import pytest

from tlav.hands import files as F
from tlav.hands.rules import risk, secret


@pytest.fixture
def fs(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    if platform.system() == "Darwin":                     # never the real bin of the computer the tests run on
        monkeypatch.setattr(F.Path, "home", classmethod(lambda cls: cls(tmp_path)))
        (tmp_path / ".Trash").mkdir()
    for n in ("Downloads", "Documents", "Desktop"):
        (tmp_path / "h" / n).mkdir(parents=True)
    d = tmp_path / "h" / "Downloads"
    for n in ("a.pdf", "b.PDF", "c.jpg", "one, two.txt"):
        (d / n).write_bytes(n.encode() * 10)
    (tmp_path / "h" / "Desktop" / "todo.txt").write_bytes("Käse\r\nbread".encode())
    (tmp_path / "secret.txt").write_text("not yours")
    return F.Files({n: tmp_path / "h" / n for n in ("Downloads", "Documents", "Desktop")})


def tree(fs):
    return {f"{n}/{p.relative_to(r).as_posix()}": p.read_bytes() for n, r in fs.roots.items() for p in r.rglob("*") if p.is_file()}


@pytest.mark.parametrize("bad", ["../secret.txt", "Downloads/../../secret.txt", "/etc/passwd", "C:/Windows/win.ini", "~/../secret.txt", "secret.txt",
                                 "Downloads/.hidden", "Downloads/../../../secret.txt", "", "..", "Downloads/a\x00b"])
def test_nothing_outside_the_persons_folders(fs, bad):
    for do in (fs.read, fs.trash, lambda x: fs.move(x, "Documents/"), lambda x: fs.write(x, "x"), lambda x: fs.move("Downloads/a.pdf", x) if x else fs.read(x)):
        with pytest.raises(F.FileError):
            do(bad)


@pytest.mark.skipif(os.name == "nt", reason="links need special rights on Windows")
def test_a_link_doesnt_lead_out(fs, tmp_path):
    (fs.roots["Downloads"] / "out").symlink_to(tmp_path)
    for do in (lambda: fs.read("Downloads/out/secret.txt"), lambda: fs.write("Downloads/out/new.txt", "x"), lambda: fs.move("Downloads/a.pdf", "Downloads/out/")):
        with pytest.raises(F.FileError):
            do()
    assert not (tmp_path / "new.txt").exists() and "secret" not in fs.find("not yours")


def test_move_many_copy_write_and_take_it_all_back(fs):
    before = tree(fs)
    assert fs.move("Downloads/*.pdf", "Documents/Papers").startswith("Moved 2")
    assert set(tree(fs)) >= {"Documents/Papers/a.pdf", "Documents/Papers/b.PDF"}
    fs.copy("Downloads/c.jpg", "Documents/Backup/")
    fs.write("Desktop/new.txt", "hello")
    fs.write("Desktop/todo.txt", "call Mum", add=True)
    assert tree(fs)["Desktop/todo.txt"] == "Käse\r\nbread\r\ncall Mum\r\n".encode()
    fs.move("Downloads/c.jpg", "Downloads/d.jpg")
    assert fs.undo_all() == [] and tree(fs) == before
    assert not (fs.roots["Documents"] / "Papers").exists() and not (fs.roots["Documents"] / "Backup").exists()


def test_never_over_another_file(fs):
    fs.write("Documents/a.pdf.txt", "mine")
    (fs.roots["Documents"] / "a.pdf").write_text("mine")
    before = tree(fs)
    for a, b in (("Downloads/a.pdf", "Documents/"), ("Downloads/a.pdf", "Documents/a.pdf"), ("Downloads/*.pdf", "Documents")):
        for do in (fs.move, fs.copy):
            with pytest.raises(F.FileError):
                do(a, b)
    assert tree(fs) == before                          # *.pdf too: all or nothing


def test_changed_since_is_left_alone(fs):
    fs.write("Desktop/new.txt", "hello")
    (fs.roots["Desktop"] / "new.txt").write_text("I wrote more")
    assert any("changed since" in x for x in fs.undo_all())
    assert (fs.roots["Desktop"] / "new.txt").read_text() == "I wrote more"


@pytest.mark.skipif(platform.system() == "Windows", reason="the Recycle Bin is tested on its own")
def test_the_bin_and_back(fs):
    fs.trash("Downloads/one, two.txt")
    fs.trash("Downloads/a.pdf, Downloads/c.jpg")
    assert set(tree(fs)) == {"Downloads/b.PDF", "Desktop/todo.txt"}
    if platform.system() == "Linux":
        info = os.path.join(os.environ["XDG_DATA_HOME"], "Trash", "info", "a.pdf.trashinfo")
        assert "Path=" in open(info).read() and "DeletionDate=" in open(info).read()
    assert fs.undo_all() == [] and "Downloads/a.pdf" in tree(fs) and "Downloads/one, two.txt" in tree(fs)


@pytest.mark.skipif(platform.system() != "Windows", reason="Windows' own bin")
def test_the_recycle_bin(fs):
    fs.trash("Downloads/a.pdf")
    assert not (fs.roots["Downloads"] / "a.pdf").exists()
    assert "Recycle Bin" in fs.undo_all()[0]


def test_the_folders_themselves_stay(fs):
    for do in (lambda: fs.trash("Downloads"), lambda: fs.move("Downloads", "Documents/")):
        with pytest.raises(F.FileError):
            do()


def test_only_text_is_written(fs):
    for n in ("Desktop/x.exe", "Desktop/x.bat", "Desktop/x.sh", "Desktop/x.pdf", "Desktop/x"):
        with pytest.raises(F.FileError):
            fs.write(n, "x")


def test_real_folders_are_found():
    got = F.folders()
    assert all(p.is_dir() for p in got.values()) and set(got) <= set(F.NAMES)
    if sys.platform == "win32":
        assert "Documents" in got


def item(kind, name, **k):
    return dict(kind=kind, name=name, **k)


HERE = "https://shop.example.com/a"


@pytest.mark.parametrize("name", ["Buy now", "Pay", "Send", "Delete", "OK", "Yes", "Continue", "Accept all", "Save changes", "Kaufen", "Löschen", "Envoyer", "確認", "भेजें", "", "Search and buy",
                                  "Next: pay", "Install", "Close my account", "Download"])
def test_buttons_that_ask(name):
    assert risk("click", [1], item("button", name), "buy a lamp", HERE)


@pytest.mark.parametrize("name", ["Search", "Next", "Show more", "Reject all", "Necessary only", "Add to basket", "2", "Alle ablehnen"])
def test_buttons_that_only_look(name):
    assert not risk("click", [1], item("button", name), "x", HERE)


def test_links_sites_keys_and_secrets():
    link = lambda name, href: risk("click", [1], item("link", name, href=href), "find a lamp on example.com", HERE)
    assert not link("Lamps", "https://example.com/lamps") and not link("Löschpapier", "https://shop.example.com/p/12")
    for name, href in (("Log out", "https://example.com/logout"), ("x", "https://example.com/account/delete?id=3"), ("x", "https://example.com/?action=unsubscribe&u=1"),
                       ("Win", "https://evil.test/"), ("Go", "javascript:void(0)"), ("Mail us", "mailto:a@b.c"), ("example.com", "https://example.com.evil.test/")):
        assert link(name, href), href
    assert risk("open", ["https://evil.test"], job="find a lamp on example.com", here=HERE)
    assert not risk("open", ["https://example.com"], job="find a lamp on example.com")
    assert risk("press", ["enter"], item("box", "Message")) and not risk("press", ["enter"], item("box", "q", search=True))
    assert risk("press", ["ctrl+w"]) and risk("fly", ["x"]) and risk("trash", ["x"]) and risk("write", ["a", "b"], exists=True)
    for n in ("Password", "Card number", "CVV", "Passwort", "PIN", "IBAN"):
        assert secret(item("box", n)), n
    assert not secret(item("box", "Shipping town")) and not secret(item("box", "Search"))


def test_a_wrong_path_says_what_there_is(fs):
    (fs.roots["Downloads"] / "setup.exe").write_text("x")
    (fs.roots["Downloads"] / "Holiday photos.zip").write_text("x")
    for wrong, right in (("Documents/Installer.exe", "Downloads/setup.exe"), ("Downloads/Holliday photo.zip", "Downloads/Holiday photos.zip"), ("Documents/setup.exe", "Did you mean: Downloads/setup.exe")):
        with pytest.raises(F.FileError) as e:
            fs.path(wrong)
        assert right in str(e.value)
    with pytest.raises(F.FileError) as e:
        fs.path("Documents/zzz")
    assert str(e.value) == "There is no 'Documents/zzz'."
