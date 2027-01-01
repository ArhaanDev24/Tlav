"""Tlav Hands: files stay inside the person's own folders, nothing is lost, everything can be undone."""
import os
import platform
import shutil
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


# ------------------------------------------------------------------ folders the person adds

@pytest.fixture
def more(tmp_path, monkeypatch):
    """A computer with its six folders, and a work folder somewhere else."""
    from tlav.hands import places as P
    monkeypatch.setenv("TLAV_HOME", str(tmp_path / "tlavhome"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    me = tmp_path / "me"
    monkeypatch.setattr(F.Path, "home", classmethod(lambda cls: cls(me)))
    monkeypatch.setattr(P, "_system", lambda: [tmp_path / "Windows"])
    for d in ("me/Downloads", "me/Documents", "me/.Trash", "lab/experiments/deep", "lab/memory", "Windows/inner", "tlavhome"):
        (tmp_path / d).mkdir(parents=True)
    monkeypatch.setattr(F, "folders", lambda: {n: (me / n).resolve() for n in ("Downloads", "Documents")})
    monkeypatch.setattr(F, "put_in_bin", lambda p, undo: (p.rename(tmp_path / ("bin-" + p.name)), undo.append(("bin", str(p), str(tmp_path / ("bin-" + p.name))))))
    (me / "Downloads" / "a.txt").write_text("a")
    (tmp_path / "lab/experiments/city47.py").write_text("print('47')\n")
    (tmp_path / "lab/experiments/deep/b.txt").write_text("b")
    (tmp_path / "lab/memory/watson.txt").write_text("the truth")
    return P, tmp_path / "lab"


def disk(d):
    return {p.relative_to(d).as_posix(): p.read_bytes() for p in d.rglob("*") if p.is_file()}


def test_a_folder_is_closed_until_the_person_adds_it(more):
    P, lab = more
    e = lab / "experiments"
    with pytest.raises(F.NotAllowed, match="isn't allowed in"):
        F.Files().read(str(e / "city47.py"))
    assert P.add(str(e)) == {"name": "experiments", "path": str(e), "change": False}
    f = F.Files()
    assert "47" in f.read(str(e / "city47.py")) and "47" in f.read("experiments/city47.py") and "experiments/city47.py" in f.find("47')")
    assert f"experiments/ (2 inside, read only, is {e})" in f.home()
    assert f.short(f"{e}{os.sep}deep{os.sep}b.txt") == "experiments/deep/b.txt" and f.short("Downloads/a.txt") == "Downloads/a.txt"
    with pytest.raises(F.NotAllowed):
        f.read(str(lab / "memory" / "watson.txt"))                          # its neighbour stays closed
    with pytest.raises(F.NotAllowed):
        f.read("experiments/../memory/watson.txt")


def test_read_only_holds_for_every_action(more):
    P, lab = more
    P.add(str(lab / "experiments"))
    before = disk(lab)
    f = F.Files()
    for do in (lambda: f.write("experiments/new.txt", "x"), lambda: f.write("experiments/deep/b.txt", "x"), lambda: f.write("experiments/deep/b.txt", "x", True), lambda: f.make_folder("experiments/x/y"),
               lambda: f.make_folder("Downloads/ok1, experiments/x"), lambda: f.trash("experiments/deep/b.txt"), lambda: f.trash("experiments/deep"), lambda: f.trash("experiments/*.py"),
               lambda: f.trash("Downloads/a.txt, experiments/city47.py"), lambda: f.move("experiments/city47.py", "Downloads/"), lambda: f.move("experiments/city47.py", "experiments/c.py"),
               lambda: f.move("Downloads/a.txt", "experiments/"), lambda: f.copy("Downloads/a.txt", "experiments/"), lambda: f.copy("Downloads/a.txt", "experiments/n/m/"), lambda: f.trash("experiments"),
               lambda: f._folder(lab / "experiments" / "q"), lambda: f.write(str(lab / "experiments" / "new.txt"), "x")):
        with pytest.raises(F.FileError):
            do()
    assert disk(lab) == before and not (lab / "experiments" / "x").exists() and not (lab / "experiments" / "n").exists()
    f.copy("experiments/deep", "Documents/")                                # copying out is looking
    assert disk(lab) == before and (F.Path.home() / "Documents/deep/b.txt").read_text() == "b"


def test_read_and_change_and_undo(more):
    P, lab = more
    P.add(str(lab / "experiments"), True)
    before, f = disk(lab), F.Files()
    f.write("experiments/note.txt", "hello")
    f.move("experiments/city47.py", "experiments/old/")
    f.copy("Downloads/a.txt", "experiments/deep/")
    f.trash("experiments/deep/b.txt")
    assert f.undo_all() == [] and disk(lab) == before
    with pytest.raises(F.FileError):
        f.trash("experiments")


def test_a_read_only_folder_inside_one_that_may_change(more):
    P, lab = more
    P.add(str(lab), True)
    P.add(str(lab / "memory"))
    f, before = F.Files(), disk(lab)
    f.write("lab/free.txt", "x")
    for do in (lambda: f.write("lab/memory/watson.txt", "lies"), lambda: f.write("memory/watson.txt", "lies"), lambda: f.trash("lab/memory"), lambda: f.move("lab/memory", "lab/old"), lambda: f.trash("lab/memory/watson.txt")):
        with pytest.raises(F.FileError):
            do()
    assert {**before, "free.txt": b"x\n"} == disk(lab) and f.find("watson").count("watson.txt") == 1
    P.remove(str(lab / "memory"))
    (lab / "box").mkdir()
    shutil.move(str(lab / "memory"), str(lab / "box"))
    P.add(str(lab / "box" / "memory"))
    with pytest.raises(F.NotAllowed, match="memory is inside it"):
        F.Files().trash("lab/box")


def test_taken_away_in_the_middle_of_a_job(more):
    P, lab = more
    P.add(str(lab / "experiments"), True)
    f = F.Files()
    f.write("experiments/one.txt", "1")
    P.update("experiments", False)
    f.refresh()
    with pytest.raises(F.NotAllowed, match="read only"):
        f.write("experiments/two.txt", "2")
    P.remove("experiments")
    f.refresh()
    with pytest.raises(F.FileError):
        f.read("experiments/one.txt")
    with pytest.raises(F.NotAllowed):
        f.read(str(lab / "experiments" / "one.txt"))
    assert P.saved() == []


def test_a_drive_that_isnt_connected(more):
    P, lab = more
    P.add(str(lab / "experiments"))
    (lab / "experiments").rename(lab / "gone")
    f = F.Files()
    assert P.shown()[0]["there"] is False and "not connected now" in f.home()
    for name in ("experiments/city47.py", str(lab / "experiments" / "city47.py")):
        with pytest.raises(F.Away, match="can't be reached right now"):
            f.read(name)
    (lab / "gone").rename(lab / "experiments")
    f.refresh()
    assert "47" in f.read("experiments/city47.py")
    with pytest.raises(F.FileError, match="There is no"):
        f.read("experiments/nothere.py")


def test_folders_that_are_never_accepted(more, tmp_path):
    P, lab = more
    (lab / ".secret" / "in").mkdir(parents=True)
    (lab / "f.txt").write_text("x")
    for bad in ("", "experiments", str(tmp_path / "nope"), str(lab / "f.txt"), os.path.abspath(os.sep), str(tmp_path / "me"), str(tmp_path), str(tmp_path / "Windows"), str(tmp_path / "Windows" / "inner"),
                str(tmp_path / "tlavhome"), str(lab / ".secret"), str(lab / ".secret" / "in"), str(tmp_path / "me" / "Downloads"), "a\x00b"):
        with pytest.raises(P.PlaceError):
            P.add(bad)
    assert P.saved() == []
    from tlav import config
    config.save_state(hands_folders=[{"name": "sys", "path": str(tmp_path / "Windows"), "change": True}, {"name": "r", "path": "rel"}, 7, {"name": "x"}])          # written by hand
    assert P.saved() == [] and list(F.Files().roots) == ["Downloads", "Documents"]
    config.save_state(hands_folders="odd")
    assert P.saved() == []


def test_names_that_dont_confuse_the_ai(more):
    P, lab = more
    for n, want in (("a, b = c", "a b c"), ("Documents", "Documents 2"), ("home", "home folder"), ("Käse (neu)", "Käse (neu)")):
        (lab / n).mkdir()
        assert P.add(str(lab / n))["name"] == want
    assert P.add(str(lab / "home"), True)["change"] is True and len(P.saved()) == 4          # the same one again: only what it may do changes
    from tlav.hands import loop as L
    names = list(F.Files().roots)
    assert L.parse("DO: move Downloads/a.txt to Documents 2/", names) == ("move", ["Downloads/a.txt", "Documents 2/"])
    assert L.parse(r"DO: write D:\AILab\note.txt: hello: you", names) == ("write", [r"D:\AILab\note.txt", "hello: you"])
    assert L.parse("DO: write Desktop/note.txt: hello: you") == ("write", ["Desktop/note.txt", "hello: you"])


@pytest.mark.skipif(os.name == "nt", reason="links need special rights on Windows")
def test_links_and_added_folders(more):
    P, lab = more
    P.add(str(lab / "experiments"))
    (F.Path.home() / "Downloads" / "way").symlink_to(lab / "experiments")
    (lab / "experiments" / "deep" / "out").symlink_to(lab / "memory")
    (lab / "experiments" / "leak.txt").symlink_to(lab / "memory" / "watson.txt")
    f = F.Files()
    for do in (lambda: f.write("Downloads/way/x.txt", "x"), lambda: f.trash("Downloads/way/city47.py")):
        with pytest.raises(F.NotAllowed):
            do()
    f.copy("experiments/deep", "Documents/")
    assert not (F.Path.home() / "Documents/deep/out").exists()              # what a link outside leads to doesn't come along
    assert "truth" not in f.find("the truth").replace("'the truth'", "")
    with pytest.raises(P.PlaceError):
        (lab / "toTlav").symlink_to(F.Path.home())
        P.add(str(lab / "toTlav"))


def test_doubled_slashes(more):
    P, lab = more
    P.add(str(lab / "experiments"))
    f = F.Files()
    assert "47" in f.read("experiments//city47.py") and "47" in f.read(str(lab / "experiments" / "city47.py").replace(os.sep, os.sep * 2))
    assert "47" in f.read("experiments\\\\city47.py") and f.list("experiments//deep").startswith("In experiments/deep (1)")


def test_long_files_are_read_in_parts(fs):
    d = fs.roots["Documents"]
    (d / "long.py").write_text("a" * 5000 + "b" * 916)
    one = fs.read("Documents/long.py")
    assert "part 1 of 2" in one and "read Documents/long.py part 2" in one and "b" * 9 not in one
    assert "b" * 916 in fs.read("Documents/long.py part 2") and "the end" in fs.read("Documents/long.py (part 2)")
    with pytest.raises(F.FileError, match="only 2 parts"):
        fs.read("Documents/long.py part 3")
    (d / "plan part 2").write_text("me")
    assert "me" in fs.read("Documents/plan part 2") and "part" not in fs.read("Desktop/todo.txt")


def test_folders_a_job_names(more):
    P, lab = more
    e = lab / "experiments"
    assert P.named(f"Read {e / 'city47.py'}. Stay within {e}. Do not use the web, and/or guess") == [e]
    (lab / "My Work").mkdir()
    assert P.named(f"Look in {lab / 'My Work'} and tell me") == [lab / "My Work"]
    assert P.named("Put PDFs from Downloads/x into Documents, see https://example.com/etc or 5/6") == []


@pytest.mark.skipif(os.name != "nt", reason="Windows only")
def test_windows_ways_of_writing(more):
    P, lab = more
    P.add(str(lab / "experiments").upper())
    f = F.Files()
    n = P.saved()[0]["name"]
    assert "47" in f.read(str(lab / "experiments" / "city47.py").replace("\\", "\\\\")) and "47" in f.read(str(lab / "experiments").lower().replace("\\", "/") + "/city47.py")
    assert f.short(str(lab / "experiments" / "city47.py")).lower() == f"{n}/city47.py".lower()
    assert any(k.startswith("C") for k in P.drives()) and "C:" in P.look("")["home"]
    import subprocess
    subprocess.run(["cmd", "/c", "mklink", "/J", str(lab / "experiments" / "jump"), str(lab / "memory")], check=True, capture_output=True)
    with pytest.raises(F.NotAllowed):
        f.read(f"{n}/jump/watson.txt")
    assert "watson" not in f.find("watson").replace("'watson'", "")
