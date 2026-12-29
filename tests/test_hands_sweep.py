"""Bugs found by reading Tlav Hands again after its first release (0.23.0). Each failed before its fix."""
import pytest

from tlav.hands import browser as B
from tlav.hands import files as F
from tlav.hands import loop as L

from test_hands_loop import Page, fs, go  # noqa: F401


@pytest.mark.parametrize("url,local", [("http://127.0.0.1:8979/", True), ("http://localhost:28765/", True), ("https://192.168.1.1", True), ("http://10.0.0.5/x", True), ("http://169.254.169.254/latest", True),
                                       ("http://[::1]:80/", True), ("http://router.lan/", True), ("http://2130706433/", True), ("http://printer/", True), ("https://example.com/", False), ("https://1.1.1.1/", False)])
def test_what_counts_as_the_home_network(url, local):
    assert B.at_home(url) is local


@pytest.mark.parametrize("mode", ["auto", "full"])
def test_hands_never_goes_to_this_computers_own_pages_by_itself(mode):
    """A page (or the AI) that leads to Tlav's own chat, or to the router: not even in full control."""
    for order in ("open 127.0.0.1:8979", "open http://localhost:28765/", "open http://192.168.1.1/admin", "click 1 More"):
        p = Page([{"kind": "link", "name": "More", "href": "http://192.168.1.1/reboot"}])
        _e, cards, _j, m = go([order, "done: ok", "done: ok"], page=p, mode=mode, text="read the news")
        assert not p.did and not cards and "home network" in m.asked[1][1]["content"], (mode, order)


def test_the_persons_own_words_may_name_it():
    p = Page([])
    go(["open http://192.168.1.1/", "done: ok", "done: ok"], page=p, text="open 192.168.1.1 and tell me the name of the router")
    assert p.did == [("open", "http://192.168.1.1/")]


def test_a_named_address_keeps_its_capital_letters():
    assert L.one_site("read https://Video.Test/watch?v=AbC9 for me") == "https://Video.Test/watch?v=AbC9"
    assert L.one_site("read a.test/One and a.test/One again") == "a.test/One"


@pytest.mark.parametrize("job", ["look up what node.js is", "find out what main.py does", "search for script.sh help"])
def test_code_names_are_no_websites(job):
    assert L.one_site(job) == ""


def test_a_named_site_that_doesnt_open_says_so():
    p = Page([])
    p.open = lambda url: "that page couldn't be opened (net::ERR_NAME_NOT_RESOLVED)"
    _e, _c, _j, m = go(["done: ok"] * 2, page=p, text="read nothere.test")
    assert "couldn't be opened" in m.asked[0][1]["content"] and "no website yet" in m.asked[0][1]["content"]


def test_what_it_remembers_never_overfills_a_small_model():
    p = Page([{"kind": "link", "name": "Next", "href": "https://shop.test/2"}])
    job = L.Job("compare the prices", type("M", (), {"ctx": 4096})(), "web", "auto", F.Files({}), lambda: p)
    job.web, p.last["url"] = p, "https://shop.test/99"
    job.seen = {f"https://shop.test/{i}": ("Shop", ["price 5 " + "x" * 680] * 5) for i in range(12)}
    job.done = ["did something " + "y" * 400] * 14
    letters = sum(len(m["content"]) for m in job._question("screen " * 4000))
    assert letters < (4096 - 500) * 3.2


def test_several_new_folders_with_the_real_windows_open(fs):  # noqa: F811
    class Desk:
        stopped = None

        def show(self, *a, **k):
            return None

        def spot(self, f):
            return None

        def close(self, keep=None):
            pass
    m = L.Job("x", None, "files", "auto", fs, desk=Desk())
    m._after("make folder", ["Downloads/A, Downloads/B, .hidden/C"])
    m._after("make folder", [".hidden"])


def test_deleting_or_moving_a_folder_and_something_in_it(fs):  # noqa: F811
    d = fs.roots["Downloads"]
    for n in ("Old", "Old2"):
        (d / n).mkdir()
        (d / n / "x.txt").write_text("1")
    assert "Old" in fs.trash("Downloads/Old, Downloads/Old/x.txt, Downloads/a.pdf")
    assert not (d / "Old").exists() and not (d / "a.pdf").exists()
    assert fs.move("Downloads/Old2, Downloads/Old2/x.txt", "Documents/").startswith("Moved 1")
    assert fs.undo_all() == [] and (d / "Old" / "x.txt").exists() and (d / "Old2" / "x.txt").exists() and (d / "a.pdf").exists()


def test_copying_a_folder_needs_room_for_whats_in_it(fs, monkeypatch):  # noqa: F811
    d = fs.roots["Downloads"] / "Big"
    d.mkdir()
    (d / "film.mp4").write_bytes(b"x" * 5000)
    monkeypatch.setattr(F.shutil, "disk_usage", lambda p: type("U", (), {"free": (200 << 20) + 4000})())
    with pytest.raises(F.FileError, match="free space"):
        fs.copy("Downloads/Big", "Documents/Big2")


@pytest.mark.parametrize("what", ["Big", "a.pdf"])
def test_a_copy_that_breaks_off_leaves_nothing_behind(fs, monkeypatch, what):  # noqa: F811
    d = fs.roots["Downloads"] / "Big"
    d.mkdir()
    for i in range(3):
        (d / f"{i}.txt").write_text("x")
    real, n = F.shutil.copy2, [0]

    def copy2(a, b, **k):
        n[0] += 1
        if n[0] == 2 or what == "a.pdf":
            open(b, "w").close()
            raise OSError(28, "No space left on device")
        return real(a, b, **k)
    monkeypatch.setattr(F.shutil, "copy2", copy2)
    monkeypatch.setattr(F.shutil.copytree, "__defaults__", tuple(copy2 if x is real else x for x in F.shutil.copytree.__defaults__))
    monkeypatch.setattr(F.shutil.copytree, "__kwdefaults__", None)
    with pytest.raises(Exception):
        fs.copy("Downloads/" + what, "Documents/New")
    assert not list(fs.roots["Documents"].glob("New/*")) and (d / "0.txt").exists()
