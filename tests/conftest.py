import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
# Tests never touch the real ~/.tlav (state, discovered models, saved chats).
os.environ["TLAV_HOME"] = tempfile.mkdtemp(prefix="tlav-test-")
os.environ["TLAV_NO_UPDATE_CHECK"] = "1"   # and never ask the internet for a newer version
os.environ["TLAV_XMAS"] = "off"            # nor does what they see depend on the date

import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _everyday_purpose():
    """Every test starts from 'everyday chat' picks (setup's 'what is it for?' answer is global)."""
    from tlav import planner
    planner.use_purpose("everyday")
    yield
    planner.use_purpose("everyday")


@pytest.fixture(autouse=True)
def _only_the_scored_models(monkeypatch, tmp_path):
    """The list of found models that ships with Tlav grows with every release: tests don't depend on it."""
    from tlav import discover
    monkeypatch.setattr(discover, "SHIPPED", tmp_path / "no-models-seen.json")


@pytest.fixture(autouse=True)
def _no_real_menu_helper(monkeypatch):
    """Tests never start the model menu's real helper program (web.prepare would, with a model file
    present). Tests of the helper itself run its handler in-process."""
    from tlav import switcher
    monkeypatch.setattr(switcher, "ensure", lambda chat_host=None: None)
