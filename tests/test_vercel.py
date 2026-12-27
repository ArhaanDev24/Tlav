"""The website's "did anything change?" check: when it can't tell, the site must be put live, not fail.

(Vercel downloads only the newest commits. After a release with many commits, the last live one isn't among them.)
"""
import json
import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SKIP, DEPLOY = 0, 1             # what Vercel makes of the exit code; anything else is a failed deployment


@pytest.mark.skipif(os.name == "nt", reason="the check runs in Vercel's own sh")
def test_the_check_that_decides_about_a_deployment(tmp_path):
    check = json.loads((ROOT / "vercel.json").read_text(encoding="utf-8"))["ignoreCommand"]
    assert len(check) <= 256                                  # Vercel's limit
    me = ["-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false"]

    def git(*a):
        return subprocess.run(["git"] + me + list(a), cwd=str(tmp_path), check=True, stdout=subprocess.PIPE, universal_newlines=True).stdout.strip()

    def commit(name, text):
        f = tmp_path / name
        f.parent.mkdir(exist_ok=True)
        f.write_text(text)
        git("add", "-A")
        git("commit", "-q", "-m", name)
        return git("rev-parse", "HEAD")

    def decide(previous):
        env = dict(os.environ, VERCEL_GIT_PREVIOUS_SHA=previous)
        return subprocess.run(["sh", "-c", check], cwd=str(tmp_path), env=env, stderr=subprocess.DEVNULL).returncode
    git("init", "-q")
    for d in ("api/a.js", "vercel.json"):
        commit(d, "x")
    first, second = commit("site/index.html", "one"), commit("site/index.html", "two")
    third = commit("other.txt", "x")
    assert decide(first) == DEPLOY and decide(second) == SKIP and decide(third) == SKIP
    assert decide("0123456789" * 4) == DEPLOY                 # the last live commit isn't there
    assert decide("") == SKIP                                 # never live before: the last commit alone counts
