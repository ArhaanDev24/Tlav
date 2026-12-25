"""Before a release: bring tlav/data/models_seen.json up to date, the models found on Hugging Face so far.

People's own Tlav then reads only the files of models newer than that. Without it every computer downloaded over 1 GB
of file headers at its first setup (ten minutes on an ordinary connection).    python3 scripts/refresh_models.py
"""
import json
import os
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def sizes() -> None:
    """The real files of every model Tlav can offer, and how big they are: tlav/data/file_sizes.json."""
    from concurrent.futures import ThreadPoolExecutor
    from tlav import catalog, finder
    try:
        old = json.loads(catalog.FILE_SIZES.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        old = {}
    shipped = json.loads((ROOT / "tlav" / "data" / "models_seen.json").read_text(encoding="utf-8"))["models"]
    repos = sorted({m.repo for m in catalog.load(include_discovered=False)} | {m["repo"] for m in shipped})

    def one(repo):
        for wait in (0, 5, 20, 40):
            time.sleep(wait)
            try:
                return repo, {q: b for q, (_, b) in sorted(finder.repo_files(repo).items()) if b}
            except Exception as e:  # noqa: BLE001 - busy, or away: what was known stays
                why = e
        print(f"  {repo}: {why}; keeping what was known")
        return repo, old.get(repo) or {}
    with ThreadPoolExecutor(4) as pool:
        got = {r: s for r, s in pool.map(one, repos) if s}
    assert len(got) > .9 * len(repos), "Hugging Face didn't answer for most models: try again later"
    catalog.FILE_SIZES.write_text("{\n" + ",\n".join(f" {json.dumps(r)}: {json.dumps(s)}" for r, s in got.items()) + "\n}\n", encoding="utf-8")


def main() -> None:
    with tempfile.TemporaryDirectory() as home:
        os.environ["TLAV_HOME"] = home
        from tlav import discover
        discover.READ_FOR = 1800
        before = len(discover.seen_before()[0])
        for go in range(2):                    # Hugging Face turns some down when asked for many at once: once more
            if go:
                time.sleep(30)
            models = discover.update()
            data = json.loads((Path(home) / "discovered.json").read_text(encoding="utf-8"))
        data["updated"] = time.time()
        lines = ",\n".join("  " + json.dumps(m) for m in sorted(data["models"], key=lambda m: m["base"].lower()))
        head = {k: data[k] for k in ("updated", "version", "engine")}
        discover.SHIPPED.write_text(json.dumps(head)[:-1] + ', "no": ' + json.dumps(data["no"]) + ', "models": [\n' + lines + "\n]}\n",
                                    encoding="utf-8")
        assert discover._read(discover.SHIPPED)["models"]
        sizes()
        print(f"{len(models)} models ({before} known before), {len(data['no'])} read that Tlav can't offer")


if __name__ == "__main__":
    main()
