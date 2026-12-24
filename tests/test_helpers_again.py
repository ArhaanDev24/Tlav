"""Back to the helper computers with a model that is here already, and a model search that doesn't download over a
gigabyte (0.21.3). From a person who switched to a small model alone and found no way back to the big one."""
import json
import time

import pytest

from tests.test_pilot_feedback import _Tty, _file, _workers
from tlav import catalog, cli, cluster, config, discover, planner, switcher


@pytest.fixture
def big(tmp_path, monkeypatch):
    f = _file(tmp_path, monkeypatch)
    monkeypatch.setattr(cli, "_chat_models", lambda: [f])
    monkeypatch.setattr(cli, "_with_tuned_threads", lambda s, path: s)
    monkeypatch.setattr(cli.sys, "stdin", _Tty())
    config.save_state(cluster=_workers(2), across=[])
    monkeypatch.setattr(cluster, "ping", lambda ep, tries=1, timeout=2.0: 1.0)
    monkeypatch.setattr(cluster, "relocate", lambda ws, **k: {})
    return f


def _use(monkeypatch, answer=0):
    asked, used = [], []
    monkeypatch.setattr(cli, "_pick_one", lambda title, rows: asked.append(rows) or answer)
    monkeypatch.setattr(cli, "_use_file", lambda f, workers=None: used.append(len(workers or [])))
    cli.cmd_use(cli.build_parser().parse_args(["use", "big"]))
    return asked, used


def test_use_offers_the_helpers_by_itself(big, monkeypatch):
    asked, used = _use(monkeypatch)
    assert asked[0][0][0].startswith("With") and "tokens/s" in asked[0][0][1] and used == [2]
    asked, used = _use(monkeypatch, answer=1)
    assert asked[0][1][0] == "On this computer alone" and used == [0]


def test_use_says_so_when_the_helpers_are_off(big, monkeypatch, capsys):
    monkeypatch.setattr(cluster, "ping", lambda ep, tries=1, timeout=2.0: None)
    asked, used = _use(monkeypatch)
    assert not asked and used == [0] and "don't answer" in capsys.readouterr().out


def test_use_in_a_script_never_asks(big, monkeypatch, capsys):
    import io
    monkeypatch.setattr(cli.sys, "stdin", io.StringIO(""))
    asked, used = _use(monkeypatch)
    assert not asked and used == [0] and "--cluster" in capsys.readouterr().out


def test_no_question_without_helpers_or_when_it_runs_best_here(big, monkeypatch):
    config.save_state(cluster=[])
    assert _use(monkeypatch) == ([], [0])
    config.save_state(cluster=_workers(2))
    here = cli._plan_across(big, _workers(2))
    here.nodes = here.nodes[:1]
    monkeypatch.setattr(cli, "_plan_across", lambda f, ws: here)
    assert _use(monkeypatch) == ([], [0])


@pytest.mark.parametrize("bad", [[5], [{}], [{"endpoint": 7}]])
def test_a_damaged_helper_list_never_stops_a_switch(big, monkeypatch, bad):
    config.save_state(cluster=bad)
    assert _use(monkeypatch)[1] == [0]


def test_a_helper_with_a_new_address_is_found(monkeypatch):
    ws = _workers(2)
    config.save_state(cluster=ws)
    old, new = ws[0]["endpoint"], "10.9.9.9:50052"
    monkeypatch.setattr(cluster, "ping", lambda ep, tries=1, timeout=2.0: None if ep == old else 1.0)

    def relocate(down, **k):
        assert [w["endpoint"] for w in down] == [old]
        config.save_state(cluster=[dict(ws[0], endpoint=new), ws[1]])
        return {old: new}
    monkeypatch.setattr(cluster, "relocate", relocate)
    assert [w["endpoint"] for w in cli._awake_helpers()] == [new, ws[1]["endpoint"]]


def test_cluster_lists_every_model_that_is_here(big, monkeypatch):
    """The model in use alone was offered, then a download."""
    small = type("F", (), {"path": big.path.with_name("Small-9B-Q4_K_M.gguf"), "size": 1, "extras": []})()
    alone = cli._plan_across(big, _workers(3))
    import copy
    one = copy.copy(alone)
    one.nodes, one.quality, one.est_tps = alone.nodes[:1], alone.quality - 15, 6.0
    across = alone
    monkeypatch.setattr(cli, "_chat_models", lambda: [small, big])
    monkeypatch.setattr(cli, "_plan_across", lambda f, ws: one if f is small else across)
    config.save_state(active={"path": str(small.path), "settings": {}, "plan": {}})
    monkeypatch.setattr(cli, "_together_vs_alone", lambda w: (None, None))
    seen, used = [], []
    monkeypatch.setattr(cli, "_pick_one", lambda title, rows: seen.extend(rows) or next(i for i, r in enumerate(rows) if "Big" in r[0]))
    monkeypatch.setattr(cli, "_use_file", lambda f, workers=None: used.append(f.path.name))
    cli._offer_cluster_setup(_workers(3))
    names = [r[0] for r in seen]
    assert len(names) == 3 and any("Small-9B" in n for n in names) and names[-1] == "Look for another model"
    assert used == [big.path.name]
    assert "in use" in next(r[2] for r in seen if "Small" in r[0])


def test_the_chats_menu_uses_the_helpers_it_used_before(big, monkeypatch):
    assert cli._usual_helpers(big)                       # too big for this computer alone
    fits = cli._plan_across(big, _workers(2))
    monkeypatch.setattr(cli, "_plan_across", lambda f, ws: fits)
    assert cli._usual_helpers(big) is None               # fits, and was never run with helpers
    cli._remember_across(big, True)
    assert len(cli._usual_helpers(big)) == 2
    got = []
    monkeypatch.setattr(cli, "_activate_file", lambda f, workers=None: got.append(len(workers or [])))
    monkeypatch.setattr(cli, "_start_active", lambda *a, **k: "http://127.0.0.1:1")
    switcher.Switch()._run(big, "Big")
    assert got == [2]
    cli._remember_across(big, False)
    assert cli._usual_helpers(big) is None


def _real_35b():
    m = next(x for x in catalog.load() if x.id == "qwen3.6-35b-a3b")
    return m, catalog.quant_from_file(int(23.3 * 1024 ** 3), m.params_b, "Q5_K_S")


def _pcs(*ram):
    from tlav import hardware
    return [planner.Node(hardware.simulated(r, os_name="Linux"), 15.0, endpoint=f"10.0.0.{i}:50052" if i else None, latency_ms=0.6)
            for i, r in enumerate(ram)]


def test_a_35b_that_only_just_fits_two_16_gb_computers():
    """Reported: 23.2 GB was counted as usable, 23.5 needed, and the workers were left out."""
    m, q = _real_35b()
    assert planner.evaluate_nodes(m, q, _pcs(16, 16), on_disk=True) is None                 # setup still never picks this
    p = planner.evaluate_nodes(m, q, _pcs(16, 16), on_disk=True, tight=True)
    assert p.is_cluster and sum(p.split) == m.layers and max(p.split) - min(p.split) <= 1
    assert planner.evaluate_nodes(m, q, _pcs(16, 8), on_disk=True, tight=True) is None      # 24 GB in all: really too little


def test_layers_are_shared_out_whole_and_within_each_computers_room():
    m, q = _real_35b()
    import itertools
    for rams in itertools.product((8, 12, 16), (4, 8, 16, 32), (4, 6, 8, 16)):
        for tight in (False, True):
            p = planner.evaluate_nodes(m, q, _pcs(*rams), on_disk=True, tight=tight)
            if p:
                each = (p.memory_gb - 0.4 * len(p.nodes)) / m.layers
                room = planner.tight_ram_gb if tight else planner.system_ram_budget_gb
                assert sum(p.split) == m.layers
                assert all(n * each + 0.4 <= room(c.hw) + 0.01 for n, c in zip(p.split, p.nodes)), (rams, p.split)


def test_cluster_never_becomes_this_computer_alone(big, monkeypatch, capsys):
    ws = _workers(2)
    before = {"path": "x", "settings": {}, "plan": {}}
    config.save_state(active=before)
    monkeypatch.setattr(cluster, "ping", lambda ep, tries=1, timeout=2.0: 1.0 if ep == ws[0]["endpoint"] else None)
    monkeypatch.setattr(cli, "_plan_across", lambda f, w: None)
    monkeypatch.setattr(cli, "_start_active", lambda *a, **k: pytest.fail("loaded it on this computer alone"))
    with pytest.raises(SystemExit) as e:
        cli.cmd_use(cli.build_parser().parse_args(["use", "big", "--cluster"]))
    said = str(e.value)
    assert "needs about" in said and "GB" in said and "Nothing was changed" in said and "Not answering: " + ws[1]["hostname"] in said
    assert config.load_state()["active"] == before


def test_a_helper_that_is_left_out_is_named_and_a_tight_fit_is_said(big, monkeypatch, capsys):
    ws = _workers(2)
    monkeypatch.setattr(cluster, "ping", lambda ep, tries=1, timeout=2.0: 1.0 if ep == ws[0]["endpoint"] else None)
    monkeypatch.setattr(cli, "_start_active", lambda *a, **k: "http://127.0.0.1:1")
    monkeypatch.setattr(cli, "_ask_where", lambda *a, **k: "web")
    monkeypatch.setattr(cli, "_open_where", lambda *a: None)
    cli.cmd_use(cli.build_parser().parse_args(["use", "big", "--cluster"]))
    out = capsys.readouterr().out
    assert "not used: " + ws[1]["hostname"] in out and "across 2 computers" in out
    plan = cli._plan_across(big, ws[:1])
    plan.tight = True
    monkeypatch.setattr(cli, "_plan_across", lambda f, w: plan)
    cli._use_file(big, ws[:1])
    assert "only just" in capsys.readouterr().out


def _arno(monkeypatch, server_gb):
    """The 23.3 GB model on a 16 GB PC with a server, a lenovo and a dell of 8 GB each."""
    from tlav import hardware
    monkeypatch.setattr(cli, "_file_model", lambda f: _real_35b())
    monkeypatch.setattr(cli, "_local_hw", lambda: hardware.simulated(16, os_name="Linux"))
    monkeypatch.setattr(cli.benchmark, "cached_or_run", lambda: {"effective_gbps": 15.0})
    return [{"endpoint": f"10.0.0.{i}:50052", "hostname": n, "latency_ms": 0.5, "gbps": 15.0,
             "hardware": hardware.simulated(gb, os_name="Linux").to_dict()}
            for i, (n, gb) in enumerate((("server", server_gb), ("lenovo", 8), ("dell", 8)))]


def test_another_helper_joins_when_it_doubles_the_chat_memory(monkeypatch, tmp_path):
    monkeypatch.setenv("TLAV_HOME", str(tmp_path / "h"))
    seen = set()
    for gb in (15.6, 15.7, 15.8, 15.9, 16.0, 16.2, 16.4, 16.5, 16.6, 17, 18, 24):
        ws = _arno(monkeypatch, gb)
        few, plan = cli._plan_across(None, ws[:1]), cli._plan_across(None, ws)
        assert plan.ctx == 8192, gb                                # never half of it with computers standing by
        if few and few.ctx == 8192 and not few.tight:
            assert len(plan.nodes) == 2                            # and never more of them than that needs
        seen.add(len(plan.nodes))
    assert seen == {2, 3} and cli._plan_across(None, _arno(monkeypatch, 16.5)).fewer == (2, 4096)       # the pilot's PCs


def test_it_says_why_an_extra_helper_joined(monkeypatch, tmp_path, capsys, big):
    monkeypatch.setenv("TLAV_HOME", str(tmp_path / "h"))
    monkeypatch.setattr(cli, "_start_active", lambda *a, **k: "http://127.0.0.1:1")
    monkeypatch.setattr(cli, "_ask_where", lambda *a, **k: "web")
    monkeypatch.setattr(cli, "_open_where", lambda *a: None)
    seen = set()
    for gb in (15.6, 15.7, 15.8, 15.9, 16.0, 16.2, 16.4, 16.5, 16.6, 17, 18, 24):
        ws = _arno(monkeypatch, gb)
        few = cli._plan_across(None, ws[:1])
        cli._use_file(big, ws)
        out = " ".join(capsys.readouterr().out.split())
        for_memory = bool(few and not few.tight and few.ctx < 8192)      # (else it joined because it had to)
        assert ("joined for a longer chat memory" in out) == for_memory, gb
        if for_memory:
            assert f"lenovo joined for a longer chat memory: 8,192 tokens instead of {few.ctx:,}, at about the same speed." in out
            assert "dell stays free: the model has all it needs without it" in out
        seen.add((bool(few), for_memory))
    assert (True, True) in seen and (True, False) in seen


def test_helpers_left_free_are_named(monkeypatch, tmp_path, capsys, big):
    ws = _arno(monkeypatch, 24)
    monkeypatch.setattr(cli, "_start_active", lambda *a, **k: "http://127.0.0.1:1")
    monkeypatch.setattr(cli, "_ask_where", lambda *a, **k: "web")
    monkeypatch.setattr(cli, "_open_where", lambda *a: None)
    cli._use_file(big, ws)
    out = " ".join(capsys.readouterr().out.split())
    assert "lenovo and dell stay free" in out and "across 2 computers" in out


@pytest.mark.parametrize("all_on", [True, False])
def test_connecting_doesnt_wait_when_every_helper_is_there(big, monkeypatch, all_on):
    """`tlav cluster` listened for 90 seconds (ten minutes inside setup) unless Enter was pressed."""
    from types import SimpleNamespace
    ws = _workers(2)
    clock = [100.0]
    monkeypatch.setattr(time, "time", lambda: clock[0])
    monkeypatch.setattr(cluster, "ping", lambda ep, tries=1, timeout=2.0: 1.0 if all_on or ep == ws[0]["endpoint"] else None)
    monkeypatch.setattr(cluster, "scan", lambda **k: clock.__setitem__(0, clock[0] + 1.2) or [])
    monkeypatch.setattr(cli.ui, "ON", True)
    monkeypatch.setattr(cli.ui, "enter_pressed", lambda: False)
    monkeypatch.setattr(cli.anim.Links, "start", lambda self: self)
    monkeypatch.setattr(cli.anim.Links, "finish", lambda self: None)
    online, _ = cli._connect_helpers(SimpleNamespace(token=None, discovery_port=1, wait=600.0, timeout=2.0))
    took = clock[0] - 100
    assert (len(online) == 2 and took < 10) if all_on else (len(online) == 1 and took > 590)


# ---------------------------------------------------------------- the model search

ENTRY = {"id": "newlab-9b", "name": "Newlab 9B", "repo": "x/newlab-9b-GGUF", "params_b": 9.0, "layers": 32, "kv_heads": 4, "head_dim": 128,
         "max_ctx": 8192, "quality": {"chat": 60, "code": 57}, "tags": ["chat"], "stream_params_b": 9.0, "released": "2026-11",
         "base": "qwen/newlab-9b", "estimated": True, "downloads": 5}


def _list(path, models, no=(), age=0.0, version=discover.FORMAT, engine=None):
    from tlav import runtime
    path.write_text(json.dumps({"updated": time.time() - age * 86400, "version": version, "engine": engine or runtime.llama_tag(),
                                "models": models, "no": list(no)}))


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("TLAV_HOME", str(tmp_path / "h"))
    config.home()
    monkeypatch.setattr(discover, "SHIPPED", tmp_path / "seen.json")
    return tmp_path


def _cand(base):
    return {"repo": base + "-GGUF", "base": base, "created": "2026-11", "downloads": 99}


def test_only_models_never_seen_are_read(home, monkeypatch):
    _list(discover.SHIPPED, [ENTRY], no=["qwen/too-odd"])
    monkeypatch.setattr(discover, "list_candidates", lambda known=(): {b: _cand(b) for b in ("qwen/newlab-9b", "qwen/too-odd", "qwen/fresh")})
    read = []
    monkeypatch.setattr(discover, "measure", lambda c: read.append(c["base"]) or dict(ENTRY, id="fresh", base=c["base"]))
    out = discover.update(progress=lambda t: None)
    assert read == ["qwen/fresh"] and {m["id"] for m in out} == {"newlab-9b", "fresh"}
    assert next(m for m in out if m["id"] == "newlab-9b")["downloads"] == 99
    read.clear()
    discover.update(progress=lambda t: None)
    assert read == []                                                   # nothing new: nothing is downloaded


def test_a_new_engine_looks_again_at_what_the_old_one_couldnt_run(home, monkeypatch):
    _list(discover.SHIPPED, [], no=["qwen/too-odd"], engine="b1")
    assert discover.seen_before() == ({}, set())


def test_a_slow_connection_reads_the_rest_another_day(home, monkeypatch):
    _list(discover.SHIPPED, [ENTRY], age=9)
    monkeypatch.setattr(discover, "READ_FOR", -1)
    monkeypatch.setattr(discover, "list_candidates", lambda known=(): {"qwen/fresh": _cand("qwen/fresh")})
    monkeypatch.setattr(discover, "measure", lambda c: pytest.fail("no time left"))
    assert [m["id"] for m in discover.update(progress=lambda t: None)] == ["newlab-9b"]       # what was known stays
    assert discover.REFRESH_DAYS - 1.1 < discover.age_days() < discover.REFRESH_DAYS


def test_the_newer_list_counts_and_a_damaged_one_never_does(home):
    own = config.home() / "discovered.json"
    assert discover.newest() is None and discover.age_days() is None
    _list(discover.SHIPPED, [ENTRY], age=2)
    assert "newlab-9b" in {m.id for m in catalog.load()} and 1.9 < discover.age_days() < 2.1      # first setup: known at once
    _list(own, [dict(ENTRY, id="mine", base="qwen/mine")], age=1)
    assert discover.newest() == own and "mine" in {m.id for m in catalog.load()}
    _list(own, [ENTRY], age=3)
    assert discover.newest() == discover.SHIPPED
    _list(own, [ENTRY], age=0, version=discover.FORMAT - 1)
    assert discover.newest() == discover.SHIPPED
    for bad in ("[]", "{", '{"models": 5}', '{"updated": "x", "models": []}'):
        own.write_text(bad)
        assert discover.newest() == discover.SHIPPED and discover.age_days() is not None


def test_the_list_that_ships_is_whole(monkeypatch):
    from pathlib import Path
    data = discover._read(Path(discover.__file__).parent / "data" / "models_seen.json")
    assert data["version"] == discover.FORMAT and len(data["models"]) > 50 and data["no"]
    fields = set(planner.Model.__dataclass_fields__)
    for m in data["models"]:
        planner.Model(**{k: v for k, v in m.items() if k in fields})
        assert m["base"] and not discover.SKIP.search(m["base"]), m["base"]
