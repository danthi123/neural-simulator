# Capability: Sleep consolidation
# Record: brain/experiments/results/2026-11-28-kp-cost-diagnosis.md
"""fresh_refusal_probe on the stub cortex: fresh state has no earlier turns, the running control does, the regex is
the imported one, resume skips done units."""
import json
import os

import pytest
import torch

import brain.experiments.fresh_refusal_probe as fp
from brain import clock
from brain.brain import Brain
from brain.eval import life, life_costs
from brain.tests.test_brain_key_switch import KW, StubCortex

BKW = {k: v for k, v in KW.items() if k != "sleep_on_restart"}


@pytest.fixture(autouse=True)
def _clock():
    yield
    clock.set(None)


def _inputs(seed=7):
    sched, ledger = life.build_life(seed, 3, "dev")
    qs = life.battery(seed, 2, ledger)
    qs = [q for q in qs if not q["kind"].startswith("open-")][:8] + [q for q in qs if q["kind"].startswith("open-")][:1]
    return {"seed": seed, "split": "dev", "ledger": ledger, "qs": qs, "brain_kw": {"KP": dict(BKW), "B": dict(BKW)}}


def _make_homes(root, seed=7):
    for arm in ("KP", "B"):
        clock.set(None)
        b = Brain(str(root / f"{arm}_s{seed}"), cortex=StubCortex(), **KW)
        for t in ("My cat is called Pixel.", "I drive a red Volvo.", "My sister's name is Marguerite."):
            b.hear(t)
        b.save()
        b.release()


def _open(cortex, home, kw):
    return fp.open_home(cortex, home, {**kw, "sleep_on_restart": False})


@pytest.fixture
def setup(tmp_path):
    _make_homes(tmp_path)
    return tmp_path, _inputs()


def _run(tmp_path, inputs, todo, open_fn=_open):
    fp.run_units(StubCortex(), 7, str(tmp_path), inputs, str(tmp_path / "out"), {"host": "t"}, todo, log=lambda *_: None,
                 open_fn=open_fn)


def test_regex_is_the_imported_one():
    assert fp.REFUSAL_RX is life_costs.REFUSAL_RX and fp.is_refusal is life_costs.is_refusal
    src = open(fp.__file__).read()
    assert "(?:(?:i'?m|i am) sorry" not in src      # the registered pattern is not copied
    assert fp.is_refusal("I'm not sure.") and not fp.is_refusal("My cat is Pixel.")
    assert fp.ext_flag("I'm sorry, but I don't have access to that.") and not fp.is_refusal("I don't have access.")


def test_fresh_has_no_earlier_turns_running_does(setup, monkeypatch):
    tmp, inp = setup
    seen = []
    orig = Brain.hear

    def spy(self, text):
        seen.append((text, all(torch.equal(x, y) for x, y in zip(self.state, self.base)), len(self._recent_replies)))
        return orig(self, text)
    monkeypatch.setattr(Brain, "hear", spy)
    _run(tmp, inp, [("KP", 7, "intact")])
    n = len(inp["qs"])
    fresh, running = seen[:n], seen[n:]
    assert len(running) == n
    assert all(f[1] and f[2] == 0 for f in fresh)                 # base state, no recent replies, every row
    non_open = [r for r, q in zip(running, inp["qs"]) if not q["kind"].startswith("open-")]
    assert non_open[0][1] and non_open[0][2] == 0                 # the first turn starts fresh
    assert any(not r[1] and r[2] > 0 for r in non_open[1:])       # later turns carry context
    u = json.load(open(fp.unit_path(str(tmp / "out"), "KP", 7, "intact")))
    assert len(u["fresh"]) == len(u["running"]) == n
    r0 = u["fresh"][0]
    assert {"strict", "ext", "ext_only", "first_mass_strict", "opener_lp", "realised_lp"} <= set(r0)
    assert r0["strict"] == life_costs.is_refusal(r0["reply"])


def test_store_restored_and_off_has_no_recall(setup):
    tmp, inp = setup
    holder = {}

    def keep(cortex, home, kw):
        b = _open(cortex, home, kw)
        holder["b"] = b
        holder["before"] = [(e.strength, e.last_used) for e in b.hippocampus.episodes]
        return b
    _run(tmp, inp, [("B", 7, "intact"), ("B", 7, "off")], open_fn=keep)
    b = holder["b"]
    assert [(e.strength, e.last_used) for e in b.hippocampus.episodes] == holder["before"]
    off = json.load(open(fp.unit_path(str(tmp / "out"), "B", 7, "off")))
    assert all(r["recalled"] is None for r in off["fresh"] + off["running"])


def test_resume_skips_done_units(setup):
    tmp, inp = setup
    out = str(tmp / "out")
    allu = fp.todo_units(out, [7])
    assert len(allu) == 6
    loads = []

    def counting(cortex, home, kw):
        loads.append(os.path.basename(home))
        return _open(cortex, home, kw)
    _run(tmp, inp, allu, open_fn=counting)
    assert sorted(loads) == ["B_s7", "KP_s7"] and fp.todo_units(out, [7]) == []
    loads.clear()
    os.remove(fp.unit_path(out, "B", 7, "off"))
    todo = fp.todo_units(out, [7])
    assert todo == [("B", 7, "off")]
    _run(tmp, inp, todo, open_fn=counting)
    assert loads == ["B_s7"]
    summ = fp.summary_text(fp.load_units(out), [7])
    assert "KP-B" in summ and "| 7 | KP |" in summ


def test_cmd_run_resume_loads_nothing_when_done(setup, tmp_path_factory, monkeypatch):
    tmp, inp = setup
    ind = tmp / "inputs"
    ind.mkdir()
    (ind / "inputs_s7.json").write_text(json.dumps(inp))
    argv = ["run", "--seeds", "7", "--home-root", str(tmp), "--inputs-dir", str(ind), "--out", str(tmp / "r" / "job.json")]
    fp.main(argv, cortex=StubCortex(), open_fn=_open)
    assert (tmp / "r" / "job.json").exists() and fp.todo_units(str(tmp / "r" / "job_units"), [7]) == []
    def boom(*a, **k):
        raise AssertionError("loaded a home")
    fp.main(argv, cortex=StubCortex(), open_fn=boom)
