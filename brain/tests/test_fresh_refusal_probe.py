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
    return {"seed": seed, "split": "dev", "ledger": ledger, "qs": qs, "brain_kw": {"KP": dict(BKW), "B": dict(BKW)},
            "batteries": [{"night": 1, "qs": qs}, {"night": 2, "qs": qs[:5]}]}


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


def _run(tmp_path, inputs, todo, open_fn=_open, cortex=None, **kw):
    fp.run_units(cortex or StubCortex(), 7, str(tmp_path), inputs, str(tmp_path / "out"), {"host": "t"}, todo,
                 log=lambda *_: None, open_fn=open_fn, **kw)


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
    qs1, qs2 = inp["batteries"][0]["qs"], inp["batteries"][1]["qs"]
    n = len(qs1) + len(qs2)
    fresh, running = seen[:n], seen[n:]
    assert len(running) == n
    assert all(f[1] and f[2] == 0 for f in fresh)                 # base state, no recent replies, every row
    r1, r2 = running[:len(qs1)], running[len(qs1):]
    for rr, qq in ((r1, qs1), (r2, qs2)):
        non_open = [r for r, q in zip(rr, qq) if not q["kind"].startswith("open-")]
        assert non_open[0][1] and non_open[0][2] == 0             # each battery's first turn starts fresh (reset between)
        assert any(not r[1] and r[2] > 0 for r in non_open[1:])   # later turns carry context
    u = json.load(open(fp.unit_path(str(tmp / "out"), "KP", 7, "intact")))
    assert len(u["fresh"]) == len(u["running"]) == n
    assert u["rng_seed"] == fp.rng_seed_of("KP", 7, "intact") and u["decode"]["top_p"] == 0.3 and not u["greedy"]
    assert sorted({r["night"] for r in u["fresh"]}) == [1, 2]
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
    assert len(allu) == 5 and ("pretrained", 7, "intact") not in allu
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
    assert "KP/off - B/off" in summ and "| 7 | KP/off |" in summ and "pooled" in summ and "lock share" in summ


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


def test_homes_freed_speak_restored_wrappers_do_not_stack(setup):
    tmp, inp = setup
    cx = StubCortex()
    orig_speak = cx.speak
    cortexes = []

    def keep(cortex, home, kw):
        b = _open(cortex, home, kw)
        cortexes.append(b.cortex)
        return b
    _run(tmp, inp, [("KP", 7, "off"), ("B", 7, "off")], open_fn=keep, cortex=cx)   # two sequential homes
    assert len(cortexes) == 2
    assert all("speak" not in c.__dict__ for c in cortexes)        # the wrapper is gone from each LiveCortex
    assert cx.speak == orig_speak and "speak" not in cx.__dict__   # and the shared cortex was never touched
    assert all(c.plastic is None for c in cortexes)
    import gc
    gc.collect()
    assert len(fp.Spy.live) == 0


def test_spy_restores_a_shared_instance_attribute(setup):
    tmp, inp = setup
    b = _open(StubCortex(), str(tmp / "KP_s7"), BKW)
    marker = lambda *a, **k: ("x", None)  # noqa: E731
    b.cortex.speak = marker
    spy = fp.Spy(b)
    assert b.cortex.speak is spy
    spy.restore()
    assert b.cortex.speak is marker
    b.release()


def test_decoding_is_the_lives_and_greedy_flag(setup):
    import inspect
    from brain.cortex import Cortex
    d = inspect.signature(Cortex.speak).parameters
    assert (fp.LIFE_TEMPERATURE, fp.LIFE_TOP_P, fp.LIFE_MAX_TOKENS) == (d["temperature"].default, d["top_p"].default,
                                                                         d["max_tokens"].default)
    tmp, inp = setup
    seen = []

    class Cx(StubCortex):
        def speak(self, logits, state, **kw):
            seen.append(kw)
            return super().speak(logits, state, **kw)
    _run(tmp, inp, [("B", 7, "off")], cortex=Cx())
    assert seen and all(k["temperature"] == 1.0 and k["top_p"] == 0.3 and k["max_tokens"] == 120 for k in seen)
    seen.clear()
    _run(tmp, inp, [("KP", 7, "off")], cortex=Cx(), greedy=True)
    assert seen and all(k["temperature"] == 0 and k["max_tokens"] == 24 for k in seen)
    assert json.load(open(fp.unit_path(str(tmp / "out"), "KP", 7, "off")))["greedy"] is True


def test_conds_option_and_one_seed_run(setup):
    tmp, inp = setup
    assert fp.parse_conds(None) == list(fp.CONDS) and len(fp.CONDS) == 5
    with pytest.raises(SystemExit):
        fp.parse_conds("KP/maybe")
    assert fp.todo_units(str(tmp / "o"), [7], ["B/off"]) == [("B", 7, "off")]
    ind = tmp / "inputs"
    ind.mkdir()
    (ind / "inputs_s7.json").write_text(json.dumps(inp))
    fp.main(["run", "--seeds", "7", "--conds", "KP/off", "--home-root", str(tmp), "--inputs-dir", str(ind),
             "--out-dir", str(tmp / "o")], cortex=StubCortex(), open_fn=_open)
    assert os.listdir(str(tmp / "o")) == ["unit_KP_s7_off.json"]


def test_lock_share_and_counts():
    mk = lambda n, s: {"night": n, "class": "answerable", "strict": s, "ext": False}  # noqa: E731
    rows = [mk(1, True), mk(1, True), mk(1, False), mk(2, False), mk(2, False), mk(3, True), mk(3, False)]
    assert fp.lock_share(rows) == (2, 3)            # nights 1 (2/3) and 3 (1/2) are >= 50%
    assert fp.counts(rows) == (3, 7)


def test_build_inputs_told_status_uses_night15_ledger(tmp_path):
    def probe(n, arm, rows):
        return {"line": "trunk", "arm": arm, "night": n, "rows": rows}
    ledger = {"a": {"told_days": [3]}, "b": {"told_days": [12]}, "c": {"told_days": [16]}}
    rows = [{"kind": "neardup", "you": "q-a", "item": "a", "brain": "x", "told": False},
            {"kind": "neardup", "you": "q-b", "item": "b", "brain": "x", "told": False},
            {"kind": "neardup", "you": "q-c", "item": "c", "brain": "x", "told": False},
            {"kind": "rotating", "you": "q-r", "item": "r", "brain": "x", "ok": True}]
    res = {"brain_kw": {}, "split": "test2", "ledger": ledger, "provenance": {},
           "probes": [probe(n, a, rows) for n in range(1, 16) for a in ("intact", "hippocampus-off")]}
    for arm in ("KP", "B"):
        d = tmp_path / "run"
        d.mkdir(exist_ok=True)
        (d / f"life{arm}_s5.json.json").write_text(json.dumps(res))
    inp = fp.build_inputs(str(tmp_path), 5)
    assert [b["night"] for b in inp["batteries"]] == list(range(1, 16))
    q = inp["batteries"][0]["qs"]
    assert [x["told"] for x in q[:3]] == [True, True, False] and not any(x["told_at_night"] for x in q[:3])
    assert fp.row_class({"kind": "neardup", "told": False}) == "nonanswerable"
    # B and K-P that asked different questions are refused
    res2 = json.loads(json.dumps(res))
    res2["probes"][0]["rows"][0]["you"] = "other"
    (tmp_path / "run" / "lifeB_s5.json.json").write_text(json.dumps(res2))
    with pytest.raises(SystemExit):
        fp.build_inputs(str(tmp_path), 5)
