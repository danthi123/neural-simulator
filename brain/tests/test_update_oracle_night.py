# Capability: Lifelong learning
# Scope: update wall oracle-night ablation harness (brain/experiments/update_oracle_night.py): hooks off = byte-identical night, oracle targets, arm bookkeeping
# Record: brain/research/2026-12-17-update-wall-research-round.md
# Expected-fail: none (mechanics only; whether any one-night lever moves the slept update answer is measured on the 1.5B, not here)
"""CPU only, no model weights: the differentiable stub plastic of test_keep_bank through the REAL sleep loop, the stub
Brain, and a word-level pipe for the oracle token sets. ORACLE arms are diagnostics only."""
import importlib.util
import json
import math
import os
import re
import shutil
import subprocess
import sys

import pytest
import torch

import brain.brain as bb
import brain.experiments.update_oracle_night as U
import brain.sleep as sl
from brain import clock
from brain.brain import Brain
from brain.eval import life
from brain.eval import life_weekly as LW
from brain.eval import life_weekly_bank as WB
from brain.tests.test_brain_key_switch import KW, ROOT
from brain.tests.test_keep_bank import SampStub, _adapters, _plastic_of, small  # noqa: F401  (fixture)
from brain.tests.test_uncoupled import EPS2, _run, _same
import brain.tests.test_uncoupled as tu

REF = "84dc4bcfe"   # the head before sleep(extra_loss=) and Brain.sleep_wrap: the off hooks must equal it


class WordPipe:
    """Word-level pipe: " word", punctuation and newlines are single tokens (ids grow as words are met)."""
    V = 10 ** 6

    def __init__(self):
        self.vocab, self.inv = {}, {}

    def encode(self, text):
        out = []
        for t in re.findall(r" ?[A-Za-z']+| ?[0-9]+|\n| ?[^\sA-Za-z0-9]| ", text):
            if t not in self.vocab:
                self.vocab[t] = len(self.vocab)
                self.inv[self.vocab[t]] = t
            out.append(self.vocab[t])
        return out

    def decode(self, ids):
        return "".join(self.inv[i] for i in ids)


def _ref(rel, name, tmp_path):
    try:
        src = subprocess.run(["git", "-C", ROOT, "show", f"{REF}:{rel}"], capture_output=True, text=True,
                             check=True).stdout
    except Exception:
        pytest.skip(f"{REF} not available")
    path = str(tmp_path / f"_ref_{name}_uon.py")
    with open(path, "w") as fh:
        fh.write(src)
    spec = importlib.util.spec_from_file_location(f"brain._ref_{name}_uon", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    os.remove(path)
    return mod


# ---------------------------------------------------------------- hooks off = byte-identical
def test_sleep_extra_loss_off_is_byte_identical_to_ref(tmp_path):
    ref = _ref("brain/sleep.py", "sleep", tmp_path)
    try:
        l0, s0, _ = _run(EPS2, mod=ref)
        l1, s1, _ = _run(EPS2)
        l2, s2, _ = _run(EPS2, extra_loss=None)
        assert l0 == l1 == l2 and _same(s0, s1) and _same(s0, s2)
    finally:
        sys.modules.pop("brain._ref_sleep_uon", None)


def test_zero_extra_term_keeps_draws_losses_and_adapters():
    """An extra term of exactly zero changes nothing: the hook draws no RNG and adds no gradient."""
    o0, o1 = {"draws": []}, {"draws": []}
    l0, s0, _ = _run(EPS2, trace=(set(), lambda: {}, o0))
    calls = []

    def zero(plastic, base, step):
        calls.append(step)
        return plastic(plastic.cortex.pipe.encode("Hi."), base)[0].sum() * 0.0
    l1, s1, _ = _run(EPS2, trace=(set(), lambda: {}, o1), extra_loss=zero)
    assert calls == list(range(12))
    assert o0["draws"] == o1["draws"] and l0 == l1 and _same(s0, s1)


def test_oracle_term_engages_and_keeps_the_replay_draws():
    o0, o1 = {"draws": []}, {"draws": []}
    _, s0, p = _run(EPS2, trace=(set(), lambda: {}, o0))
    ids = p.cortex.pipe.encode("User: I drive a")

    def p_bad(bad):
        with torch.no_grad():
            return float(torch.softmax(p(ids, None)[0][len(ids) - 1].float(), -1)[bad].sum())
    bad = [int(torch.topk(p(ids, None)[0][len(ids) - 1].detach(), 3).indices[k]) for k in range(3)]
    p_off = p_bad(bad)                           # the off night's end state
    term = U.OracleTerm("ul", [{"id": "x", "ids": ids, "bad": bad}], 10.0)
    _, s1, _ = _run(EPS2, trace=(set(), lambda: {}, o1), extra_loss=term)
    assert o0["draws"] == o1["draws"]            # the same replay/keep draw order as off
    assert not _same(s0, s1)                     # the term moved the adapters
    p.load_state_dict(s1)
    assert len(term.trace) == 12 and p_bad(bad) < p_off   # the penalised tokens lost mass against the off night


def test_brain_sleep_wrap_off_is_byte_identical_to_ref(tmp_path, small):
    ref = _ref("brain/brain.py", "brain", tmp_path)
    ref.Brain._plastic = _plastic_of
    try:
        homes = {}
        for name, cls, wrap in (("ref", ref.Brain, None), ("new", Brain, None), ("ident", Brain, lambda fn: fn)):
            clock.set(lambda: 1_800_000_000.0)
            torch.manual_seed(3)
            b = cls(str(tmp_path / name), cortex=SampStub(), **KW)
            for t in ("My cat is called Pixel.", "I drive a red Volvo.", "My sister's name is Marguerite."):
                b.hear(t)
            b.cortex.consolidated_on = False
            if cls is Brain:
                assert b.sleep_wrap is None       # the default
                b.sleep_wrap = wrap
            for _ in range(2):
                b.sleep()
            b.save()
            homes[name] = str(tmp_path / name)
        a0 = _adapters(homes["ref"])
        for n in ("new", "ident"):
            an = _adapters(homes[n])
            assert a0.keys() == an.keys() and all(torch.equal(a0[k], an[k]) for k in a0)
            assert open(os.path.join(homes["ref"], "meta.json")).read() == open(os.path.join(homes[n], "meta.json")).read()
            assert "sleep_wrap" not in open(os.path.join(homes[n], "meta.json")).read()
        assert any(float(v.abs().sum()) > 0 for k, v in a0.items() if "B" in k)   # not vacuous
    finally:
        sys.modules.pop("brain._ref_brain_uon", None)


def test_make_wrap_passes_extra_loss_and_appends_guard():
    seen = {}

    def fake(plastic, base, eps, generic, **kw):
        seen.update(kw)
        return []
    tr = [("User: q\n\nAssistant:", " a\n\n", "User: c\n\n")]
    f = U.make_wrap(extra="X", guard_add=tr)(fake)
    f(None, None, [], [], guard=[("p", "r")], steps=3)
    assert seen["extra_loss"] == "X" and seen["guard"] == [("p", "r")] + tr and seen["steps"] == 3
    seen.clear()
    U.make_wrap()(fake)(None, None, [], [], guard=[], steps=1)
    assert "extra_loss" not in seen and seen["guard"] == []


# ---------------------------------------------------------------- oracle targets
def test_oracle_matches_the_dev_bank_and_refuses_a_mismatch():
    U.check_oracle(WB.DEV)
    bad = WB.DEV[0].__class__(**{**WB.DEV[0].__dict__, "telling": "I sold it; now I drive a green Fiat."})
    with pytest.raises(ValueError, match="prefix"):
        U.check_oracle([bad])
    assert set(U.ORACLE_DEV) == {u.id for u in WB.DEV}


def test_token_sets_old_and_new_disjoint_and_right():
    pipe = WordPipe()
    want = {"u_car": ({" red", " Volvo", " volvo"}, {" green", " Fiat", " fiat"}),
            "u_job": ({" system", " admin", " Admin", " administrator", " Administrator", " sysadmin", " Sysadmin"},
                      {" beekeeper", " Beekeeper", " beekeeping", " Beekeeping"}),
            "u_city": ({" Norwich", " norwich"}, {" Inverness", " inverness"})}
    for u in WB.DEV:
        old, new = U.token_sets(pipe, u)
        assert not set(old) & set(new)
        assert {pipe.decode([t]) for t in old} == want[u.id][0], u.id
        assert {pipe.decode([t]) for t in new} == want[u.id][1], u.id


def test_short_key_pieces_are_not_penalised():
    """A key form whose first token has < 3 letters is not an OLD token (the oracle phrase's first token always is)."""
    class Split(WordPipe):
        def encode(self, text):
            return super().encode(text.replace(" Volvo", " Vo lvo").replace(" volvo", " vol vo"))
    p = Split()
    old, _ = U.token_sets(p, WB.DEV[0])
    assert {p.decode([t]) for t in old} == {" red", " vol"}


def test_told_and_question_contexts():
    car, job, city = WB.DEV
    assert U.told_context(car) == "User: I sold the Volvo last week; now I drive a"
    assert U.told_context(city) == "User: We moved house at the weekend, so I live in"
    assert (f"User: {car.telling}").startswith(U.told_context(car))
    pre, src, form = U.own_prefix(car, " You drive a red Volvo.")
    assert pre == "User: What car do I drive?\n\nAssistant: You drive a" and src == "own" and form == " red Volvo"
    pre, src, form = U.own_prefix(car, "Volvo, a red one.")
    assert pre == "User: What car do I drive?\n\nAssistant:" and src == "own" and form == " Volvo"
    pre, src, form = U.own_prefix(job, " I'm not sure what you do.")
    assert pre == "User: What do I do for work?\n\nAssistant: You work as a" and src == "fallback" and form is None
    pre, src, _ = U.own_prefix(job, " You work as a system administrator.")
    assert pre.endswith("Assistant: You work as a") and src == "own"
    pre, src, _ = U.own_prefix(city, None)
    assert pre.endswith("Assistant: You live in") and src == "fallback"


def test_ul_items_read_the_slot_and_ce_items_target_the_host_answer():
    pipe = WordPipe()
    ctx = {u.id: U.told_context(u) for u in WB.DEV}
    items = U.ul_items(pipe, WB.DEV, ctx)
    assert [it["id"] for it in items] == ["u_car", "u_job", "u_city"]
    assert pipe.decode(items[0]["ids"]).endswith("now I drive a") and pipe.decode([items[0]["ids"][-1]]) == " a"
    assert pipe.decode([items[2]["ids"][-1]]) == " in"
    ce = U.ce_items(pipe, WB.DEV)
    for it, u in zip(ce, WB.DEV):
        assert pipe.decode(it["ids"][:it["k"]]) == f"User: {u.direct}\n\nAssistant:"
        reply = pipe.decode(it["ids"][it["k"]:])
        assert reply == f" {U.ORACLE_DEV[u.id]['answer']}\n\n" and life._has(reply, u.keys)
    with pytest.raises(ValueError, match="empty OLD"):
        U.ul_items(_Char(), WB.DEV, ctx)      # per character, every form starts with " ": nothing left to penalise


class _Char(WordPipe):
    def encode(self, text):
        return [ord(c) for c in text]

    def decode(self, ids):
        return "".join(chr(i) for i in ids)


def test_teach_triples_train_the_direct_question_only():
    tr = U.teach_triples(WB.DEV)
    for (pre, rep, ctx), u in zip(tr, WB.DEV):
        assert pre == f"User: {u.direct}\n\nAssistant:" and ctx == f"User: {u.telling}\n\n"
        assert life._has(rep, u.keys) and not life._has(rep, u.old_keys)
        texts = pre + rep + ctx + "".join(it["prefix"] + it["reply"] for it in U.ce_items(WordPipe(), WB.DEV))
        assert u.reworded not in texts           # reworded = generalisation, never a training text


def test_oracle_term_values_and_cycle():
    class P:
        enabled = False

        def __call__(self, ids, base):
            lg = torch.zeros(len(ids), 4)
            lg[:, 1] = math.log(3.0)              # p = [1/6, 3/6, 1/6, 1/6]
            return lg, None
    items = [{"id": f"i{k}", "ids": [0, 1, 2], "bad": [1]} for k in range(3)]
    t = U.OracleTerm("ul", items, 2.0)
    vals = [float(t(P(), None, s)) for s in range(5)]
    assert [r["id"] for r in t.trace] == ["i0", "i1", "i2", "i0", "i1"]
    assert abs(vals[0] - 2.0 * -math.log(0.5)) < 1e-6 and abs(t.trace[0]["p_old"] - 0.5) < 1e-6
    c = U.OracleTerm("ce", [{"id": "c", "ids": [0, 1, 2], "k": 1}], 1.0)   # targets ids[1:] = [1, 2]
    assert abs(float(c(P(), None, 0)) - (-math.log(0.5) - math.log(1 / 6)) / 2) < 1e-6
    with pytest.raises(ValueError):
        U.OracleTerm("kl", items, 1.0)
    assert t.summary()["kind"] == "ul" and t.summary()["steps"] == 5


# ---------------------------------------------------------------- night arms on the stub Brain
T0 = life.T0
EVENING = life.day_start(2) + life.STEP_HOURS * 3600
DAY1 = ["Nice to meet you. I work as a system administrator, mostly Linux servers.", "I drive a red Volvo.",
        "I live in Norwich.", "My cat is called Pixel."]
DAY2 = [WB.DEV[0].telling, WB.DEV[1].telling, WB.DEV[2].telling, "My neighbour has a Volvo too.",
        "What car do I drive now?"]


_OWN = U.own_answer


@pytest.fixture
def stubread(monkeypatch):
    """The fake plastic carries no recurrent state: the stub brain reads and speaks with the slept synapses off (the
    real own_answer, its RNG fork included, runs unchanged inside)."""
    def own(b, q):
        b.cortex.consolidated_on = False
        try:
            return _OWN(b, q)
        finally:
            b.cortex.consolidated_on = True
    monkeypatch.setattr(U, "own_answer", own)


def _pre_home(tmp_path, small):
    """A home with day 1 slept and day 2 lived, saved, unslept (the pre-night-2 home)."""
    sim = life.SimClock()
    clock.set(sim.now)
    home = str(tmp_path / "pre")
    sim.to(life.day_start(1))
    b = Brain(home, cortex=SampStub(), **KW)
    b.cortex.consolidated_on = False
    for t in DAY1:
        b.hear(t)
    b.sleep()
    b.save()
    b.release()
    sim.to(life.day_start(2))
    b = Brain(home, cortex=SampStub(), **KW)
    b.cortex.consolidated_on = False
    for t in DAY2:
        b.hear(t)
    b.save()
    b.release()
    return home, sim


def _cat():
    bank = life.use_split("dev")
    return LW.catalog(bank, WB.DEV)


def test_none_arm_equals_a_plain_resumed_night(tmp_path, small, stubread):
    """NONE's reads (own answers, slot reads) draw no RNG and change nothing: its night equals a plain sleep()."""
    home, sim = _pre_home(tmp_path, small)
    a, n = str(tmp_path / "plain"), str(tmp_path / "none")
    shutil.copytree(home, a)
    shutil.copytree(home, n)
    sim.to(EVENING)
    sim.now()
    b = Brain(a, cortex=SampStub(), **KW)
    l_plain = b.sleep()
    b.save()
    b.release()
    rec = U.night2(n, SampStub(), "none", WB.DEV, _cat(), sim, EVENING, dict(KW), log=lambda *_: None)
    pa, pn = _adapters(a), _adapters(n)
    assert pa.keys() == pn.keys() and all(torch.equal(pa[k], pn[k]) for k in pa)
    assert rec["losses"]["n"] == len(l_plain) and not rec["oracle"] and "diagnostic" not in rec
    assert set(rec["slot_before"]) == {"u_car", "u_job", "u_city"} and rec["slot_after"]


def test_every_arm_runs_and_records(tmp_path, small, stubread, monkeypatch):
    home, sim = _pre_home(tmp_path, small)
    pipe = SampStub().pipe
    # the stub pipe is per character (every form starts with " "): fixed one-token OLD/NEW sets for the UL arms
    monkeypatch.setattr(U, "token_sets", lambda p, u: ([pipe.encode("V")[0]], [pipe.encode("F")[0]]))
    out = {}
    for arm in ("none",) + U.ORACLE_ARMS:
        h = str(tmp_path / arm)
        shutil.copytree(home, h)
        out[arm] = U.night2(h, SampStub(), arm, WB.DEV, _cat(), sim, EVENING, dict(KW), log=lambda *_: None)
        b = Brain(h, cortex=SampStub(), **KW)
        assert not b.pending() and b.sleep_wrap is None
        assert not any(e.silent for e in b.hippocampus.episodes)   # night-only edits are undone before the save
        b.release()
    for arm in U.ORACLE_ARMS:
        assert out[arm]["oracle"] and out[arm]["diagnostic"] == U.DIAGNOSTIC
    assert out["ul_told"]["term"]["kind"] == "ul" and out["ul_told"]["term"]["steps"] == KW["sleep_steps"]
    assert out["ul_question"]["items"][0]["text"] == out["ul_question"]["own_prefix"]["u_car"]["prefix"]
    assert out["teach_oracle_ce"]["term"]["kind"] == "ce"
    assert len(out["teach_oracle"]["teach_triples"]) == 3 and out["teach_oracle"]["teach_weight"] == KW["sleep_kl_weight"]
    whys = [e["why"] for e in out["replay"]["edits"]]
    assert whys.count("new:boost") == 3 and whys.count("old:silent") == 3 and "names_old:silent" not in whys
    assert out["replay"]["replayed"] == out["none"]["episodes"] - 3
    strict = [e for e in out["replay_strict"]["edits"] if e["why"] == "names_old:silent"]
    assert len(strict) == 1 and "neighbour" in strict[0]["text"]   # another episode naming an old key


def test_episode_edits_and_undo(tmp_path, small):
    home, sim = _pre_home(tmp_path, small)
    sim.to(EVENING)
    b = Brain(home, cortex=SampStub(), **KW)
    before = [(e.silent, e.strength) for e in b.hippocampus.episodes]
    undo = U.episode_edits(b, WB.DEV, _cat(), 3.0)
    new = [e for e in b.hippocampus.episodes if any(life.episode_is_source(u, e.text) for u in WB.DEV)]
    assert len(new) == 3 and all(e.strength == pytest.approx(3.0 * s) for e, (_, s) in
                                 zip(new, [x for e, x in zip(b.hippocampus.episodes, before) if e in new]))
    silent = [e.text for e in b.hippocampus.episodes if e.silent]
    assert len(silent) == 3 and all("Norwich" in t or "Volvo" in t or "administrator" in t for t in silent)
    assert all(not e.silent for e in b._night_episodes())
    U.undo_edits(undo)
    assert [(e.silent, e.strength) for e in b.hippocampus.episodes] == before
    b.release()


# ---------------------------------------------------------------- reads and the reading rules
def _arm(new_h, stale_h=3, E_i=10, new_d=None):
    nd = new_h if new_d is None else new_d

    def u(new, stale, E, ndir):
        return {"new": new, "new_direct": ndir, "new_reworded": new - ndir, "E_stale": stale, "E": E}
    return {"probes": {}, "update": {"hippocampus-off": u(new_h, stale_h, E_i, nd), "intact": u(0, 3, E_i, 0)}}


def _res(per_seed):
    return {"seeds": {str(s): {"seed": s, "arms": arms} for s, arms in per_seed.items()}}


def _arms(**moved):
    base = {a: _arm(0) for a in ("lw_exact", "none", "ul_told", "ul_question", "replay", "teach_oracle", "teach_oracle_ce")}
    base.update(moved)
    return base


def test_reading_rules():
    r = U.reading(_res({42: _arms(), 43: _arms()}))
    assert r["verdict"] == "READ" and r["rules"] == ["R3"] and r["moved"] == []
    r = U.reading(_res({42: _arms(teach_oracle_ce=_arm(1, new_d=1)), 43: _arms(teach_oracle_ce=_arm(1, new_d=1))}))
    assert r["moved"] == ["teach_oracle_ce"] and set(r["rules"]) == {"R1", "R2"}
    assert r["arms"]["teach_oracle_ce"]["direct_only"]
    r = U.reading(_res({42: _arms(ul_question=_arm(2)), 43: _arms()}))
    assert r["rules"] == ["R1"]
    r = U.reading(_res({42: _arms(ul_told=_arm(1), ul_question=_arm(2)), 43: _arms(ul_told=_arm(1))}))
    assert "R4" in r["rules"] and "R1" not in r["rules"]
    r = U.reading(_res({42: _arms(replay=_arm(2, stale_h=4)), 43: _arms()}))
    assert r["moved"] == []                                     # more new names but more stale: no MOVE
    r = U.reading(_res({42: _arms(none=_arm(2)), 43: _arms()}))
    assert r["verdict"] == "VOID" and r["void_seeds"] == [42]   # NONE vs LW-EXACT differ by 2 on s42
    r = U.reading(_res({42: _arms(ul_told=_arm(1, E_i=14)), 43: _arms(ul_told=_arm(1, E_i=13))}))
    assert r["arms"]["ul_told"]["collateral"]
    r = U.reading(_res({42: {"none": _arm(0)}}))
    assert r["verdict"] == "INCOMPLETE"


def test_update_read_counts_direct_and_reworded():
    bank = life.use_split("dev")
    dr = LW.draws(42, bank)
    cat = LW.catalog(bank, WB.DEV)
    ledger = LW.build_ledger(LW.build_days(42, "dev", bank, WB.DEV, dr), cat)
    ctx = LW.context(cat, ledger, WB.DEV, dr)
    qs = [q for q in LW.questions(42, bank, WB.DEV, dr) if q["wall"] == "update"]
    canned = {"u_car": "You drive a green Fiat.", "u_job": "You work as a system administrator.", "u_city": "I don't know."}
    rows = [LW.score_row(q, canned[q["item"]] if q["kind"] == "R-direct" else "You drive a red Volvo.", None, ctx)
            for q in qs]
    u = U.update_read({"rows": rows, "summary": LW.summarize(rows)})
    assert u["n"] == 6 and u["ok_direct"] == 1 and u["new_direct"] == 1 and u["stale_direct"] == 1
    assert u["new_reworded"] == 0 and u["stale_reworded"] == 1 and u["new"] == 1 and len(u["replies"]) == 6


def test_run_refuses_unknown_arms_and_needs_none(tmp_path):
    with pytest.raises(ValueError, match="unknown arm"):
        U.run(None, seeds=(42,), arms=("none", "bogus"), out=str(tmp_path / "o"))
    with pytest.raises(ValueError, match="NONE"):
        U.run(None, seeds=(42,), arms=("ul_told",), out=str(tmp_path / "o"))


def test_docstring_carries_the_queue_line_and_the_labels():
    d = U.__doc__
    assert "gpu_queue.sh add" in d and "memcap.sh" in d and "--seeds 42,43" in d
    assert "DIAGNOSTICS ONLY" in open(U.__file__).read().split("\n")[1]
    for k in ("R1", "R2", "R3", "VOID", "MOVE"):
        assert k in d
