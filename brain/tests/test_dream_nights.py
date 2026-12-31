# Capability: Lifelong learning / uncued use (dream nights: the day's facts practised in self-dreamed situations, consolidated
# into adapters rebuilt each night)
# Record: brain/research/2026-12-26-dream-nights-v2-design.md section 9 item 5
# Expected-fail: none (mechanics on the real 0.1B cortex and the 1.5B-named stub, CPU)
"""Brain(dream_nights=None) (switch, default OFF).

(a) OFF (unset and None) is byte-identical to REF (the last commit without the switch) on 0.1B (two sessions with a night:
    replies, state, adapters, meta keys, files, info keys) and on the 1.5B-named stub with the default stack ON and the birth
    inquiry lesson heard in __init__ (the path that crashed the MG switch);
(b) ON on the stub (default stack + birth lesson) constructs, talks, sleeps a dream night and talks again;
(c) rebuild determinism (two homes, same seed: equal adapters, equal bank); no global RNG drawn by a night;
(d) the bank is never read awake (READS counter; open() of the bank raises during hear); hear's info carries the counter;
(e) a superseded (silent) episode deletes its items; self items only on the first dream night; the norm cap fires, is counted
    and rescales to the cap;
(f) targets come from the frozen cortex (every plastic forward of the teacher stage has the adapters off, no grad); no
    gradient on the user's turn (item_loss); reinit_adapters equals a fresh PlasticCortex; offsets collide with no other;
(g) refusals (bad value, clashing levers, an OFF night on a dream-night home, another reader); class default OFF;
(h) life_long --dream-nights / --keep-cp-copies: OFF JSON unchanged, ON adds the keys, cp copies kept, E5 sub-arm recorded;
(i) the fixes (_scratch_dn/DEDUP_BARS.md): "rebuild" byte-identical to DN_REF over two nights (bank, adapters, records,
    replies); "rebuild_dedup" drops exact teacher-reply repeats (tonight's and the bank's), records it, and otherwise equals
    "rebuild"; "rebuild_contrast" keeps the max-contrast of CONTRAST_K samples (sample 0 = the rebuild sample), records it,
    equals "rebuild_dedup" at K=1, and its teacher stage (all K samples and both scoring passes) runs adapters off, no grad.
Run: CPUSIM_REMOTE=0 bash tools/cpusim.sh 6 -- python -m pytest brain/tests/test_dream_nights.py --basetemp=_scratch/dn_pytest
(also with BRAIN_HOIST_TMIX=0)
"""
import builtins
import json
import os
import random

import numpy as np
import pytest
import torch

from brain import clock
from brain import dream_nights as DN
from brain.brain import Brain
from brain.tests.test_carry_state import KW, TELL, CONV, _ticks, _seed, _talk, _ref_module, _two_sessions, cx  # noqa: F401

REF = "b85d2fd99"   # the last commit without Brain(dream_nights) (pinned)
DN_REF = "78f9fd2e1"   # the last commit with dream_nights.py before rebuild_dedup / rebuild_contrast (pinned)
MORE = ["My brother Tomas works at the harbour.", "I started learning the cello last month."]


@pytest.fixture
def small(monkeypatch):
    """Night sizes cut for the CPU (mechanics only)."""
    monkeypatch.setattr(DN, "G1_PER_TELLING", 2)
    monkeypatch.setattr(DN, "G2_PER_NIGHT", 3)
    monkeypatch.setattr(DN, "REPLY_TOKENS", 6)


def _home(tmp_path, tag, cx, **kw):
    return Brain(str(tmp_path / tag), cortex=cx, **{**KW, "sleep_steps": 3, "dream_nights": "rebuild", **kw})


def _adapters(b):
    return {k: v.detach().clone() for k, v in b.cortex.plastic.state_dict().items()}


# ---------------------------------------------------------------- (a) OFF = REF, byte for byte
def test_off_is_byte_identical_to_ref(cx, tmp_path):
    ref_b = _ref_module("brain/brain.py", "brain_dn", ref=REF)
    out = {tag: _two_sessions(cls, str(tmp_path / tag), cx, kw)
           for tag, cls, kw in (("ref", ref_b.Brain, {}), ("unset", Brain, {}), ("off", Brain, {"dream_nights": None}))}
    r = out["ref"]
    for tag in ("unset", "off"):
        o = out[tag]
        assert o["s1"] == r["s1"] and o["s2"] == r["s2"]
        assert all(torch.equal(a, c) for a, c in zip(o["state0"], r["state0"]))
        assert all(torch.equal(a, c) for a, c in zip(o["state"], r["state"]))
        assert o["adapters"].keys() == r["adapters"].keys() and all(torch.equal(o["adapters"][k], r["adapters"][k]) for k in r["adapters"])
        assert o["meta"] == r["meta"] and o["files"] == r["files"]
        assert all("dream_nights" not in keys for _, keys in o["s1"] + o["s2"])
        assert DN.BANK_FILE not in o["files"]


def _stub_env(monkeypatch, *mods):
    import brain.brain as bb
    import brain.recall_choice as RC
    from brain.tests.test_aew_s0 import _stub_plastic_of
    monkeypatch.setattr(RC, "LAYER", 1)   # the stub has 2 layers
    for m in (bb, *mods):
        monkeypatch.setattr(m, "replay_into_cortex", lambda *a, **k: [(1.0, 0.0)] * k["steps"])
        monkeypatch.setattr(m.Brain, "_plastic", _stub_plastic_of)


STUB_DAY = ["My cat is called Pixel.", "I drive a red Volvo.", "What is my cat called?", "Thinking of a weekend trip.",
            "My sister lives in Bergen.", "Any plans for dinner?", "Work was long today."]


def _stub_run(cls, home, **kw):
    from brain.tests.test_brain_key_switch import KW as SKW
    from brain.tests.test_default_stack import Stub15
    skw = {k: v for k, v in SKW.items() if k != "inquiry"}   # inquiry "auto": the birth lesson at the 1.5B-named stub
    torch.manual_seed(0)
    b = cls(home, cortex=Stub15(), **skw, **kw)
    try:
        b.inquiry = None   # the stub reads no surprisal: the gate off to talk (as test_default_stack)
        out = []
        for t in STUB_DAY:
            r, info = b.hear(t)
            out.append((r, sorted(info), info.get("dream_nights")))
        b.sleep()
        out.append(("night", [x.clone() for x in b.state], None))
        for t in STUB_DAY[2:]:
            r, info = b.hear(t)
            out.append((r, sorted(info), info.get("dream_nights")))
        return b, out
    finally:
        b.release()


def _stub_clock():
    t = iter(range(10 ** 7))
    clock.set(lambda: 1_800_000_000.0 + next(t) * 1e-3)


def test_off_on_the_15b_stub_default_stack_is_ref(tmp_path, monkeypatch):
    """The deployed path: default stack ON (hwq_led + blend) and the birth inquiry lesson heard in __init__."""
    ref_b = _ref_module("brain/brain.py", "brain_dn15", ref=REF)
    _stub_env(monkeypatch, ref_b)
    _stub_clock()
    try:
        br, r = _stub_run(ref_b.Brain, str(tmp_path / "ref"))
        _stub_clock()
        bo, o = _stub_run(Brain, str(tmp_path / "off"), dream_nights=None)
    finally:
        clock.set(None)
    assert bo.default_stack["on"] and bo.inquiry_birth and bo.inquiry_episode() is not None
    for x, y in zip(r, o):
        if x[0] == "night":
            assert all(torch.equal(a, c) for a, c in zip(x[1], y[1]))
        else:
            assert x[0] == y[0] and x[1] == y[1] and y[2] is None and "dream_nights" not in y[1]


# ---------------------------------------------------------------- (b) ON on the stub: the birth-lesson path
def test_on_on_the_15b_stub_sleeps_a_dream_night(tmp_path, monkeypatch, small):
    _stub_env(monkeypatch)
    _stub_clock()
    try:
        b, out = _stub_run(Brain, str(tmp_path / "on"), dream_nights="rebuild")
    finally:
        clock.set(None)
    assert b.default_stack["on"] and b.inquiry_birth and b.inquiry_episode() is not None
    rec = b.last_dream_record
    assert rec is not None and rec["night"] == 1 and rec["first_dream_night"]
    assert rec["added"]["self"] > 0 or rec["teacher_items"]["empty_replies"] > 0
    assert all(x[2] == {"bank_reads_awake": 0} for x in out if x[0] != "night")
    assert b.meta["dream_nights"]["nights"] == 1


# ---------------------------------------------------------------- (c) determinism, no global RNG
def _night(tmp_path, tag, cx, turns=TELL, **kw):
    _ticks()
    try:
        b = _home(tmp_path, tag, cx, **kw)
        _talk(b, turns)
        return b
    finally:
        pass


def test_rebuild_is_deterministic_and_draws_no_global_rng(cx, tmp_path, small):
    try:
        bs = []
        for tag in ("a", "b"):
            b = _night(tmp_path, tag, cx)
            _seed()
            g = (random.getstate(), np.random.get_state()[1].copy(), torch.get_rng_state().clone())
            b.sleep()
            assert random.getstate() == g[0] and np.array_equal(np.random.get_state()[1], g[1])
            assert torch.equal(torch.get_rng_state(), g[2])
            bs.append(b)
            clock.set(None)
        a, c = bs
        A, C = _adapters(a), _adapters(c)
        assert A.keys() == C.keys() and all(torch.equal(A[k], C[k]) for k in A)
        la = open(os.path.join(a.home, DN.BANK_FILE)).read()
        lc = open(os.path.join(c.home, DN.BANK_FILE)).read()
        assert la == lc and la.count("\n") == a.last_dream_record["bank_after"] > 0
        assert a.cortex.active and a.last_dream_record["norm"] > 0
        assert os.path.exists(os.path.join(a.home, "dream_night1.json"))
        for b in bs:
            b.release()
    finally:
        clock.set(None)


# ---------------------------------------------------------------- (d) never read awake
def test_bank_is_never_read_awake(cx, tmp_path, monkeypatch, small):
    try:
        b = _night(tmp_path, "w", cx)
        b.sleep()
        b.save()
        n0 = DN.READS["awake"]
        real_open = builtins.open

        def guard(path, *a, **k):
            if str(path).endswith(DN.BANK_FILE):
                raise AssertionError("the dream bank was opened awake")
            return real_open(path, *a, **k)
        monkeypatch.setattr(builtins, "open", guard)
        for t in CONV + MORE:
            r, info = b.hear(t)
            assert info["dream_nights"] == {"bank_reads_awake": n0}
        b.save()
        monkeypatch.setattr(builtins, "open", real_open)
        assert DN.READS["awake"] == n0 == 0
        b.release()
        b2 = _home(tmp_path, "w", cx, )   # reopen (no restart night: sleep_on_restart False): no read either
        assert DN.READS["awake"] == 0
        b2.release()
    finally:
        clock.set(None)


# ---------------------------------------------------------------- (e) supersede, self items, norm cap
def test_superseded_items_deleted_self_items_first_night_only_and_norm_cap(cx, tmp_path, small):
    try:
        b = _night(tmp_path, "s", cx)
        b.sleep()
        r1 = b.last_dream_record
        assert r1["added"]["self"] > 0 and r1["first_dream_night"]
        bank = DN.Bank(b.home)
        with DN.sleeping():
            items = bank.load()
        e = next(x for x in b.hippocampus.episodes if not x.permanent)
        eid = DN.episode_id(e)
        hit = sum(1 for it in items if eid in it["ctx"] or eid in it["src"])
        assert hit > 0
        e.silent = True   # superseded
        b.meta["dream_nights"]["night1_norm"] = 1e-3   # the cap must fire tonight
        _talk(b, MORE)
        b.sleep()
        r2 = b.last_dream_record
        assert r2["deleted_superseded"] == hit and not r2["first_dream_night"] and r2["added"]["self"] == 0
        with DN.sleeping():
            after = bank.load()
        assert not any(eid in it["ctx"] or eid in it["src"] for it in after)
        assert r2["cap_fired"] and r2["cap_fires"] == 1 and b.meta["dream_nights"]["cap_fires"] == 1
        assert abs(b.cortex.plastic.adapter_norm() - DN.NORM_CAP * 1e-3) < 1e-6 and r2["norm_raw"] > DN.NORM_CAP * 1e-3
        b.release()
    finally:
        clock.set(None)


# ---------------------------------------------------------------- (f) frozen teacher, reply-only loss, reinit, offsets
@pytest.mark.parametrize("mode", ["rebuild", "rebuild_contrast"])
def test_teacher_stage_runs_adapters_off_no_grad(cx, tmp_path, monkeypatch, small, mode):
    from brain.plastic_cortex import PlasticCortex
    monkeypatch.setattr(DN, "CONTRAST_K", 2)
    try:
        b = _night(tmp_path, "t", cx, dream_nights=mode)
        b.sleep()   # night 1: the adapters move
        assert b.cortex.active
        _talk(b, MORE)
        seen, stage = [], {"on": False}
        orig_f = PlasticCortex.forward

        def spy(self, tokens, state=None):
            if stage["on"]:
                seen.append((self.enabled, torch.is_grad_enabled()))
            return orig_f(self, tokens, state)
        monkeypatch.setattr(PlasticCortex, "forward", spy)
        orig_t = DN.teacher_items

        def staged(*a, **k):
            stage["on"] = True
            try:
                return orig_t(*a, **k)
            finally:
                stage["on"] = False
        monkeypatch.setattr(DN, "teacher_items", staged)
        b.sleep()
        assert seen and all(en is False and not g for en, g in seen)
        b.release()
    finally:
        clock.set(None)


def test_item_loss_has_no_gradient_on_the_user_turn():
    torch.manual_seed(0)
    V, P, R = 50, 7, 4
    logits = torch.randn(P + R - 1, V, requires_grad=True)
    t = torch.log_softmax(torch.randn(R, V), -1)
    v, i = t.topk(DN.TOPK if DN.TOPK < V else 8, -1)
    tail = (1 - v.exp().sum(-1)).clamp_min(0)
    loss = DN.item_loss(logits, P, R, i, v, tail)
    loss.backward()
    g = logits.grad.abs().sum(-1)
    assert torch.all(g[:P - 1] == 0) and torch.all(g[P - 1:] > 0)


def test_reinit_equals_a_fresh_plastic_cortex(cx):
    from brain.plastic_cortex import PlasticCortex
    torch.manual_seed(123)
    fresh = PlasticCortex(cx, rank=8)
    other = PlasticCortex(cx, rank=8)
    with torch.no_grad():
        for d in (other.B_k, other.B_v):
            for p in d.values():
                p.add_(1.0)
    r0 = torch.get_rng_state()
    other.reinit_adapters(torch.Generator().manual_seed(123))
    assert torch.equal(r0, torch.get_rng_state())
    F, O = fresh.state_dict(), other.state_dict()
    assert F.keys() == O.keys() and all(torch.equal(F[k], O[k]) for k in F)


def test_offsets_collide_with_no_other():
    import brain.brain as bb
    import brain.sleep as S
    from brain import basin_meter, dream_renorm, erm
    from brain.experiments import sirh_stage0r as S0R
    others = {bb.KEEP_BANK_SEED_OFFSET, bb.RELEASE_SEED_OFFSET, bb.FOREIGN_BANK_OFFSET, bb.HOLD_METER_OFFSET,
              bb.DEPOSIT_SEED_OFFSET, bb.GATE_SEED_OFFSET, bb.HSW_SEED_OFFSET, bb.UNG2_SEED_OFFSET, S.UNCOUPLED_SEED_OFFSET,
              S.FOREIGN_PICK_OFFSET, S.REPLY_HOLD_OFFSET, basin_meter.BSH_OFFSET, dream_renorm.DCR_OFFSET, erm.SHUF_OFFSET,
              *S0R.OTHER_OFFSETS, 7919}
    assert len(set(DN.OFFSETS)) == len(DN.OFFSETS)
    for a in DN.OFFSETS:   # also no two offsets within a 10000-night / 10000-item window of each other
        assert all(abs(a - o) > 10 ** 6 for o in others)
        assert all(abs(a - c) > 10 ** 6 for c in DN.OFFSETS if c != a)


# ---------------------------------------------------------------- (g) refusals, class default
def test_refusals_and_class_default(cx, tmp_path, small):
    for bad in ("always", True, "Rebuild"):
        with pytest.raises(ValueError, match="dream_nights must be"):
            Brain(str(tmp_path / "x"), cortex=cx, **KW, dream_nights=bad)
    for n, kw in enumerate(({"sleep_downscale": 0.5}, {"keep_bank": "prior"}, {"uncoupled": "store"}, {"near_miss": 2},
                            {"carry_state": True}, {"morning_gist": True})):
        with pytest.raises(ValueError, match="dream_nights is a separate night"):
            Brain(str(tmp_path / f"y{n}"), cortex=cx, **KW, dream_nights="rebuild", **kw)
    b0 = Brain.__new__(Brain)
    assert b0.dream_nights is None and b0.last_dream_record is None
    try:
        b = _night(tmp_path, "r", cx)
        b.sleep()
        b.save()
        b.release()
        b = Brain(str(tmp_path / "r"), cortex=cx, **KW)   # opened OFF: talking is fine, an OFF night is refused
        _talk(b, MORE)
        with pytest.raises(ValueError, match="episode-replay night is refused"):
            b.sleep()
        b.release()
        b = _home(tmp_path, "r", cx)
        b.meta["dream_nights"]["reader"] = "f" * 64
        with pytest.raises(ValueError, match="dream nights ran on reader"):
            b.sleep()
        b.release()
    finally:
        clock.set(None)


# ---------------------------------------------------------------- (h) life_long
def test_life_long_flag_off_inert_on_adds_its_keys(tmp_path, monkeypatch):
    from brain.eval import life, life_weekly as LW, life_long as LL
    from brain.tests.test_life_long import tiny
    calls = []

    def fake_live(trunk, cortex, day, ledger, sim, seed, brain_kw, sleeps, *a, **k):
        calls.append(("live", dict(brain_kw)))
        os.makedirs(trunk, exist_ok=True)
        with open(os.path.join(trunk, "meta.json"), "w") as fh:
            fh.write("{}")
        with open(os.path.join(trunk, DN.BANK_FILE), "w") as fh:
            fh.write("{}\n")
        rows = [{"day": day["day"], "kind": t["kind"], "you": t["text"], "brain": "ok", "recalled": None, "item": t["item"]}
                for t in day["turns"]]
        return rows, {"night": day["day"], "live_seconds": 0.0, "seconds": 0.0, "slept": True}

    def fake_probe(trunk, cortex, arm, qs, ctx, sim, seed, brain_kw, work):
        calls.append((arm, dict(brain_kw), os.path.exists(os.path.join(trunk, DN.BANK_FILE)), len(qs)))
        rows = []
        for pos, q in enumerate(qs):
            r = LW.score_row(q, "ok", None, ctx)
            r["pos"] = pos
            if brain_kw.get("dream_nights"):
                r["dream_nights"] = {"bank_reads_awake": 0}
            rows.append(r)
        return {"arm": arm, "rows": rows, "summary": LW.summarize(rows), "seconds": 0.0, "dropped_probe_episodes": 0,
                "dropped_probe_qids": [], "use_touched_questions": 0}
    monkeypatch.setattr(life, "live_day", fake_live)
    monkeypatch.setattr(LW, "probe_arm", fake_probe)
    monkeypatch.setattr(LW, "free_gpu", lambda: None)
    U = {"life_id": "L-dev-99", "version": 2, "_sha256": "u", "probes": [
        {"id": "u1", "type": "uu", "question": "plan me a walk", "cps": [2, 9], "earliest_day": 2, "facts": ["f_dog"]},
        {"id": "c1", "type": "control", "question": "lure", "cps": [9], "earliest_day": 2, "lure_facts": ["f_kate"]}]}

    def go(tag, arms, **kw):
        calls.clear()
        r = LL.run(object(), tiny(), 7, str(tmp_path / tag / "h"), str(tmp_path / tag / "o"), arms=arms, log=lambda *_: None, uu=U, **kw)
        r = json.loads(json.dumps(r, default=str))
        for k in ("timing", "provenance", "host"):
            r.pop(k, None)
        return r, list(calls)
    base, c0 = go("a", ("intact", "hippocampus-off"))
    off, c1 = go("b", ("intact", "hippocampus-off"), dream=None, keep_cp=False)
    assert json.dumps(base, sort_keys=True) == json.dumps(off, sort_keys=True) and "dream_nights" not in off
    assert all("dream_nights" not in c[1] for c in c0)
    assert not any(k.startswith("cp") for k in os.listdir(tmp_path / "a" / "h"))
    with pytest.raises(ValueError, match="dream-nights must be"):
        go("e", ("intact",), dream="sometimes")
    on, c2 = go("d", ("intact", "hippocampus-off"), dream="rebuild", keep_cp=True)
    assert on["dream_nights"] == "rebuild" and on["brain_kw"]["dream_nights"] == "rebuild" and on["keep_cp_copies"]
    assert all(c[1].get("dream_nights") == "rebuild" for c in c2)
    hd = tmp_path / "d" / "h"
    assert sorted(k for k in os.listdir(hd) if k.startswith("cp")) == sorted(f"cp{d}" for d in on["checkpoints"])
    assert os.path.exists(hd / "cp2" / DN.BANK_FILE)
    for d in on["cp"]:
        e5 = on["cp"][d]["e5"]
        assert e5["identical"] and e5["n"] >= 1 and e5["bank_reads_awake_max"] == 0
    nob = [c for c in c2 if c[0] == "hippocampus-off" and c[2] is False]   # the bank-deleted copy
    assert nob and all(c[3] <= LL.E5_N for c in nob)
    rows = on["cp"][str(on["checkpoints"][-1])]["uu"]["intact"]["rows"]
    assert all(r["dream_nights"] == {"bank_reads_awake": 0} for r in rows)
    ap = LL.build_parser()
    a = ap.parse_args(["--life", "x", "--seed", "1", "--out", "o"])
    assert a.dream_nights is None and not a.keep_cp_copies


def test_live_day_records_the_dream_summary():
    from brain.eval import life
    rec = {"night": 3, "dreams": [{"dream": "x"}], "bank_after": 5}
    assert life.dream_summary(rec) == {"night": 3, "bank_after": 5}


def test_context_places_neighbours_and_holds_the_cap(cx, tmp_path, monkeypatch, small):
    try:
        b = _night(tmp_path, "c", cx)
        b.sleep()   # night 1: TELL are old now
        _talk(b, MORE)
        b.sleep()
        c = b.last_dream_record["context"]
        assert c["n_tellings_in"] == len(MORE) and c["n_neighbours_in"] >= 1 and c["tokens"] <= DN.CTX_CAP
        assert any(x["role"] == "neighbour" for x in c["layout"])
        _talk(b, ["My aunt keeps bees in Devon.", "We are painting the kitchen green this weekend."])
        self_tok = len(cx.pipe.encode("".join(f"{e.text}\n\n" for e in b.hippocampus.episodes if e.permanent)))
        monkeypatch.setattr(DN, "CTX_CAP", self_tok + 25)   # room for one short telling exchange (6-token replies), no neighbour
        b.sleep()
        c = b.last_dream_record["context"]
        assert c["tokens"] <= DN.CTX_CAP and c["dropped_tellings"] >= 1 and c["n_neighbours_in"] == 0
        assert c["n_tellings_in"] + c["dropped_tellings"] == c["n_new_tellings"]
        b.release()
    finally:
        clock.set(None)


# ---------------------------------------------------------------- (i) the fixes: dedup and contrast
import sys  # noqa: E402

import brain as _brain_pkg  # noqa: E402

SMALL = {"G1_PER_TELLING": 2, "G2_PER_NIGHT": 3, "REPLY_TOKENS": 6}


def _nights(tmp_path, tag, cx, mode, mod=None, n=2):
    """Two dream nights (TELL, then MORE) on a fresh home; mod: a dream_nights module to run them with (the pinned ref).
    -> {bank lines, adapters, records (no seconds), replies, items}."""
    _ticks()
    old = (sys.modules["brain.dream_nights"], _brain_pkg.dream_nights)
    if mod is not None:
        sys.modules["brain.dream_nights"], _brain_pkg.dream_nights = mod, mod
    try:
        b = _home(tmp_path, tag, cx, dream_nights=mode)
        out = {"recs": [], "replies": [], "banks": []}
        for turns in (TELL, MORE)[:n]:
            out["replies"].append(_talk(b, turns))
            b.sleep()
            r = json.loads(json.dumps(b.last_dream_record))
            r.pop("seconds")
            r.pop("reads")
            out["recs"].append(r)
            out["banks"].append(open(os.path.join(b.home, DN.BANK_FILE)).read())
        out["replies"].append(_talk(b, CONV))
        out["adapters"] = _adapters(b)
        out["state"] = [x.clone() for x in b.state]
        b.release()
        return out
    finally:
        sys.modules["brain.dream_nights"], _brain_pkg.dream_nights = old
        clock.set(None)


def _ref_dn(monkeypatch):
    ref = _ref_module("brain/dream_nights.py", "dn", ref=DN_REF)
    for k, v in SMALL.items():
        monkeypatch.setattr(ref, k, v)
    return ref


def _same(a, c, recs=True):
    assert a["replies"] == c["replies"] and a["banks"] == c["banks"]
    assert a["adapters"].keys() == c["adapters"].keys() and all(torch.equal(a["adapters"][k], c["adapters"][k]) for k in a["adapters"])
    assert all(torch.equal(x, y) for x, y in zip(a["state"], c["state"]))
    if recs:
        assert a["recs"] == c["recs"]


def test_rebuild_is_byte_identical_to_dn_ref(cx, tmp_path, monkeypatch, small):
    ref = _ref_dn(monkeypatch)
    a = _nights(tmp_path, "ref", cx, "rebuild", mod=ref)
    c = _nights(tmp_path, "new", cx, "rebuild")
    _same(a, c)
    assert all("dedup" not in r and "contrast" not in r for r in c["recs"])
    assert all('"contrast' not in line for bank in c["banks"] for line in bank.splitlines())


def test_dedup_unit():
    its = [{"reply_ids": [1, 2], "reply": "a", "night": 1, "id": "x0"}, {"reply_ids": [3], "reply": "b", "night": 1, "id": "x1"},
           {"reply_ids": [1, 2], "reply": "a", "night": 2, "id": "x2"}, {"reply_ids": [1, 2], "reply": "a", "night": 2, "id": "x3"},
           {"reply_ids": [3, 4], "reply": "b2", "night": 2, "id": "x4"}]
    kept, rec = DN.dedup(its)
    assert [i["id"] for i in kept] == ["x0", "x1", "x4"]
    assert rec == {"dropped": 2, "clusters": 1, "top": [{"text": "a", "n": 3, "first_night": 1}]}
    assert DN.dedup([]) == ([], {"dropped": 0, "clusters": 0, "top": []})


def test_dedup_on_natural_nights_is_rebuild_minus_the_repeats(cx, tmp_path, small):
    r = _nights(tmp_path, "r", cx, "rebuild")
    d = _nights(tmp_path, "d", cx, "rebuild_dedup")
    for night, (br, bd, rr, rd) in enumerate(zip(r["banks"], d["banks"], r["recs"], d["recs"]), 1):
        assert rd["mode"] == "rebuild_dedup" and "dedup" in rd and "dedup" not in rr
        assert rd["teacher_identical_share"] == rr["teacher_identical_share"] and rd["dreams"] == rr["dreams"]
        if night == 1:   # identical banks up to the dedup on night 1 (night 2 starts from a different bank)
            exp, seen = [], set()
            for line in br.splitlines():
                k = tuple(json.loads(line)["reply_ids"])
                if k not in seen:
                    seen.add(k)
                    exp.append(line)
            assert bd.splitlines() == exp
            assert rd["dedup"]["dropped_new"] == len(br.splitlines()) - len(exp) and rd["dedup"]["dropped_old"] == 0
        ids = [tuple(json.loads(line)["reply_ids"]) for line in bd.splitlines()]
        assert len(ids) == len(set(ids)) == rd["bank_after"]
    if all(x["dedup"]["dropped_new"] == 0 for x in d["recs"]):   # nothing repeated: the night is the rebuild night
        _same(r, d, recs=False)


def test_dedup_drops_exact_repeats_and_records_it(cx, tmp_path, monkeypatch, small):
    """A teacher that gives ONE reply to every dream (the R1 failure, forced): rebuild keeps them all, rebuild_dedup keeps
    the first and drops the rest tonight and every repeat of a bank item on the next night."""
    real, cache = DN.teacher_reply, []

    def one_reply(*a, **k):
        if not cache:
            cache.append(real(*a, **k))
        ids, text, rows = cache[0]
        return list(ids), text, rows.clone()
    monkeypatch.setattr(DN, "teacher_reply", one_reply)
    r = _nights(tmp_path, "r", cx, "rebuild")
    cache.clear()
    d = _nights(tmp_path, "d", cx, "rebuild_dedup")
    r1, d1, d2 = r["recs"][0], d["recs"][0], d["recs"][1]
    n1, n2 = d1["teacher_items"]["n_items"], d2["teacher_items"]["n_items"]
    assert n1 > 1 and n2 > 0 and r1["bank_after"] == n1
    assert abs(d1["teacher_identical_share"] - (1 - 1 / n1)) < 1e-12
    assert d1["bank_after"] == 1 and d1["dedup"]["dropped_new"] == n1 - 1 and d1["dedup"]["clusters"] == 1
    assert d1["dedup"]["top"][0]["n"] == n1 and d1["dedup"]["top"][0]["first_night"] == 1
    assert d2["dedup"]["dropped_old"] == 0 and d2["dedup"]["dropped_new"] == n2 and d2["bank_after"] == 1
    assert d2["dedup"]["top"][0]["n"] == n2 + 1
    assert len(d["banks"][1].splitlines()) == 1 and len(r["banks"][1].splitlines()) == r["recs"][1]["bank_after"] > n1


def test_contrast_k1_equals_dedup(cx, tmp_path, monkeypatch, small):
    monkeypatch.setattr(DN, "CONTRAST_K", 1)
    d = _nights(tmp_path, "d", cx, "rebuild_dedup")
    c = _nights(tmp_path, "c", cx, "rebuild_contrast")
    _same(d, c, recs=False)
    for rd, rc in zip(d["recs"], c["recs"]):
        assert {**rc, "mode": "rebuild_dedup"} == rd


def test_contrast_keeps_the_max_contrast_sample(cx, tmp_path, monkeypatch, small):
    monkeypatch.setattr(DN, "CONTRAST_K", 3)
    r = _nights(tmp_path, "r", cx, "rebuild", n=1)
    c = _nights(tmp_path, "c", cx, "rebuild_contrast", n=1)
    rc = c["recs"][0]
    reb = {json.loads(line)["id"]: json.loads(line) for line in r["banks"][0].splitlines()}
    items = [json.loads(line) for line in c["banks"][0].splitlines()]
    assert items and all("contrast" in it and "contrast_s0" in it for it in items)
    for it in items:
        assert it["contrast_s0"] is None or it["contrast"] >= it["contrast_s0"]
        if it["contrast_s0"] is not None and it["contrast"] == it["contrast_s0"] and it["id"] in reb:
            assert it["reply_ids"] == reb[it["id"]]["reply_ids"]   # sample 0 is the rebuild sample (same seed)
    con = rc["contrast"]
    assert con["k"] == 3 and con["n"] == rc["teacher_items"]["n_items"]
    cs = [d["contrast"] for d in rc["dreams"]]
    assert abs(con["mean"] - sum(cs) / len(cs)) < 1e-9 and con["share_pos"] == sum(x > 0 for x in cs) / len(cs)
    assert con["mean"] >= con["mean_s0"]
    assert "dedup" in rc


def test_contrast_score_is_the_per_token_log_ratio():
    lp_c = torch.log_softmax(torch.tensor([[2.0, 0.0, 0.0], [0.0, 1.0, 0.0]]), -1)
    lp_s = torch.log_softmax(torch.zeros(2, 3), -1)
    want = float(((lp_c[0, 0] - lp_s[0, 0]) + (lp_c[1, 2] - lp_s[1, 2])) / 2)
    assert abs(DN.contrast(lp_c, lp_s, [0, 2]) - want) < 1e-6
