# Capability: Lifelong learning (forgetting with savings)
# Record: brain/research/2026-12-10-expression-decay-design.md (UGE-CR); DRAFT prereg brain/research/2026-12-11-uge-cr-step0-prereg.md
# Expected-fail: none (mechanics on the real 0.1B cortex, CPU: OFF byte-identity against the last commit without UGE-CR,
#   decay arithmetic on dt, the raise branch, retirement, un-silence on recall, meta persistence; the runner's plan)
"""Use-gated expression decay with consolidation retirement (Brain(block_decay="use"), default OFF). CPU, 0.1B cortex."""
import importlib.util
import json
import os
import subprocess
import sys
import tempfile

import numpy as np
import pytest
import torch

import brain.brain as BRAIN
from brain import clock
from brain.hippocampus import Hippocampus

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REF = "e0467892b"   # the last commit without UGE-CR (pinned)
T0 = 1_800_000_000.0
DAY = 86400.0
TELL = ["My cat is called Pixel.", "I drive a red Volvo.", "My sister's name is Marguerite."]
NEW = "My bicycle is painted bright green."


class _Clock:
    """A settable ticking clock (1 ms per read, as the life's SimClock)."""
    def __init__(self, t):
        self.t, self.n = t, 0

    def now(self):
        self.n += 1
        return self.t + self.n * 1e-3

    def to(self, t):
        self.t, self.n = t, 0


@pytest.fixture(scope="module")
def cortex01():
    from brain.cortex import Cortex, resolve_model
    try:
        path = resolve_model("0.1b")
    except Exception:
        pytest.skip("no 0.1B cortex")
    if not os.path.exists(path):
        pytest.skip("no 0.1B cortex")
    return Cortex(model_path=path, device="cpu")


@pytest.fixture(autouse=True)
def _unclock():
    yield
    clock.set(None)


def _ref_module(rel: str, name: str):
    try:
        src = subprocess.run(["git", "-C", ROOT, "show", f"{REF}:{rel}"], capture_output=True, text=True,
                             check=True).stdout
    except Exception:
        pytest.skip(f"{REF} not available")
    with tempfile.TemporaryDirectory(prefix="ref_decay_") as tmp:
        path = os.path.join(tmp, f"_ref_{name}_decay_test.py")
        with open(path, "w") as fh:
            fh.write(src)
        spec = importlib.util.spec_from_file_location(f"brain._ref_{name}_decay_test", path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
    return mod


def _brain(home, cortex, steps=3, mod=BRAIN, **kw):
    return mod.Brain(home, cortex=cortex, sleep_on_restart=False, sleep_steps=steps, sleep_seed=7, inquiry=None, **kw)


DECAY = {"synapse_blocks": "night", "block_recog": "onset", "block_decay": "use"}


def _life(tmp_path, cortex01, steps=3, name="h", **kw):
    """Day 1 tells TELL, night 1 freezes block 1; day 2 (one day later) tells NEW. -> (brain, clock)."""
    ck = _Clock(T0)
    clock.set(ck.now)
    b = _brain(str(tmp_path / name), cortex01, steps=steps, **(kw or DECAY))
    for t in TELL:
        b.hear(t)
    ck.to(T0 + 14 * 3600)
    b.sleep()
    ck.to(T0 + DAY)
    b.hear(NEW)
    return b, ck


def _gains(p, k=0):
    return torch.cat([g.detach().flatten() for g in p.blocks[k].gains()])


# ---------------------------------------------------------------- switch, OFF identity
def test_switch_values_and_needs(tmp_path, cortex01):
    assert BRAIN.BLOCK_DECAY_MODES == (None, "use") and BRAIN.GAIN_HALF_LIFE_DAYS == 1.0
    with pytest.raises(ValueError):
        _brain(str(tmp_path / "a"), cortex01, synapse_blocks="night", block_recog="onset", block_decay="time")
    with pytest.raises(ValueError):
        _brain(str(tmp_path / "b"), cortex01, synapse_blocks="night", block_decay="use")   # no block_recog
    with pytest.raises(ValueError):
        _brain(str(tmp_path / "c"), cortex01, block_decay="use")   # no synapse_blocks
    b = _brain(str(tmp_path / "d"), cortex01, synapse_blocks="night", block_recog="onset")
    assert b.block_decay is None and b.last_retire_record is None
    assert "REACTIVATE_SILENT" not in vars(b.hippocampus) and not b.hippocampus.REACTIVATE_SILENT
    b.release()
    b = _brain(str(tmp_path / "e"), cortex01, **DECAY)
    assert b.block_decay == "use" and b.hippocampus.REACTIVATE_SILENT and not Hippocampus.REACTIVATE_SILENT
    b.release()


def _rgr_two_nights(mod, home, cortex):
    """The RGR life of test_block_recog (block 1 released at 0 after night 1, re-told on day 2), two nights, decay off."""
    ck = _Clock(T0)
    clock.set(ck.now)
    torch.manual_seed(0)
    b = _brain(home, cortex, steps=4, mod=mod, synapse_blocks="night", block_recog="onset")
    for t in TELL:
        b.hear(t)
    ck.to(T0 + 14 * 3600)
    l1 = b.sleep()
    p = b.cortex.plastic
    p.hold_block(0)
    p.release_block(0)
    b._adapters_dirty = True
    b.cortex.refresh()
    ck.to(T0 + DAY)
    b.hear(TELL[0])
    b.hear(NEW)
    ck.to(T0 + DAY + 14 * 3600)
    l2 = b.sleep()
    rec = json.loads(json.dumps(b.last_block_recog_record))
    b.save()
    rng = (torch.get_rng_state(), )
    b.release()
    sd = torch.load(os.path.join(home, "cortex_adapters.pt"), weights_only=False)
    files = {f: open(os.path.join(home, f), "rb").read() for f in ("meta.json", "episodes.json")
             if os.path.exists(os.path.join(home, f))}
    return l1, l2, rec, sd, files, rng


def test_off_rgr_life_identical_to_ref(tmp_path, cortex01):
    ref = _ref_module("brain/brain.py", "brain")
    a = _rgr_two_nights(ref, str(tmp_path / "ref"), cortex01)
    b = _rgr_two_nights(BRAIN, str(tmp_path / "new"), cortex01)
    assert a[0] == b[0] and a[1] == b[1] and a[2] == b[2]
    assert a[3]["blocks"] == b[3]["blocks"] and list(a[3]["adapters"]) == list(b[3]["adapters"])
    assert all(torch.equal(a[3]["adapters"][k], b[3]["adapters"][k]) for k in a[3]["adapters"])
    assert a[4] == b[4] and b"block_decay" not in b[4]["meta.json"]
    assert torch.equal(a[5][0], b[5][0])


def test_off_compete_never_unsilences():
    h = Hippocampus()
    from brain.hippocampus import Episode
    h.episodes = [Episode(text=f"User: {t}", delta=[], key=torch.zeros(2)) for t in TELL]
    h.episodes[1].silent = True
    ep, _ = h._compete(torch.tensor([0.0, 0.9, 0.1]), True, T0)
    assert ep is h.episodes[1] and ep.silent   # the flag is off: recall is the original code
    h.REACTIVATE_SILENT = True
    ep, _ = h._compete(torch.tensor([0.0, 0.9, 0.1]), True, T0)
    assert ep is h.episodes[1] and not ep.silent
    h.episodes[2].silent = True   # the gated path (sims given) un-silences too
    ep, _ = h._compete(torch.tensor([0.0, 0.1, 0.9]), True, T0, sims=torch.tensor([0.0, 0.1, 0.9]))
    assert ep is h.episodes[2] and not ep.silent
    h.FREEZE_USE = True   # a frozen probe changes nothing
    h.episodes[2].silent = True
    h._compete(torch.tensor([0.0, 0.1, 0.9]), True, T0, sims=torch.tensor([0.0, 0.1, 0.9]))
    assert h.episodes[2].silent


# ---------------------------------------------------------------- block expression: decay and raise
def test_decay_arithmetic_on_dt(tmp_path, cortex01, monkeypatch):
    b, ck = _life(tmp_path, cortex01)
    p = b.cortex.plastic
    assert len(p.blocks) == 1 and bool((_gains(p) == 1).all())
    monkeypatch.setattr(BRAIN, "RECOG_THETA", 1e6)   # nothing is recognised: every block decays
    last = b.meta["last_sleep"]
    rng = torch.get_rng_state()
    r = b._express_blocks(p, b._night_episodes(), last + DAY)
    assert torch.equal(rng, torch.get_rng_state())   # no RNG drawn
    assert r["dt"] == pytest.approx(1.0) and r["n_scored"] == 1   # only NEW was used since the last sleep
    assert r["n_scored_permanent"] == 0
    blk = r["blocks"][0]
    assert blk["branch"] == "decay" and blk["decayed"] and not blk["released"] and blk["target"] == 0.0
    assert bool((_gains(p) == 0.5).all()) and not p.blocks[0].trainable
    r = b._express_blocks(p, b._night_episodes(), last + 2.5 * DAY)
    assert r["dt"] == pytest.approx(2.5)
    assert torch.allclose(_gains(p), torch.full_like(_gains(p), 0.5 * 0.5 ** 2.5), rtol=1e-6)
    for e in b.hippocampus.episodes:   # no used episode: every block still decays
        e.last_used = min(e.last_used, last)
    g0 = _gains(p).clone()
    r = b._express_blocks(p, b._night_episodes(), last + DAY)
    assert r["n_scored"] == 0 and r["blocks"][0]["u"] is None and r["blocks"][0]["decayed"]
    assert torch.allclose(_gains(p), g0 * 0.5)
    b.release()


def test_marginal_score_is_gain_independent_and_raise_branch(tmp_path, cortex01, monkeypatch):
    b, ck = _life(tmp_path, cortex01, steps=30)
    ck.to(T0 + DAY + 3600)
    b.hear(TELL[0])   # a re-telling: used since the last sleep
    p = b.cortex.plastic
    last = b.meta["last_sleep"]
    eps = b._night_episodes()
    monkeypatch.setattr(BRAIN, "RECOG_THETA", 1e6)
    with torch.no_grad():
        for g in p.blocks[0].gains():
            g.fill_(0.3)
    u03 = b._express_blocks(p, eps, last + DAY)["blocks"][0]["scores"]
    with torch.no_grad():
        for g in p.blocks[0].gains():
            g.fill_(0.9)
    u09 = b._express_blocks(p, eps, last + DAY)["blocks"][0]["scores"]
    assert u03 == u09   # g_k = 1 vs g_k = 0: the current gain does not enter
    texts = [f"{e.text}\n\n" for e in eps if e.last_used > last]
    told = texts.index(f"User: {TELL[0]}\n\n")
    assert u03[told] == max(u03)   # the block recognises the re-told fact more than the new one
    u = max(u03)
    with torch.no_grad():
        for g in p.blocks[0].gains():
            g.fill_(0.25)
    p.fix_block(0)
    monkeypatch.setattr(BRAIN, "RECOG_THETA", u - 0.5)   # target 0.5
    r = b._express_blocks(p, eps, last + DAY)
    blk = r["blocks"][0]
    assert blk["branch"] == "raise" and blk["released"] and abs(blk["target"] - 0.5) < 1e-3
    assert torch.allclose(_gains(p), torch.full_like(_gains(p), 0.5), atol=1e-3) and p.blocks[0].trainable
    r = b._express_blocks(p, eps, last + DAY)   # max(g, target): never down; still released
    assert torch.allclose(_gains(p), torch.full_like(_gains(p), 0.5), atol=1e-3) and p.blocks[0].trainable
    p.fix_block(0, 1.0)   # at full gain: raised to nothing, not released
    r = b._express_blocks(p, eps, last + DAY)
    assert r["blocks"][0]["branch"] == "raise" and not r["blocks"][0]["released"] and not p.blocks[0].trainable
    assert bool((_gains(p) == 1).all())
    p.fix_block(0, 0.25)   # the T arm's control: the raise off, released at its own gain (gradient refill only)
    b._decay_raise = False
    r = b._express_blocks(p, eps, last + DAY)
    assert r["blocks"][0]["branch"] == "raise" and r["blocks"][0]["released"] and not r["raise"]
    assert bool((_gains(p) == 0.25).all()) and p.blocks[0].trainable
    b.release()


# ---------------------------------------------------------------- retirement and reactivation
def test_retirement_marks_silent_keeps_key_and_delta(tmp_path, cortex01, monkeypatch):
    b, ck = _life(tmp_path, cortex01)
    p = b.cortex.plastic
    eps = b.hippocampus.episodes
    perm = [i for i, e in enumerate(eps) if e.permanent]
    told = [i for i, e in enumerate(eps) if e.text in {f"User: {t}" for t in TELL}]
    new = [i for i, e in enumerate(eps) if e.text == f"User: {NEW}"]
    assert perm and len(told) == 3 and len(new) == 1
    keys = {i: eps[i].key.clone() for i in told}
    deltas = {i: [None if d is None else d.clone() for d in eps[i].delta] for i in told}
    monkeypatch.setattr(BRAIN, "RECOG_THETA", 1e6)   # nothing consolidated enough: nothing retired
    r = b._retire_consolidated(p, b.meta["last_sleep"] + DAY)
    assert r["retired"] == [] and {x["index"] for x in r["episodes"]} == set(told)
    assert not any(e.silent for e in eps)
    monkeypatch.setattr(BRAIN, "RECOG_THETA", -1e6)   # every candidate retires; permanent and used ones never do
    rng = torch.get_rng_state()
    r = b._retire_consolidated(p, b.meta["last_sleep"] + DAY)
    assert torch.equal(rng, torch.get_rng_state())
    assert r["retired"] == told and r["permanent"] == perm and r["n_candidates"] == 3
    assert all(eps[i].silent for i in told) and not any(eps[i].silent for i in perm + new)
    for i in told:   # key and delta stay
        assert torch.equal(eps[i].key, keys[i])
        assert all((a is None and c is None) or torch.equal(a, c) for a, c in zip(eps[i].delta, deltas[i]))
    assert all(eps[i] not in b._night_episodes() for i in told)
    b.release()


def test_sleep_retires_before_the_night_list(tmp_path, cortex01, monkeypatch):
    b, ck = _life(tmp_path, cortex01)
    monkeypatch.setattr(BRAIN, "RECOG_THETA", -1e6)
    seen = {}
    real = BRAIN.replay_into_cortex

    def spy(plastic, base, episodes, *a, **kw):
        seen["texts"] = [t for t, _ in episodes]
        seen["g"] = _gains(plastic).clone()
        return real(plastic, base, episodes, *a, **kw)
    monkeypatch.setattr(BRAIN, "replay_into_cortex", spy)
    ck.to(T0 + DAY + 14 * 3600)
    b.sleep()
    rr, br = b.last_retire_record, b.last_block_recog_record
    assert len(rr["retired"]) == 3 and br["mode"] == "use" and br["dt"] == pytest.approx(1.0, abs=1e-6)
    assert not any(t.startswith(f"User: {x}") for t in seen["texts"] for x in TELL)
    assert f"User: {NEW}\n\n" in seen["texts"]
    assert br["blocks"][0]["branch"] == "raise" and br["blocks"][0]["target"] == 1.0   # theta -1e6: recognised
    assert bool((seen["g"] == 1).all())
    assert len(b.cortex.plastic.blocks) == 2
    b.release()


def test_recall_unsilences_under_the_switch(tmp_path, cortex01, monkeypatch):
    b, ck = _life(tmp_path, cortex01)
    p = b.cortex.plastic
    monkeypatch.setattr(BRAIN, "RECOG_THETA", -1e6)
    b._retire_consolidated(p, b.meta["last_sleep"] + DAY)
    eps = b.hippocampus.episodes
    i = [k for k, e in enumerate(eps) if e.text == f"User: {TELL[0]}"][0]
    assert eps[i].silent
    score = torch.zeros(len(eps))
    score[i] = 0.9
    ep, _ = b.hippocampus._compete(score, True, T0 + DAY)
    assert ep is eps[i] and not ep.silent and ep.last_used == T0 + DAY and ep in b._night_episodes()
    b.save()
    b.release()
    b2 = _brain(str(tmp_path / "h"), cortex01)   # the saved switch is adopted on open: the flag comes back
    assert b2.block_decay == "use" and b2.hippocampus.REACTIVATE_SILENT
    assert sum(e.silent for e in b2.hippocampus.episodes) == 2
    b2.release()


# ---------------------------------------------------------------- meta persistence and refusals
def test_meta_persistence_and_refusals(tmp_path, cortex01):
    b, ck = _life(tmp_path, cortex01)
    b.save()
    b.release()
    home = str(tmp_path / "h")
    assert json.load(open(os.path.join(home, "meta.json")))["block_decay"] == "use"
    b2 = _brain(home, cortex01, synapse_blocks="night")   # adopted
    assert b2.block_decay == "use"
    ck.to(T0 + DAY + 14 * 3600)
    with pytest.raises(ValueError, match="block_recog"):
        b2.sleep()   # a decay home sleeps only with recognition on
    b2.release()
    off, ck = _life(tmp_path, cortex01, name="off", synapse_blocks="night", block_recog="onset")
    off.save()
    off.release()
    assert "block_decay" not in json.load(open(os.path.join(str(tmp_path / "off"), "meta.json")))
    with pytest.raises(ValueError, match="without block_decay"):
        _brain(str(tmp_path / "off"), cortex01, **DECAY)   # a home that slept without it refuses it


# ---------------------------------------------------------------- the Step-0 runner's plan (no model)
def test_runner_plan_counts_and_sets():
    from brain.experiments import decay_blocks_step0 as D
    for seed in (11, 12):
        plan = D.make_plan(seed)
        assert plan["checks"]["problems"] == [] and plan["checks"]["n_eligible"] == D.BANK_ELIGIBLE
        assert len(plan["U"]) == 4 and plan["V"] == plan["fill"]["2"] and len(plan["V"]) == 8
        assert len(plan["donor"]) == D.SIZES["donor"]
        used = set().union(*(set(plan[s]) for s in ("Ap", "Bp", "U", "C", "D", "E", "floor", "donor")),
                           *(set(v) for v in plan["fill"].values()))
        assert len(used) == sum(len(plan[s]) for s in ("Ap", "Bp", "U", "C", "D", "E", "floor", "donor")) + 24
    assert D.make_plan(11) == D.make_plan(11) and D.make_plan(11) != D.make_plan(12)
    assert np.isclose(D.GAIN_HALF_LIFE, BRAIN.GAIN_HALF_LIFE_DAYS)


def test_recalled_permanent_episode_is_not_use(tmp_path, cortex01, monkeypatch):
    """Ruling 12-10 (review): identity is replayed into every block, so its recall is not use of one block's content."""
    b, ck = _life(tmp_path, cortex01)
    p = b.cortex.plastic
    last = b.meta["last_sleep"]
    perm = [e for e in b.hippocampus.episodes if e.permanent]
    assert perm, "the life must hold a permanent (identity) episode"
    for e in perm:
        e.last_used = last + 3600.0   # recalled during day 2
    monkeypatch.setattr(BRAIN, "RECOG_THETA", -1e6)   # anything scored would be recognised
    r = b._express_blocks(p, b._night_episodes(), last + DAY)
    assert r["n_scored"] == 1 and r["n_scored_permanent"] == 0   # only NEW
    assert r["n_recalled_permanent"] == sum(e in b._night_episodes() for e in perm) >= 1
    b.release()


def test_runner_review_fixes_greetings_verdict_seeds(tmp_path, monkeypatch):
    """Prereg review 12-10: greetings on days 1 and 5 only (day 5 fixed), arms sleep night 5 with retirement off,
    F4 is the secondary +U tag, K7 never kills, and a night-1 encoding VOID is replaced from 13, 14."""
    import json
    import random
    from brain.experiments import decay_blocks_step0 as D
    from brain.experiments import silent_step0 as S
    bank = S._bank()
    plan = D.make_plan(11)
    for n in (1, 2, 3, 4):
        turns = D.day_turns(plan, 11, "full", n, bank)
        greets = [t for t in turns if t["kind"] == "greet"]
        assert len(greets) == (1 if n == 1 else 0) and (n != 1 or turns[0]["kind"] == "greet")
        r = random.Random(11 * 1000 + n)   # the shuffle order is unchanged: a greeting is still drawn first
        r.randrange(len(bank.GREETINGS))
        ref = [{"kind": "tell", "item": i, "text": bank.ALL[i].telling}
               for i, k in D.day_items(plan, "full", n) for _ in range(k)]
        r.shuffle(ref)
        assert [t for t in turns if t["kind"] == "tell"] == ref
    split = {"A1": plan["Ap"][:8], "A2": plan["Ap"][8:]}
    t5 = D.day_turns(plan, 11, "A", 5, bank, split)
    assert t5[0] == {"kind": "greet", "item": None, "text": D.DAY5_GREETING}
    assert all(D.LINE_FLAGS[a]["_decay_retire"] is False for a in D.ARMS)
    assert D.LINE_FLAGS["T"]["_decay_raise"] is False and "_decay_raise" not in D.LINE_FLAGS["R"]

    def per(f4, k7=False):
        tr = {"status": "PASS", "kill": {"KF": False, "K7": k7}, "stop": {"F1": True, "F2": True, "F3": True},
              "go": {"F4": f4}}
        d5 = {"kill": {"K6": False, "KS_seed": False}, "go": {k: True for k in ("S1", "S2", "S3", "S4", "S5")},
              "T1": False}
        return {"trunk": tr, "day5": d5}
    assert D.verdict({11: per(True, k7=True), 12: per(True)})[0] == "GO+U"
    assert D.verdict({11: per(True), 12: per(False)})[0] == "GO"
    # seed pool: a seed below the night-1 A′ clause is replaced by the next pool seed
    monkeypatch.setattr(D, "SMOKE", {})
    for s, ok in ((11, False), (12, True), (13, True)):
        rows = [{"set": "Ap", "ok": i < (12 if ok else 6)} for i in range(16)]
        os.makedirs(os.path.dirname(D._out(str(tmp_path), "probe", "full", s, 1)), exist_ok=True)
        with open(D._out(str(tmp_path), "probe", "full", s, 1), "w") as fh:
            json.dump({"rows": rows}, fh)
    assert D.registered_seeds(str(tmp_path)) == ((12, 13), [11])
