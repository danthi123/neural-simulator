# Capability: Lifelong learning (forgetting with savings)
# Record: brain/research/2026-12-11-recognition-v2-design.md (RFG, sections 2 and 5)
# Expected-fail: none (mechanics on the real 0.1B cortex, CPU: OFF byte-identity against the last commit without RFG,
#   the provenance index, the freeze-time self-scale, the cue record, the onset expression and its record, persistence)
"""Recollection-and-familiarity gate (Brain(block_gate="rf"), default OFF). CPU, 0.1B cortex."""
import importlib.util
import json
import os
import subprocess
import sys
import tempfile

import pytest
import torch

import brain.brain as BRAIN
from brain import clock

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REF = "4dc7a0876"   # the last commit without RFG (pinned)
T0 = 1_800_000_000.0
DAY = 86400.0
TELL = ["My cat is called Pixel.", "I drive a red Volvo.", "My sister's name is Marguerite."]
NEW = "My bicycle is painted bright green."
DECAY = {"synapse_blocks": "night", "block_recog": "onset", "block_decay": "use"}
GATE = {**DECAY, "block_gate": "rf"}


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
    with tempfile.TemporaryDirectory(prefix="ref_gate_") as tmp:
        path = os.path.join(tmp, f"_ref_{name}_gate_test.py")
        with open(path, "w") as fh:
            fh.write(src)
        spec = importlib.util.spec_from_file_location(f"brain._ref_{name}_gate_test", path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
    return mod


def _brain(home, cortex, steps=3, mod=BRAIN, **kw):
    return mod.Brain(home, cortex=cortex, sleep_on_restart=False, sleep_steps=steps, sleep_seed=7, inquiry=None, **kw)


def _life(tmp_path, cortex01, steps=30, name="h", **kw):
    """Day 1 tells TELL, night 1 freezes block 0 (index + m_0); day 2 (one day later) re-tells TELL[0] verbatim (a
    fetch of its day-1 episode: a cue) and tells NEW. -> (brain, clock, day-2 infos)."""
    ck = _Clock(T0)
    clock.set(ck.now)
    b = _brain(str(tmp_path / name), cortex01, steps=steps, **(kw or GATE))
    for t in TELL:
        b.hear(t)
    ck.to(T0 + 14 * 3600)
    b.sleep()
    ck.to(T0 + DAY)
    infos = [b.hear(TELL[0])[1], b.hear(NEW)[1]]
    return b, ck, infos


def _gains(p, k=0):
    return torch.cat([g.detach().flatten() for g in p.blocks[k].gains()])


def _idx(b, text):
    return [i for i, e in enumerate(b.hippocampus.episodes) if e.text == f"User: {text}"]


# ---------------------------------------------------------------- switch, OFF identity
def test_switch_values_and_needs(tmp_path, cortex01):
    assert BRAIN.BLOCK_GATE_MODES == (None, "rf") and BRAIN.RFG_RHO_STAR == 0.5 and BRAIN.RECOG_THETA == 1.0
    with pytest.raises(ValueError):
        _brain(str(tmp_path / "a"), cortex01, **DECAY, block_gate="pbx")
    with pytest.raises(ValueError, match="block_decay"):
        _brain(str(tmp_path / "b"), cortex01, synapse_blocks="night", block_recog="onset", block_gate="rf")
    b = _brain(str(tmp_path / "c"), cortex01, **DECAY)
    assert b.block_gate is None
    b.release()
    b = _brain(str(tmp_path / "d"), cortex01, **GATE)
    assert b.block_gate == "rf"
    b.release()


def _uge_two_nights(mod, home, cortex, **kw):
    """A UGE-CR life (block_decay="use"), two nights, a verbatim re-telling on day 2 (a hear-path fetch)."""
    ck = _Clock(T0)
    clock.set(ck.now)
    torch.manual_seed(0)
    b = _brain(home, cortex, steps=4, mod=mod, **DECAY, **kw)
    for t in TELL:
        b.hear(t)
    ck.to(T0 + 14 * 3600)
    l1 = b.sleep()
    r1 = json.loads(json.dumps([b.last_block_recog_record, b.last_retire_record]))
    ck.to(T0 + DAY)
    infos = [b.hear(TELL[0])[1], b.hear(NEW)[1]]
    ck.to(T0 + DAY + 14 * 3600)
    l2 = b.sleep()
    r2 = json.loads(json.dumps([b.last_block_recog_record, b.last_retire_record]))
    b.save()
    rng = torch.get_rng_state()
    eps = [(e.blocks, e.cues) for e in b.hippocampus.episodes]
    b.release()
    sd = torch.load(os.path.join(home, "cortex_adapters.pt"), weights_only=False)
    files = {f: open(os.path.join(home, f), "rb").read() for f in ("meta.json", "episodes.json")}
    return l1, l2, r1, r2, json.loads(json.dumps(infos, default=str)), sd, files, rng, eps


def test_off_uge_cr_life_identical_to_ref(tmp_path, cortex01):
    """block_gate None: losses, records, infos, adapters, meta.json and episodes.json byte-identical to the last commit
    without RFG, and nothing of RFG is written."""
    ref = _ref_module("brain/brain.py", "brain")
    a = _uge_two_nights(ref, str(tmp_path / "ref"), cortex01)
    b = _uge_two_nights(BRAIN, str(tmp_path / "new"), cortex01)
    c = _uge_two_nights(BRAIN, str(tmp_path / "none"), cortex01, block_gate=None)
    for x in (b, c):
        assert a[0] == x[0] and a[1] == x[1] and a[2] == x[2] and a[3] == x[3] and a[4] == x[4]
        assert a[5]["blocks"] == x[5]["blocks"] and list(a[5]["adapters"]) == list(x[5]["adapters"])
        assert all(torch.equal(a[5]["adapters"][k], x[5]["adapters"][k]) for k in a[5]["adapters"])
        assert a[6] == x[6]
        assert torch.equal(a[7], x[7])
    for k in (b"block_gate", b"rfg", b'"cues"', b'"blocks"'):
        assert k not in b[6]["meta.json"] and k not in b[6]["episodes.json"]
    assert all(bl == [] and cu == [] for bl, cu in b[8])   # no index, no cue record in memory either
    assert "rfg_freeze" not in json.dumps(b[3]) and "rfg_cue" not in json.dumps(b[4])
    assert any(i.get("recalled") for i in b[4])   # the day-2 re-telling did fetch (the cue path was reachable)


# ---------------------------------------------------------------- (a) index and (b) self-scale at the freeze
def test_index_from_replay_list_never_permanent(tmp_path, cortex01, monkeypatch):
    b, ck, _ = _life(tmp_path, cortex01, steps=3)
    eps = b.hippocampus.episodes
    told = [_idx(b, t)[0] for t in TELL]   # the day-1 episodes
    fr = b.last_block_recog_record["rfg_freeze"]
    assert fr["k"] == 0 and fr["indexed"] == sorted(told) and fr["n_eps"] == 3 and not fr["void_any"]
    assert all(eps[i].blocks == [0] for i in told)
    assert all(e.blocks == [] for e in eps if e.permanent)
    ent = b.meta["block_gate_m"]["0"]
    assert ent["n"] == 3 and ent["label"] == "night1" and ent["m"] == pytest.approx(sorted(fr["ell"])[1], abs=1e-4)
    assert fr["recognisable"] == (ent["m"] >= BRAIN.RECOG_THETA)
    # night 2: everything unused retires (theta -1e6), so the night's replay list is the day-2 episodes only
    monkeypatch.setattr(BRAIN, "RECOG_THETA", -1e6)
    seen = {}
    real = b._rfg_freeze

    def spy(plastic, k, night_eps):
        seen["night"] = [e.text for e in night_eps]
        return real(plastic, k, night_eps)
    monkeypatch.setattr(b, "_rfg_freeze", spy)
    ck.to(T0 + DAY + 14 * 3600)
    b.sleep()
    fr2 = b.last_block_recog_record["rfg_freeze"]
    day2 = [i for i, e in enumerate(eps) if not e.permanent and e.text in {s for s in seen["night"]}]
    assert fr2["k"] == 1 and fr2["indexed"] == day2 and not fr2["void_any"]
    assert all(1 in eps[i].blocks for i in day2)
    assert all(1 not in eps[i].blocks for i in range(len(eps)) if i not in day2)
    retired = b.last_retire_record["retired"]
    assert retired and all(eps[i].blocks == [0] for i in retired)   # retired: not in night 2's list, not indexed to 1
    assert all(e.blocks == [] for e in eps if e.permanent)
    assert set(b.meta["block_gate_m"]) == {"0", "1"}
    b.release()


def test_ell_shares_one_zero_pass_and_restores_gains(tmp_path, cortex01):
    b, ck, _ = _life(tmp_path, cortex01, steps=3)
    p = b.cortex.plastic
    with torch.no_grad():
        for g in p.blocks[0].gains():
            g.fill_(0.3)
    p.hold_block(0)
    calls = []
    real = b._token_lps

    def spy(plastic, texts):
        calls.append(plastic.enabled)
        return real(plastic, texts)
    b._token_lps = spy
    texts = [f"User: {t}\n\n" for t in TELL]
    out = b._rfg_ell(p, [0], texts)
    assert sum(calls) == 2   # one all-blocks-0 pass + one alone pass (base reads have plastic disabled)
    assert p.blocks[0].held and bool((_gains(p) == 0).all())   # held state and gains restored
    fr = b.last_block_recog_record["rfg_freeze"]
    assert [round(x, 4) for x in out[0]] == fr["ell"]   # the alone read ignores the block's current gain / hold
    b.release()


# ---------------------------------------------------------------- (c) cue record
def test_cue_recorded_on_fetch_not_under_freeze_use_cleared_after_onset(tmp_path, cortex01):
    b, ck, infos = _life(tmp_path, cortex01, steps=3)
    eps = b.hippocampus.episodes
    i0 = _idx(b, TELL[0])[0]
    assert infos[0]["recalled"] == f"User: {TELL[0]}" and infos[0]["rfg_cue"] == i0
    assert eps[i0].cues == [f"User: {TELL[0]}"]
    assert "rfg_cue" not in infos[1] and sum(len(e.cues) for e in eps) == 1
    # a frozen probe read (FREEZE_USE) records nothing
    b.hippocampus.FREEZE_USE = True
    r, info = b.hear(TELL[1])
    assert info.get("recalled") == f"User: {TELL[1]}" and "rfg_cue" not in info
    assert eps[_idx(b, TELL[1])[0]].cues == []
    b.hippocampus.FREEZE_USE = False
    # a permanent episode is never recorded: force a fetch of one
    j = next(i for i, e in enumerate(eps) if e.permanent)
    h = b.hippocampus

    def forced(cortex, base, cue, speaker="User", question=True, exclude=()):
        s = torch.zeros(len(h.episodes))
        s[j] = 0.9
        return h._compete(s, question, clock.now())
    h.recall = forced
    r, info = b.hear("What's your name?")
    assert info["recalled"] == eps[j].text and "rfg_cue" not in info and eps[j].cues == []
    del h.recall
    ck.to(T0 + DAY + 14 * 3600)
    b.sleep()
    rec = b.last_block_recog_record
    assert rec["gate"] == "rf" and rec["n_cues_cleared"] == 1 and not rec["void"]["permanent_cued"]
    assert all(e.cues == [] for e in eps)   # cleared after the onset step
    b.release()


# ---------------------------------------------------------------- (d) onset expression
def test_block_with_no_pairs_decays(tmp_path, cortex01, monkeypatch):
    b, ck, _ = _life(tmp_path, cortex01)
    p = b.cortex.plastic
    monkeypatch.setattr(BRAIN, "RECOG_THETA", -1e6)   # m_0 passes the guard: the decision is the pairs'
    monkeypatch.setattr(BRAIN, "RFG_RHO_STAR", -1e6)  # any scored pair would raise
    for e in b.hippocampus.episodes:
        e.cues.clear()   # the re-telling's cue is gone: no pairs (NEW was used but is not indexed)
    last = b.meta["last_sleep"]
    rng = torch.get_rng_state()
    r = b._express_blocks(p, b._night_episodes(), last + DAY)
    assert torch.equal(rng, torch.get_rng_state())
    blk = r["blocks"][0]
    assert r["gate"] == "rf" and r["pairs"] == [] and blk["reason"] == "no_pairs" and blk["branch"] == "decay"
    assert not blk["fetch_only_raise"] and r["decisions"]["rfg"] == [] and not r["void_any"]
    assert bool((_gains(p) == 0.5).all()) and not p.blocks[0].trainable
    r = b._express_blocks(p, b._night_episodes(), last + 2.5 * DAY)
    assert torch.allclose(_gains(p), torch.full_like(_gains(p), 0.5 * 0.5 ** 2.5), rtol=1e-6)
    b.release()


def test_recognised_pair_raises_to_one_and_below_rho_decays(tmp_path, cortex01, monkeypatch):
    b, ck, _ = _life(tmp_path, cortex01)
    p = b.cortex.plastic
    eps = b.hippocampus.episodes
    i0 = _idx(b, TELL[0])[0]
    m = b.meta["block_gate_m"]["0"]["m"]
    monkeypatch.setattr(BRAIN, "RECOG_THETA", min(1.0, m - 1.0))   # the guard passes on this tiny life
    ell = b._rfg_ell(p, [0], [f"User: {TELL[0]}\n\n"])[0][0]
    rho = ell / m
    last = b.meta["last_sleep"]
    cues = list(eps[i0].cues)
    assert cues == [f"User: {TELL[0]}"] and eps[i0].last_used > last

    def onset(star, g0):
        p.fix_block(0, g0)
        eps[i0].cues[:] = cues
        monkeypatch.setattr(BRAIN, "RFG_RHO_STAR", star)
        return b._express_blocks(p, b._night_episodes(), last + DAY)
    calls = []
    real = b._token_lps

    def spy(plastic, texts):
        calls.append(plastic.enabled)
        return real(plastic, texts)
    b._token_lps = spy
    r = onset(rho - 1e-3, 0.25)
    assert sum(calls) == 2   # one all-blocks-0 pass per cue (shared) + one alone pass per (cue, block)
    del b._token_lps
    blk = r["blocks"][0]
    assert r["pairs"] == [{"cue": cues[0], "ep": i0, "k": 0, "rho": round(rho, 4)}]
    assert blk["reason"] == "recognised" and blk["branch"] == "raise" and blk["released"]
    assert bool((_gains(p) == 1).all()) and p.blocks[0].trainable   # binary raise to 1 (no kappa), released
    assert r["decisions"] == {"rfg": [0], "fetch_only": [0], "rho_only": [0]} and not r["void_any"]
    assert all(e.cues == [] for e in eps)
    r = onset(rho - 1e-3, 1.0)   # at full gain: raised to nothing, not released
    assert r["blocks"][0]["branch"] == "raise" and not r["blocks"][0]["released"] and not p.blocks[0].trainable
    r = onset(rho + 1e-3, 0.25)   # the pair is below the bar: decay; fetch alone would have raised
    blk = r["blocks"][0]
    assert blk["reason"] == "below_rho" and blk["branch"] == "decay" and blk["fetch_only_raise"]
    assert not blk["rho_only_raise"] and r["decisions"]["rfg"] == []
    assert torch.allclose(_gains(p), torch.full_like(_gains(p), 0.125)) and not p.blocks[0].trainable
    b._decay_raise = False   # the T arm's control: recognised, released at its own gain (no jump)
    r = onset(rho - 1e-3, 0.25)
    assert r["blocks"][0]["branch"] == "raise" and r["blocks"][0]["released"] and bool((_gains(p) == 0.25).all())
    b.release()


def test_unrecognisable_block_only_decays(tmp_path, cortex01, monkeypatch):
    b, ck, _ = _life(tmp_path, cortex01)
    p = b.cortex.plastic
    m = b.meta["block_gate_m"]["0"]["m"]
    monkeypatch.setattr(BRAIN, "RECOG_THETA", m + 1.0)   # m_0 < theta: unrecognisable
    monkeypatch.setattr(BRAIN, "RFG_RHO_STAR", -1e6)
    calls = []
    real = b._token_lps

    def spy(plastic, texts):
        calls.append(plastic.enabled)
        return real(plastic, texts)
    b._token_lps = spy
    r = b._express_blocks(p, b._night_episodes(), b.meta["last_sleep"] + DAY)
    assert sum(calls) == 0   # nothing scored
    blk = r["blocks"][0]
    assert blk["reason"] == "unrecognisable" and not blk["recognisable"] and blk["n_pairs"] == 1
    assert blk["branch"] == "decay" and not blk["fetch_only_raise"] and not blk["rho_only_raise"]
    assert r["pairs"][0]["rho"] is None and bool((_gains(p) == 0.5).all())
    b.release()


def test_void_flags(tmp_path, cortex01):
    b, ck, _ = _life(tmp_path, cortex01, steps=3)
    p = b.cortex.plastic
    eps = b.hippocampus.episodes
    perm = next(i for i, e in enumerate(eps) if e.permanent)
    eps[perm].blocks.append(0)
    eps[perm].cues.append("User: x")
    del b.meta["block_gate_m"]["0"]
    r = b._express_blocks(p, b._night_episodes(), b.meta["last_sleep"] + DAY)
    v = r["void"]
    assert r["void_any"] and v["permanent_indexed"] == [perm] and v["permanent_cued"] == [perm]
    assert v["missing_m"] == [0] and v["index_not_in_replay"] == [0] and r["blocks"][0]["reason"] == "missing_m"
    b.release()


def test_void_index_exact_not_only_count_and_gains_off_record(tmp_path, cortex01):
    """Review fix (ccd818f02): an index entry moved to another episode keeps the count; the onset check compares the
    exact indexed episodes stored with m_k. The gains-off record still carries a decisions key."""
    b, ck, _ = _life(tmp_path, cortex01, steps=3)
    p = b.cortex.plastic
    eps = b.hippocampus.episodes
    assert b.meta["block_gate_m"]["0"]["eps"] == sorted(_idx(b, t)[0] for t in TELL)
    src, dst = _idx(b, TELL[1])[0], _idx(b, NEW)[0]
    eps[src].blocks.remove(0)
    eps[dst].blocks.append(0)   # same count (3), another episode
    b._decay_gains = False
    r = b._express_blocks(p, b._night_episodes(), b.meta["last_sleep"] + DAY)
    assert r["void_any"] and r["void"]["index_not_in_replay"] == [0] and r["decisions"] is None
    eps[dst].blocks.remove(0)
    eps[src].blocks.append(0)
    r = b._express_blocks(p, b._night_episodes(), b.meta["last_sleep"] + DAY)
    assert not r["void_any"]
    b.release()


def test_block_removal_plain_is_void_rfg_remove_block_renumbers(tmp_path, cortex01, monkeypatch):
    """Review fix (ccd818f02): m_k and the index are keyed by block position. A block whose stored label is not the
    block at k (FR-style relabel, or a plain remove_block shift) is a VOID and only decays; rfg_remove_block (X arm)
    renumbers the index and m_k so the onset is clean."""
    b, ck, _ = _life(tmp_path, cortex01, steps=3)
    p = b.cortex.plastic
    eps = b.hippocampus.episodes
    ck.to(T0 + DAY + 14 * 3600)
    b.sleep()   # block 1 (night2)
    assert [bl.label for bl in p.blocks] == ["night1", "night2"]
    tab = b.meta["block_gate_m"]
    one = dict(tab["1"])
    on1 = [i for i, e in enumerate(eps) if 1 in e.blocks]
    assert on1 and one["eps"] == on1
    # a relabelled block at slot 0: VOID, never raised (m_0 would pass the guard and the pairs exist)
    monkeypatch.setattr(BRAIN, "RECOG_THETA", -1e6)
    i0 = _idx(b, TELL[0])[0]
    eps[i0].cues.append(f"User: {TELL[0]}")
    eps[i0].last_used = b.meta["last_sleep"] + 1.0
    p.blocks[0].label = "donor"
    r = b._express_blocks(p, b._night_episodes(), b.meta["last_sleep"] + DAY)
    blk = r["blocks"][0]
    assert r["void"]["m_label_mismatch"] == [0] and r["void_any"]
    assert blk["reason"] == "m_label_mismatch" and blk["branch"] == "decay" and not blk["fetch_only_raise"]
    assert 0 not in r["decisions"]["rfg"]
    p.blocks[0].label = "night1"
    # the X arm through rfg_remove_block: block 0 leaves, block 1 becomes 0 with its own m, label and episodes
    b.rfg_remove_block(0)
    assert [bl.label for bl in p.blocks] == ["night2"]
    assert b.meta["block_gate_m"] == {"0": one}
    assert [i for i, e in enumerate(eps) if e.blocks] == on1 and all(e.blocks == [0] for e in eps if e.blocks)
    b._decay_gains = False
    r = b._express_blocks(p, b._night_episodes(), b.meta["last_sleep"] + DAY)
    assert not r["void_any"], r["void"]
    # a plain remove_block (no renumbering): stray index entries and an orphaned m_k, flagged
    p.remove_block(0)
    r = b._express_blocks(p, b._night_episodes(), b.meta["last_sleep"] + DAY)
    assert r["void"]["m_orphan"] == ["0"] and r["void"]["index_not_in_replay"] == [0] and r["void_any"]
    b.release()


def test_live_inquiry_leaves_no_cue(tmp_path, cortex01):
    """Review nit (ccd818f02): the inquiry lesson's own recall leaves no cue under the switch."""
    b, ck, _ = _life(tmp_path, cortex01, steps=3)
    eps = b.hippocampus.episodes
    want = [list(e.cues) for e in eps]
    seen = {}
    real = b._record_cue

    def spy(ep, text, info):
        real(ep, text, info)
        seen["cue"] = info.get("rfg_cue")
    b._record_cue = spy
    b.live_inquiry(TELL[1], "What does that mean?")
    assert seen.get("cue") == _idx(b, TELL[1])[0]   # the lesson did fetch a stored episode (a cue was written)
    assert [list(e.cues) for e in eps] == want
    b.release()


# ---------------------------------------------------------------- persistence and refusals
def test_persistence_round_trip(tmp_path, cortex01):
    b, ck, _ = _life(tmp_path, cortex01, steps=3)
    home = str(tmp_path / "h")
    want = [(e.text, list(e.blocks), list(e.cues)) for e in b.hippocampus.episodes]
    m = json.loads(json.dumps(b.meta["block_gate_m"]))
    assert any(bl for _, bl, _ in want) and any(cu for _, _, cu in want)
    b.save()
    b.release()
    meta = json.load(open(os.path.join(home, "meta.json")))
    assert meta["block_gate"] == "rf" and meta["block_gate_m"] == m
    rows = json.load(open(os.path.join(home, "episodes.json")))
    assert [(r["text"], r["blocks"], r["cues"]) for r in rows] == want
    for kw in (GATE, {}):   # opened with the switch, or with nothing (adopted from meta.json)
        b2 = _brain(home, cortex01, **kw)
        assert b2.block_gate == "rf" and b2.block_decay == "use"
        assert [(e.text, e.blocks, e.cues) for e in b2.hippocampus.episodes] == want
        assert b2.meta["block_gate_m"] == m
        b2.release()


def test_resume_refusal(tmp_path, cortex01):
    off, ck, _ = _life(tmp_path, cortex01, steps=3, name="off", **DECAY)
    off.save()
    off.release()
    home = str(tmp_path / "off")
    meta = json.load(open(os.path.join(home, "meta.json")))
    assert "block_gate" not in meta and "block_gate_m" not in meta
    with pytest.raises(ValueError, match="without block_gate"):
        _brain(home, cortex01, **GATE)   # a home that slept without it refuses it
    b = _brain(home, cortex01, **DECAY)   # the same condition opens
    assert b.block_gate is None
    b.release()


# ---------------------------------------------------------------- the FR arm: Brain.rfg_replace_block
def test_rfg_replace_block_keeps_index_brings_own_m(tmp_path, cortex01):
    """FR under RFG (design section 5): the donor block takes slot 0 (norm-matched), keeps slot 0's index (episodes and the
    m entry's n / eps), gets the label, and its m is the median ell over the donor's OWN night texts read with the block as
    installed; the onset sees no label VOID. Without the switch it refuses."""
    donor, _, _ = _life(tmp_path, cortex01, steps=3, name="donor")
    dp = donor.cortex.plastic
    dfac = dp.block_factors(0)
    dent = dict(donor.meta["block_gate_m"]["0"])
    own = [f"{donor.hippocampus.episodes[i].text}\n\n" for i in dent["eps"]]
    donor.release()
    b, ck, _ = _life(tmp_path, cortex01, steps=3, name="trunk")
    p = b.cortex.plastic
    eps = b.hippocampus.episodes
    idx0 = [list(e.blocks) for e in eps]
    ent0 = dict(b.meta["block_gate_m"]["0"])
    g0 = _gains(p).clone()
    before = [float((p.blocks[0].factor(f"A_{x}", s) @ p.blocks[0].factor(f"B_{x}", s)).norm())
              for s in p.blocks[0].layers for x in ("k", "v")]
    r = b.rfg_replace_block(0, dfac, own, "donor")
    after = [float((p.blocks[0].factor(f"A_{x}", s) @ p.blocks[0].factor(f"B_{x}", s)).norm())
             for s in p.blocks[0].layers for x in ("k", "v")]
    assert after == pytest.approx(before, rel=1e-4)   # norm-matched per layer and path
    assert p.blocks[0].label == "donor" and torch.equal(_gains(p), g0)
    assert [list(e.blocks) for e in eps] == idx0   # slot 0's index is inherited
    ent = b.meta["block_gate_m"]["0"]
    assert ent["n"] == ent0["n"] and ent["eps"] == ent0["eps"] and ent["label"] == "donor" and ent["own_n"] == len(own)
    want = b._rfg_ell(p, [0], own)[0]
    assert ent["m"] == pytest.approx(sorted(want)[len(want) // 2], abs=1e-6) and r["m"] == ent["m"]
    assert r["replaced_label"] == "night1" and r["replaced_m"] == ent0["m"]
    b._decay_gains = False
    rec = b._express_blocks(p, b._night_episodes(), b.meta["last_sleep"] + DAY)
    assert not rec["void_any"], rec["void"]
    p.blocks[0].label = "x"   # a slot whose m entry is not its block's: refused
    with pytest.raises(ValueError, match="own block"):
        b.rfg_replace_block(0, dfac, own, "donor")
    b.release()
    off, _, _ = _life(tmp_path, cortex01, steps=3, name="off", **DECAY)
    with pytest.raises(ValueError, match="block_gate"):
        off.rfg_replace_block(0, dfac, own, "donor")
    off.release()


# ---------------------------------------------------------------- the Step-0 runner under --gate rf (exploration)
RUNNER_REF = "6db6099ba"   # the runner before --gate rf (pinned)


def _ref_runner():
    try:
        src = subprocess.run(["git", "-C", ROOT, "show", f"{RUNNER_REF}:brain/experiments/decay_blocks_step0.py"],
                             capture_output=True, text=True, check=True).stdout
    except Exception:
        pytest.skip(f"{RUNNER_REF} not available")
    tmp = tempfile.mkdtemp(prefix="ref_runner_")
    path = os.path.join(tmp, "_ref_decay_blocks_step0.py")
    with open(path, "w") as fh:
        fh.write(src)
    spec = importlib.util.spec_from_file_location("brain.experiments._ref_decay_blocks_step0", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_runner_registered_path_unchanged_without_gate(monkeypatch):
    """Without --gate the registered UGE-CR path is the one at 6db6099ba: plans, transcripts, heads, composition,
    ledgers, switches, flags, file lists, lines, the code stamp; and (when a smoke dir is present) the whole reader."""
    from brain.experiments import decay_blocks_step0 as D
    from brain.experiments import silent_step0 as S
    R = _ref_runner()
    assert not D.GATE
    bank = S._bank()
    for seed in (11, 12, 13, 14):
        plan = D.make_plan(seed)
        assert plan == R.make_plan(seed)
        split = {"A1": plan["Ap"][:8], "A2": plan["Ap"][8:]}
        for line, ns in (("full", (1, 2, 3, 4)), ("h0", (1, 2, 3, 4)), ("nu", (4,)), ("donor", (1,)), ("A", (5,)),
                         ("E", (5,))):
            for n in ns:
                assert D.day_turns(plan, seed, line, n, bank, split) == R.day_turns(plan, seed, line, n, bank, split)
        assert D.heads_of(plan, bank, split) == R.heads_of(plan, bank, split)
        for arm in R.ARMS + ("full", "h0", "nu", "donor"):
            assert D.ledger(plan, split, arm, bank) == R.ledger(plan, split, arm, bank)
    for name in ("SEEDS", "SEED_POOL", "SIZES", "ARMS", "A_ARMS", "E_ARMS", "DOSE_ARMS", "LINES", "SET_NAMES",
                 "TRUNK_SETS", "DECAY"):
        assert getattr(D, name) == getattr(R, name), name
    for line in R.LINE_KW:
        assert D._line_kw(line) == R.LINE_KW[line] and D.LINE_FLAGS.get(line) == R.LINE_FLAGS.get(line), line
    assert all(D.LINEAGE[line] == R.LINEAGE[line] for line in R.LINEAGE)
    assert D.trunk_files(11) == R.trunk_files(11) and D.arm_files() == R.arm_files() and D._arms() == R.ARMS
    monkeypatch.setattr(R, "__file__", D.__file__)   # the stamp reads the checkout from the module's own path
    assert D._code_stamp() == R._code_stamp()
    assert D.composition([], {}) == R.composition([], {})
    smoke = os.path.join(ROOT, "_scratch", "decay0full", "smoke3")
    if os.path.isdir(smoke):   # the whole reader (VOID checks, every line, the verdict) on a registered smoke dir
        for mod in (D, R):
            monkeypatch.setattr(mod, "SMOKE", {"on": True})
        assert json.dumps(D.read(smoke), default=str) == json.dumps(R.read(smoke), default=str)


def test_file_tree_equals_git_tree_on_an_archive(tmp_path):
    """The AWS code stamp: on a `git archive HEAD` copy (no .git) _file_tree gives the registered git code_tree."""
    from brain.experiments import decay_blocks_step0 as D
    try:
        ls = subprocess.run(["git", "-C", ROOT, "ls-tree", "-r", "HEAD", "--", "brain"], capture_output=True, text=True,
                            check=True).stdout
    except Exception:
        pytest.skip("git not available")
    py = sorted(x for x in ls.splitlines() if x.endswith(".py"))
    want = __import__("hashlib").sha256("\n".join(py).encode()).hexdigest()[:16]
    files = [x.split("\t", 1)[1] for x in py]
    tar = subprocess.run(["git", "-C", ROOT, "archive", "HEAD", "--", *files], capture_output=True, check=True).stdout
    subprocess.run(["tar", "-x", "-C", str(tmp_path)], input=tar, check=True)
    assert D._file_tree(str(tmp_path)) == want


def test_runner_rf_pieces(monkeypatch):
    """--gate rf: the L / P transcripts (lures / paraphrases of A1 from the hashed cue file, D once, the fixed greeting,
    the registered shuffle), their heads, the binary target, the branch-state expectation and the verdict order."""
    from brain.experiments import decay_blocks_step0 as D
    from brain.experiments import silent_step0 as S
    monkeypatch.setattr(D, "GATE", {"on": "rf"})
    bank = S._bank()
    plan = D.make_plan(13)
    split = {"A1": plan["Ap"][:8], "A2": plan["Ap"][8:]}
    cues = D._cues()
    for sc, key, kind in (("L", "lure_f", "lure"), ("P", "para", "para")):
        t = D.day5_turns_rf(plan, 13, sc, bank, split)
        assert t[0] == {"kind": "greet", "item": None, "text": D.DAY5_GREETING}
        assert sorted((x["item"], x["text"]) for x in t if x["kind"] == kind) == sorted(
            (i, cues[i][key]) for i in split["A1"])
        assert sorted(x["item"] for x in t if x["kind"] == "tell") == sorted(plan["D"]) and len(t) == 1 + 8 + 8
        assert all(x["text"] not in {bank.ALL[i].telling for i in split["A1"]} for x in t[1:])
    assert D.day5_turns_rf(plan, 13, "A", bank, split) == D.day_turns(plan, 13, "A", 5, bank, split)
    h = D.heads_of(plan, bank, split)
    assert h[f"User: {cues[split['A1'][0]]['lure_f']}"] == ("lure", split["A1"][0])
    assert set(D.composition([], h)) == set(D.RF_SET_NAMES)

    def night(reason, label="night1", gate="rf"):
        return {"block_recog": {"gate": gate, "blocks": [{"k": 0, "label": label, "reason": reason}]}}
    assert D._target(night("recognised"), "night1") == 1.0 and D._target(night("below_rho"), "night1") == 0.0
    assert D._target(night("no_pairs"), "donor") is None
    pre = {"index": {"5": [0, 1], "6": [0], "9": [2]}, "cues": {}, "m": {"0": {"m": 4, "label": "night1"},
                                                                       "1": {"m": 5, "label": "night2"},
                                                                       "2": {"m": 6, "label": "night3"}}}
    x = D._rf_branch_post("X", pre, {})
    assert x["index"] == {"5": [0], "9": [1]} and x["m"] == {"0": pre["m"]["1"], "1": pre["m"]["2"]}
    assert D._rf_branch_post("R", pre, {}) == pre

    def seed(v, f1=True, f2=True, k6=False, k8=False, ks=False, s=True):
        t = {"stop": {"F1": f1, "F2": f2, "F3": True}, "go": {"F4": False}, "kill": {"KF": False, "K7": False}}
        d5 = {"go": {k: s for k in ("S1", "S2", "S3", "S4", "S5")}, "kill": {"K6": k6, "K8": k8, "KS_seed": ks},
              "T1": False}
        o = {"trunk": t, "day5": d5}
        o["verdict"] = v or D._rf_verdict_one(o)
        return o
    assert D.rf_verdict({13: seed(None), 14: seed(None)})[0] == "GO"
    assert D.rf_verdict({13: seed(None), 14: seed(None, k8=True)})[0] == "KILL"
    assert D.rf_verdict({13: seed(None, f2=False), 14: seed(None, k8=True)})[0] == "STOP"
    assert D.rf_verdict({13: seed("VOID"), 14: seed(None)})[0] == "OTHERWISE"   # one seed left: no GO
    assert D.rf_verdict({13: seed(None), 14: seed(None, s=False)})[0] == "OTHERWISE"


def test_runner_rf_use_is_k6_k7_input_not_void(monkeypatch):
    """--gate rf (review 12-10): block 1's index is night 1's replay list, so a block-1 pair needs a used A′/B′ episode.
    Under RFG that use is a cue-recorded fetch, the K7 / K6 / K8 input: reported, never VOID (registered: VOID)."""
    from brain.experiments import decay_blocks_step0 as D
    smoke = os.path.join(ROOT, "_scratch", "rfg_explore", "smoke")
    if not os.path.exists(os.path.join(smoke, "branch5_all_13_5.json")):
        pytest.skip("no RF smoke dir (_scratch/rfg_explore/smoke)")
    monkeypatch.setattr(D, "GATE", {"on": "rf"})
    monkeypatch.setattr(D, "SMOKE", {"on": True})
    problems: list = []
    files = D.load_files(smoke, 13, D.trunk_files(13) + D.rf_arm_files(), problems)
    assert not problems
    files = __import__("copy").deepcopy(files)
    files[("night", "full", 3)]["used_onset"]["Ap"] = 2
    tl = D.trunk_lines(files, 13)
    assert not any("use artefact" in v for v in tl["void"]) and tl["values"]["ap_bp_used_n2_4"][3] == 2
    nr = files[("night", "NR", 5)]
    nr["used_onset"]["A1"] = 1
    for b in nr["block_recog"]["blocks"]:
        if b["label"] == "night1":
            b["reason"] = "recognised"
    d5 = D.day5_lines_rf(files, 13)
    assert d5["kill"]["K6"] and d5["values"]["a_used_n5"]["NR"] == 1 and "block1_pairs" in d5["values"]
    monkeypatch.setattr(D, "GATE", {})   # the registered path keeps its use-artefact VOID
    assert any("use artefact" in v for v in D.trunk_lines(files, 13)["void"])
