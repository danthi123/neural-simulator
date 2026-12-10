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
