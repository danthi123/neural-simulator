# Capability: Lifelong learning
# Record: brain/research/2026-12-17-update-wall-research-round.md (r1_math2 co-reference chains, 12-23 EXPLORE round)
# Expected-fail: none (mechanics only: OFF byte-identity, the detector on a controlled cortex, the chain rule, persistence)
"""Brain(corefer_supersede) (r1_math2, declared scaffold, default None).

OFF (absent / None): replies, info, episodes, saved home, state and RNG equal the previous commit's (stub + tiny plastic
cortex, with and without the default-stack parts). Detector: on a controlled cortex whose layer-0 increments and surprise
are set per token, a surprising token owned by exactly one stored episode links; one owned by two, a low-surprise unique
one, and any token against a permanent / silent / self episode do not. Chain: an argmax superseded by a member of rule
D's near set resolves to the head; with no edge in G the choice is rule D's exactly (P2). ON engages: the telling store
silences/demotes/boosts, the recall record carries "chain", the marks persist across save/reopen, and a silent episode
is out of the night's replay list.
"""
import json
import os

import pytest
import torch

import brain.brain as bb
import brain.hippocampus as H
import brain.recall_choice as RC
from brain import clock
from brain.brain import Brain
from brain.cortex import Cortex
from brain.hippocampus import Episode, Hippocampus, corefer_links
from brain.tests import test_recall_sup as TS
from brain.tests.test_brain_key_switch import KW, StubCortex

PREV = "122eacd56"   # the commit before corefer_supersede (pinned: OFF stays a comparison with old code)


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    TS.life.use_split("dev")
    monkeypatch.setattr(RC, "LAYER", TS.LAYER)
    yield
    TS.life.use_split("dev")
    clock.set(None)


# ---------------------------------------------------------------- OFF: byte-identical to PREV
@pytest.mark.parametrize("kw,new_kw", [
    ({}, {}), ({}, {"corefer_supersede": None}), ({"recall_choice": None}, {"recall_choice": None}),
    (TS.STACK, TS.STACK), (TS.STACK, {**TS.STACK, "corefer_supersede": None})])
def test_off_byte_identical_to_prev(tmp_path, monkeypatch, kw, new_kw):
    TS.PREV = PREV
    ref = TS._ref_module("brain/brain.py", "brain")
    ref_rc = TS._ref_module("brain/recall_choice.py", "recall_choice")
    r_ref = TS._live(ref, ref_rc, str(tmp_path / "ref"), monkeypatch, **kw)
    r_new = TS._live(bb, RC, str(tmp_path / "new"), monkeypatch, **new_kw)
    assert r_ref[0] == r_new[0]                                    # replies, info, chooser records (no "chain" key)
    assert all("corefer" not in i for _, i in r_new[0])
    assert r_ref[1] == r_new[1]
    assert r_ref[2] == r_new[2]                                    # every file of the saved home, byte for byte
    assert all(torch.equal(a, b) for a, b in zip(r_ref[3], r_new[3]))
    assert torch.equal(r_ref[4], r_new[4])


# ---------------------------------------------------------------- the detector on a controlled cortex
V, NT = 24, 16   # vocabulary, one head of NT x NT
FRAME = (1, 2, 3, 5)   # low-surprise (predicted) tokens; 5 is frame-like but owned by one episode only


class _P:
    def encode(self, text):
        return [int(w) for w in text.replace(":", " ").split() if w.isdigit()]

    def decode(self, ids):
        return " ".join(str(i) for i in ids)


class Ctl(Cortex):
    """One layer; token i's layer-0 increment is M[i]; the next-token distribution puts mass on FRAME tokens, so any
    other token is surprising (nll large), frame tokens are not."""
    n_layers = 1

    def __init__(self):
        self.pipe = _P()
        h = torch.ones(1, 1)
        while h.shape[0] < NT * NT:   # Sylvester Hadamard: orthogonal +-1 rows, exact in fp16 (unrelated tokens cos 0)
            h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
        self.M = (h[1:V + 1] / 16.0).reshape(V, 1, NT, NT)

    def forward(self, tokens, state):
        st = [s.clone() for s in state]
        for t in tokens:
            st[1] = st[1] + self.M[t]
        logits = torch.zeros(V)
        logits[list(FRAME)] = 6.0
        return logits, st


BASE = [torch.zeros(1), torch.zeros(1, NT, NT), torch.zeros(1)]


def _ep(cx, toks, **kw):
    d = sum(cx.M[t] for t in toks)
    return Episode(text=" ".join(map(str, toks)), delta=[None, d.half(), None], key=d.flatten().float(), **kw)


def _store(cx, extra=()):
    eps = [_ep(cx, [1, 2, 10, 3]), _ep(cx, [1, 2, 11, 3]), _ep(cx, [1, 2, 12, 3]), _ep(cx, [5, 2, 13, 3]),
           _ep(cx, [1, 2, 16, 3]), _ep(cx, [1, 2, 17, 3]), _ep(cx, [1, 2, 18, 3]), _ep(cx, [1, 2, 19, 3]), *extra]
    return eps


def test_detector_links_a_unique_surprising_token():
    cx = Ctl()
    links, rec = corefer_links(cx, BASE, "0 1 2 10 14 3", _store(cx), 2.0, 0.7)
    assert [l["idx"] for l in links] == [0] and links[0]["token"] == "10"      # '10' is owned by episode 0 only
    assert links[0]["z"] >= 2.0 and rec["n_cand"] == 8


def test_detector_no_link_for_shared_lowsurprise_or_unowned_tokens():
    cx = Ctl()
    eps = _store(cx)
    # a token owned by two episodes (10 in two stored episodes): the runner-up also clears z0 -> no link
    two = [_ep(cx, [1, 2, 10, 3]), _ep(cx, [1, 2, 10, 3]), _ep(cx, [1, 2, 12, 3]), _ep(cx, [1, 2, 13, 3])]
    assert corefer_links(cx, BASE, "0 1 2 10 14 3", two, 2.0, 0.7)[0] == []
    # frame-only telling (every token low-surprise or owned by all): no link
    assert corefer_links(cx, BASE, "0 1 2 3", eps, 2.0, 0.7)[0] == []
    # a unique but LOW-surprise token (5 is a frame token owned by episode 3 only), the telling's content is 14, 15
    links, rec = corefer_links(cx, BASE, "0 5 14 15", eps, 2.0, 0.7)
    assert links == []
    assert all(c["tok"] != "5" for c in rec["cands"])                            # token 5 never counts as content
    # a token nobody wrote: no link
    assert corefer_links(cx, BASE, "0 1 2 20 14 3", eps, 2.0, 0.7)[0] == []


def test_detector_skips_permanent_silent_self_and_small_stores():
    cx = Ctl()
    eps = _store(cx)
    eps[0].permanent = True
    assert corefer_links(cx, BASE, "0 1 2 10 14 3", eps, 2.0, 0.7)[0] == []     # its owner is not a candidate
    eps[0].permanent, eps[0].silent = False, True
    assert corefer_links(cx, BASE, "0 1 2 10 14 3", eps, 2.0, 0.7)[0] == []
    eps[0].silent, eps[0].source = False, "self"
    assert corefer_links(cx, BASE, "0 1 2 10 14 3", eps, 2.0, 0.7)[0] == []
    assert corefer_links(cx, BASE, "0 1 2 10 14 3", _store(cx)[:2], 2.0, 0.7)[0] == []   # < 3 candidates


def test_store_applies_silent_demote_boost_and_records():
    cx = Ctl()
    h = Hippocampus()
    h.episodes = _store(cx)
    ep = h.store(cx, BASE, "1 2 10 14 3\n\nAssistant: 1 2 3", speaker="0", corefer=(2.0, 0.7, 3.0, 0.25))
    assert h.episodes[0].silent and h.episodes[0].strength == 0.25
    assert not any(e.silent for e in h.episodes[1:4])
    assert ep.strength == 3.0 and [x["idx"] for x in ep.supersedes] == [0]
    assert h.last_corefer["links"][0]["idx"] == 0
    h2 = Hippocampus()
    h2.episodes = _store(cx)
    ep2 = h2.store(cx, BASE, "1 2 10 14 3", speaker="0")                        # OFF: nothing written
    assert not any(e.silent for e in h2.episodes) and ep2.strength == 1.0 and not hasattr(ep2, "supersedes")
    assert h2.last_corefer is None


# ---------------------------------------------------------------- the chain rule
def _eps(n):
    return [type("E", (), {"created": float(i), "supersedes": []})() for i in range(n)]


def test_chain_head_pure():
    eps = _eps(4)
    eps[2].supersedes = [{"idx": 0}]
    eps[3].supersedes = [{"idx": 2}]
    assert RC.chain_head(eps, 0, [0, 2, 3]) == (3, [0, 2, 3])        # a chain of two edges
    assert RC.chain_head(eps, 0, [0, 2]) == (2, [0, 2])
    assert RC.chain_head(eps, 0, [0, 1]) == (0, [0])                  # no superseder inside G: unchanged (P2)
    assert RC.chain_head(eps, 0, []) == (0, [0])
    eps[1].supersedes = [{"idx": 0}]
    assert RC.chain_head(eps, 0, [0, 1, 2])[0] == 2                   # two superseders: the newest
    eps[0].supersedes = [{"idx": 2}]                                  # a cycle terminates
    assert RC.chain_head(eps, 0, [0, 2])[1] == [0, 2]


def _on_brain(home, monkeypatch, **kw):
    return TS._brain(home, monkeypatch, corefer_supersede=True, **kw)


def test_chain_resolves_rule_d_choice_and_p2(tmp_path, monkeypatch):
    b = _on_brain(str(tmp_path / "h"), monkeypatch)
    try:
        b._rc.z0 = TS.LO_Z0
        eps = b.hippocampus.episodes
        old, new = TS._idx(b, "red Volvo"), TS._idx(b, "green Fiat")
        sib = TS._idx(b, "cat is called")                              # a lived sibling standing in for the mode-C telling
        top = {"s": {old, new, sib}}
        TS._scores(monkeypatch, b, lambda: top["s"])
        eps[new].supersedes = []                                       # no edge in G: rule D's choice stands (P2)
        _, info = b.hear("What car do I drive?")
        rc = info["recall_choice"]
        assert rc["chain"]["moved"] is False and rc["chosen"] == rc["chain"]["rule_d"]
        rule_d = rc["chosen"]
        eps[new].supersedes = [{"idx": old, "token": "Volvo", "z": 3.0}]   # new supersedes old
        top["s"] = {old, new}                                          # argmax = old (first of equal scores), edge new -> old in G
        _, info = b.hear("What car do I drive?")
        rc = info["recall_choice"]
        assert rc["chain"]["argmax"] == old and rc["chosen"] == new
        assert rc["chain"]["head"] == new and rc["chain"]["path"] == [old, new]
        top["s"] = {sib, old, new}                                     # argmax is another trace with no edge: unchanged
        _, info = b.hear("What car do I drive?")
        rc = info["recall_choice"]
        assert rc["chain"]["argmax"] == min(top["s"]) and (rc["chain"]["argmax"] == old or not rc["chain"]["moved"])
        top["s"] = {old, sib}                                          # the edge's superseder is outside G: unchanged
        _, info = b.hear("What car do I drive?")
        rc = info["recall_choice"]
        assert rc["chain"]["moved"] is False and rc["chosen"] == rc["chain"]["rule_d"]
        assert rule_d is not None
    finally:
        b.release()


def test_chain_off_has_no_record_and_abstention_untouched(tmp_path, monkeypatch):
    b = _on_brain(str(tmp_path / "h"), monkeypatch)
    try:
        b._rc.z0 = TS.HI_Z0                                            # abstention: nothing to resolve
        _, info = b.hear("What car do I drive?")
        rc = info["recall_choice"]
        assert rc["took"] == "abstain" and rc["chain"] is None
    finally:
        b.release()


# ---------------------------------------------------------------- ON engages, persists, validates
def test_on_engages_persists_and_night_skips_silent(tmp_path, monkeypatch):
    home = str(tmp_path / "h")
    b = _on_brain(home, monkeypatch)
    try:
        assert b.corefer_log and all("links" in r or "skipped" in r for r in b.corefer_log)
        eps = b.hippocampus.episodes
        old, new = TS._idx(b, "red Volvo"), TS._idx(b, "green Fiat") if any("green Fiat" in e.text for e in eps) else None
        # force the edge the detector would write on a real cortex, then check persistence and the night list
        e_old = eps[old]
        e_old.silent, e_old.strength = True, e_old.strength * 0.333
        n = len(eps)
        ep = b.hippocampus.episodes[-1]
        ep.supersedes = [{"idx": old, "token": "Volvo", "z": 3.0}]
        assert e_old not in b._night_episodes() and len(b._night_episodes()) < n
        b.save()
        meta = json.load(open(os.path.join(home, "meta.json")))
        assert meta["corefer_supersede"] == bb.COREFER_DEFAULT
        idx = json.load(open(os.path.join(home, "episodes.json")))
        assert idx[old].get("silent") is True and idx[len(idx) - 1]["supersedes"][0]["idx"] == old
    finally:
        b.release()
    b2 = Brain(home, cortex=StubCortex(), **KW, recall_choice="hwq_led")        # reopen: the saved switch is kept
    try:
        assert b2.corefer_supersede == bb.COREFER_DEFAULT
        assert b2.hippocampus.episodes[old].silent and b2.hippocampus.episodes[-1].supersedes[0]["idx"] == old
    finally:
        b2.release()


def test_validation():
    for bad in ({"nope": 1}, {"z0": 0}, {"q": 1.0}, {"boost": 0.5}, {"demote": 2}, 3):
        with pytest.raises(ValueError):
            bb._check_corefer(bad)
    assert bb._check_corefer(None) is None and bb._check_corefer(False) is None
    assert bb._check_corefer(True) == bb.COREFER_DEFAULT
    with pytest.raises(ValueError, match="needs recall_choice"):
        Brain("/nonexistent/unused", cortex=StubCortex(), **KW, recall_choice=None, corefer_supersede=True)
    with pytest.raises(ValueError, match="not with supersede"):
        Brain("/nonexistent/unused", cortex=StubCortex(), **KW, recall_choice="hwq", supersede=(0.6, 0.25),
              corefer_supersede=True)
