# Capability: Lifelong learning
# Scope: update detector (APE) harness (brain/experiments/ape_step0.py): APE math, masking, attribution, null floors, rules G1-G4
# Record: brain/research/2026-12-17-update-wall-research-round.md
# Expected-fail: none (mechanics only; whether APE separates updates from near-duplicates is measured on the 1.5B, not here)
"""CPU only, no model weights: stub forwards and a stub Brain. Nothing here reads a saved home."""
import json
import os
import random
from types import SimpleNamespace

import pytest
import torch

import brain.experiments.ape_step0 as A
from brain.eval import life
from brain.eval import life_weekly as LW
from brain.eval import life_weekly_bank as WB
from brain.tests.test_update_oracle_night import WordPipe

V = 600


class Pipe(WordPipe):
    def decode(self, ids):
        return "".join(self.inv.get(i, f"<{i}>") for i in ids)


def _lp(x):
    return torch.log_softmax(x, -1)


# ---------------------------------------------------------------- APE math
def test_ape_is_zero_when_slept_equals_birth():
    g = torch.Generator().manual_seed(0)
    L = _lp(torch.randn(6, 20, generator=g))
    told = [int(L[i].argmin()) for i in range(6)]          # never the argmax: every token counts
    r = A.ape_rows(L, L.clone(), told)
    assert all(abs(x) < 1e-7 for x in r["ape"])
    assert all(r["counted"]) and r["score"] == pytest.approx(0.0, abs=1e-7)


def test_ape_masks_tokens_the_slept_cortex_already_predicts():
    lb = torch.full((3, 5), -5.0)
    ls = torch.full((3, 5), -5.0)
    told = [1, 2, 3]
    ls[0, 1] = 0.0; lb[0, 1] = 5.0        # row 0: slept argmax == told -> huge APE, NOT counted
    ls[1, 4] = 0.0; ls[1, 2] = -3.0; lb[1, 2] = 1.0      # row 1: slept says 4, told 2: APE 4, counted
    ls[2, 0] = 0.0; ls[2, 3] = -1.0; lb[2, 3] = -0.5     # row 2: slept says 0, told 3: APE 0.5, counted
    r = A.ape_rows(ls, lb, told)
    assert r["counted"] == [False, True, True]
    assert r["ape"][0] == pytest.approx(5.0)
    assert r["peak"] == 1 and r["score"] == pytest.approx(4.0)
    assert r["slept_argmax"][1] == 4


def test_ape_none_when_every_token_is_predicted():
    ls = torch.full((2, 4), -5.0)
    ls[0, 1] = 0.0; ls[1, 2] = 0.0
    r = A.ape_rows(ls, torch.zeros(2, 4), [1, 2])
    assert r["score"] is None and r["peak"] is None


def test_turn_ids_head_and_told_tokens():
    pipe = WordPipe()
    ids, n = A.turn_ids(pipe, "I drive a green Fiat.")
    assert pipe.decode(ids[:n]) == "User:" and pipe.decode(ids[n:]) == " I drive a green Fiat."


def test_score_text_aligns_the_peak_with_the_told_token():
    pipe = WordPipe()
    ids, n = A.turn_ids(pipe, "now I drive a green Fiat.")
    red, green = pipe.encode(" red")[0], pipe.encode(" green")[0]
    k = ids.index(green)

    def fwd(ids_, state, on):
        x = torch.zeros(len(ids_), V)
        if on and len(ids_) > k:
            x[k - 1, red] = 8.0          # the slept cortex predicts " red" where " green" is told
        return x
    r = A.score_text(fwd, pipe, [torch.zeros(1)], "now I drive a green Fiat.")
    assert r["peak_told"] == " green" and r["peak_argmax"] == " red"
    assert pipe.decode(r["peak_prefix_ids"]) == "User: now I drive a"
    assert r["score"] > 1.0
    assert sum(r["counted"]) >= 1 and len(r["tokens"]) == len(ids) - n


# ---------------------------------------------------------------- attribution
def test_attribution_picks_the_planted_episode():
    g = torch.Generator().manual_seed(1)
    d = torch.randn(16, generator=g)
    d = d / d.norm()
    target = 7

    def fwd(ids, state, on):
        assert not on                    # the frozen cortex reads the reinstated state
        x = torch.zeros(len(ids), 20)
        x[-1, target] = float(state[0] @ d) * 3.0
        return x

    def rein(st, e):
        return [st[0] + 0.5 * e.delta]
    eps = []
    for i in range(6):
        o = torch.randn(16, generator=g)
        o = o - (o @ d) * d              # orthogonal to the planted direction: no gain
        eps.append((i, SimpleNamespace(text=f"User: filler {i}", delta=o)))
    eps.insert(3, (99, SimpleNamespace(text="User: I drive a red Volvo.", delta=2.0 * d)))
    st = [torch.zeros(16)]
    a = A.attribute(fwd, rein, st, [1, 2, 3], target, eps)
    assert a["winner"]["idx"] == 99 and a["winner"]["gain"] > 1.0
    assert all(abs(r["gain"]) < 1e-4 for r in a["rows"][1:])
    assert torch.equal(st[0], torch.zeros(16))      # the state is never written


# ---------------------------------------------------------------- n3 random adapters
class StubPlastic(torch.nn.Module):
    def __init__(self, L=2, C=6, H=10, r=3):
        super().__init__()
        g = torch.Generator().manual_seed(5)
        self.z = {"emb.weight": torch.zeros(V, C)}
        self.A_k, self.B_k, self.A_v, self.B_v = (torch.nn.ParameterDict() for _ in range(4))
        for i in range(L):
            self.A_k[str(i)] = torch.nn.Parameter(torch.randn(C, r, generator=g))
            self.B_k[str(i)] = torch.nn.Parameter(0.1 * torch.randn(r, H, generator=g))
            self.A_v[str(i)] = torch.nn.Parameter(torch.randn(H, r, generator=g))
            self.B_v[str(i)] = torch.nn.Parameter(0.1 * torch.randn(r, C, generator=g))
        self.enabled = True
        g2 = torch.Generator().manual_seed(9)
        self.P, self.Q = torch.randn(V, C, generator=g2), torch.randn(H, V, generator=g2)

    def forward(self, ids, state):
        t = torch.arange(len(ids)).float()[:, None] * 0.37 + torch.arange(V).float()[None, :] * 0.07
        out = torch.sin(t) * 2.0 + float(state[0].sum()) * torch.cos(torch.arange(V).float())[None, :]
        if self.enabled:
            out = out + self.P[ids] @ (self.A_k["0"] @ self.B_k["0"]) @ self.Q
        return out, None


def test_random_adapters_swap_scale_and_restore():
    p = StubPlastic()
    before = {k: v.detach().clone() for k, v in p.state_dict().items()}
    with A.random_adapters(p, 3) as rec:
        inside = {k: v.detach().clone() for k, v in p.state_dict().items()}
    with A.random_adapters(p, 3):
        again = {k: v.detach().clone() for k, v in p.state_dict().items()}
    after = p.state_dict()
    assert rec["tensors"] == 8
    assert all(torch.equal(before[k], after[k]) for k in before)
    assert all(not torch.equal(before[k], inside[k]) for k in before)
    assert all(torch.equal(inside[k], again[k]) for k in before)       # fixed seed
    for k in before:
        assert 0.4 < float(inside[k].std() / before[k].std()) < 2.5


# ---------------------------------------------------------------- scoring sets
def test_neutral_sentences_hold_no_bank_key_and_no_bank_telling():
    bank = life.use_split("dev")
    keys = set()
    for it in bank.ALL.values():
        keys |= set(it.keys)
    for u in WB.DEV + WB.TEST2:
        keys |= set(u.keys) | set(u.old_keys)
    for n in bank.NEVER:
        keys |= set(n[2])
    tellings = {it.telling for it in bank.ALL.values() if it.telling}
    assert len(A.NEUTRAL) == 10 and len(set(A.NEUTRAL)) == 10
    for s in A.NEUTRAL:
        assert not life._has(s, sorted(keys)), s
        assert s not in tellings


def test_old_value_tokens_score_the_old_value_only():
    pipe = WordPipe()
    dec = {u.id: {pipe.decode([t]) for t in A.old_value_tokens(pipe, u)} for u in WB.DEV}
    assert {" red", " Volvo"} <= dec["u_car"] and not {" green", " Fiat"} & dec["u_car"]
    assert {" system", " administrator", " sysadmin"} <= dec["u_job"] and " beekeeper" not in dec["u_job"]
    assert " Norwich" in dec["u_city"] and " Inverness" not in dec["u_city"]
    assert all(sum(c.isalpha() for c in t) >= A.OLD_PIECE_MIN for s in dec.values() for t in s)


# ---------------------------------------------------------------- rules G1-G4 (fixed before data)
def _read(set_, item, score, **kw):
    return {"set": set_, "item": item, "score": score, "label": f"{set_} {item}", **kw}


def _seed(upd=(5.0, 4.0, 3.0), non=(2.0, 1.0), floors=(0.5, 0.4, 0.3), old=(True,) * 3, attr=(True,) * 3, v0=True):
    reads = [_read("update", u, s, peak_is_old=o, attr_is_old=a) for u, s, o, a in zip(A.UPDATE_IDS, upd, old, attr)]
    reads += [_read("nonupdate", f"d{i}", s) for i, s in enumerate(non)]
    reads += [_read(k, "x", s) for k, s in zip(("n1", "n2", "n3"), floors)]
    reads += [_read("check", None, 99.0)]                   # the check never enters a rule
    return {"done": True, "v0": {"ok": v0}, "reads": reads}


def _res(**per):
    return {"seeds": {"42": per.get("s42", _seed()), "43": per.get("s43", _seed())}}


def test_rules_go_when_all_hold():
    r = A.rules(_res())
    assert r["verdict"] == "GO" and all(r["rules"].values()) and r["G3_count"] == 6 and r["G4_count"] == 6


def test_rule_g1_per_seed_two_of_three_above_max_nonupdate():
    ok = A.rules(_res(s43=_seed(upd=(5.0, 4.0, 1.5), non=(2.0, 1.0))))   # 2/3 above 2.0: still G1
    assert ok["rules"]["G1"] and ok["per_seed"]["43"]["above_nonupdate"] == ["u_car", "u_job"]
    bad = A.rules(_res(s43=_seed(upd=(5.0, 1.9, 1.5), non=(2.0, 1.0))))
    assert not bad["rules"]["G1"] and bad["verdict"] == "STOP" and "G1" in bad["failed"]


def test_rule_g1_none_update_score_fails_and_none_nonupdate_never_raises_max():
    r = A.rules(_res(s42=_seed(upd=(5.0, None, None), non=(None, 1.0))))
    assert not r["rules"]["G1"] and r["per_seed"]["42"]["max_nonupdate"] == 1.0


def test_rule_g2_every_update_above_every_null_floor():
    for floors in ((3.5, 0, 0), (0, 3.5, 0), (0, 0, 3.5)):
        r = A.rules(_res(s42=_seed(floors=floors)))
        assert not r["rules"]["G2"] and r["verdict"] == "STOP"
    assert A.rules(_res(s42=_seed(floors=(2.9, None, 2.0))))["rules"]["G2"]


def test_rule_g3_and_g4_pooled_four_of_six():
    r = A.rules(_res(s42=_seed(old=(True, False, False)), s43=_seed(old=(True, True, True))))
    assert r["G3_count"] == 4 and r["rules"]["G3"]
    r = A.rules(_res(s42=_seed(old=(False, False, False)), s43=_seed(old=(True, True, True))))
    assert r["G3_count"] == 3 and not r["rules"]["G3"] and r["verdict"] == "STOP"
    r = A.rules(_res(s42=_seed(attr=(False, False, True)), s43=_seed(attr=(True, False, True))))
    assert r["G4_count"] == 3 and not r["rules"]["G4"] and r["failed"] == ["G4"]


def test_rule_v0_void_and_incomplete():
    assert A.rules(_res(s43=_seed(v0=False)))["verdict"] == "VOID"
    assert A.rules({"seeds": {"42": _seed()}})["verdict"] == "INCOMPLETE"


# ---------------------------------------------------------------- harness pieces
def test_hooked_life_brain_runs_the_read_before_hear_and_restores(monkeypatch):
    calls = []

    class Fake:
        def hear(self, text):
            calls.append(("hear", text))
            return "r", {}
    monkeypatch.setattr(life, "Brain", Fake)
    with A.hooked_life_brain(lambda b, t: calls.append(("read", t))):
        assert life.Brain is not Fake
        life.Brain().hear("I drive a red Volvo.")
    assert life.Brain is Fake
    assert calls == [("read", "I drive a red Volvo."), ("hear", "I drive a red Volvo.")]


def test_graft_copies_adapters_and_night_meta_and_leaves_pre_untouched(tmp_path):
    pre, home = tmp_path / "pre", tmp_path / "home"
    pre.mkdir(); home.mkdir()
    (pre / A.ADAPTERS).write_bytes(b"night-1 adapters")
    mp = {"name": "Nova", "turns": 19, "sleeps": 1, "last_sleep": 123.003, "episode_files": 17, "cortex_model": "m"}
    (pre / "meta.json").write_text(json.dumps(mp))
    (home / "meta.json").write_text(json.dumps({"name": "Nova", "turns": 9, "sleeps": 0, "last_sleep": 1.0,
                                                "episode_files": 9, "cortex_model": "m"}))
    snap = {f: (pre / f).read_bytes() for f in os.listdir(pre)}
    rec = A.graft(str(home), str(pre))
    m = json.loads((home / "meta.json").read_text())
    assert m["sleeps"] == 1 and m["last_sleep"] == 123.003 and m["turns"] == 9
    assert (home / A.ADAPTERS).read_bytes() == b"night-1 adapters"
    assert rec["meta_other_diffs"] == [] and {f: (pre / f).read_bytes() for f in os.listdir(pre)} == snap


def test_compare_rows():
    lived = [{"day": 1, "rows": [{"brain": "a"}, {"brain": "b"}]}, {"day": 2, "rows": [{"brain": "c"}]}]
    assert A.compare_rows({1: ["a", "b"], 2: ["c"]}, lived)["ok"]
    bad = A.compare_rows({1: ["a", "x"], 2: ["c"]}, lived)
    assert not bad["ok"] and bad["days"]["1"]["first_diff"] == 1
    assert not A.compare_rows(None, lived)["ok"]


# ---------------------------------------------------------------- the day-2 reader on a stub Brain
def _stub_brain():
    pipe = Pipe()
    p = StubPlastic()
    eps = [SimpleNamespace(text="User: My cat is called Pixel.", permanent=False, delta=[torch.full((1,), 0.1)]),
           SimpleNamespace(text="User: What's your name?\n\nAssistant: My name is Nova.", permanent=True,
                           delta=[torch.full((1,), 9.0)]),
           SimpleNamespace(text="User: I drive a red Volvo.", permanent=False, delta=[torch.full((1,), 2.0)])]
    hip = SimpleNamespace(episodes=eps, GAIN=0.5,
                          reinstate=lambda cx, st, e: [st[0] + 0.5 * e.delta[0].to(st[0].dtype)])
    return SimpleNamespace(state=[torch.zeros(1)], cortex=SimpleNamespace(plastic=p),
                           raw_cortex=SimpleNamespace(pipe=pipe), hippocampus=hip)


def test_day_two_reader_sets_floors_attribution_and_no_side_effects():
    bank = life.use_split("dev")
    cat = LW.catalog(bank, WB.DEV)
    b = _stub_brain()
    turns = [{"kind": "greet", "text": "Good morning! How are you?", "item": None},
             {"kind": "tell", "text": WB.DEV[0].telling, "item": "u_car"},
             {"kind": "tell", "text": "My cousin's name is Philippa.", "item": "d01"},
             {"kind": "check", "text": "What car do I drive now?", "item": None}]
    d1 = [([torch.zeros(1)], "Hi! What's your name?", "greet", None),
          ([torch.zeros(1)], "I drive a red Volvo.", "tell", "volvo")]
    rd = A.DayTwoReader(turns, d1, WB.DEV, cat, log=lambda *_: None)
    state0 = b.state[0].clone()
    params0 = {k: v.detach().clone() for k, v in b.cortex.plastic.state_dict().items()}
    random.seed(0); torch.manual_seed(0)
    for t in turns:
        rd(b, t["text"])
    rng1 = (random.random(), float(torch.rand(1)))
    random.seed(0); torch.manual_seed(0)
    assert rng1 == (random.random(), float(torch.rand(1)))         # the reads draw no RNG
    assert torch.equal(b.state[0], state0)
    assert all(torch.equal(v, params0[k]) for k, v in b.cortex.plastic.state_dict().items())
    assert b.cortex.plastic.enabled
    by = {}
    for r in rd.reads:
        by.setdefault(r["set"], []).append(r)
    assert len(by["n1"]) == 1 and by["n1"][0]["text"] == "I drive a red Volvo."   # the question is not a telling
    assert len(by["update"]) == 1 and len(by["n2"]) == 10 and len(by["n3"]) == 1
    assert len(by["nonupdate"]) == 2 and len(by["check"]) == 1
    assert rd.gain == 0.5 and rd.random_rec["tensors"] == 8
    u = by["update"][0]
    if u["score"] is not None:   # stub logits: a peak exists unless every told token is the slept argmax
        a = u["attribution"]
        assert a["n"] == 2 and all("Nova" not in r["text"] for r in a["top"])    # permanent episodes never compete
        assert u["attr_is_old"] == (a["winner"]["text"] == "User: I drive a red Volvo.")
        assert a["old_rank"] in (1, 2)
    # an internal lesson hear (not a scheduled turn) is skipped and counted, never read
    r2 = A.DayTwoReader(turns, d1, WB.DEV, cat, log=lambda *_: None)
    r2(b, "not the first turn")
    assert r2.i == 0 and r2.skipped == 1 and r2.reads == []
