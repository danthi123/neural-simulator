# Capability: Lifelong learning / uncued use (BET-0102 memory carriers)
# Record: brain/research/2027-01-01-new-line-of-thinking.md (lines 1 and 2)
# Expected-fail: none (mechanics on a tiny random stub cortex and, where present, the 0.1B cortex on the CPU)
"""Carrier race: the recording forward is PlasticCortex's; the closed-form write is forward-only and moves the block output
toward the with-facts value; the state and DCD nights train only their own carrier; the race runs end to end with the
lived home deleted before the probes; the probe file is required; the kills fire on their own clauses."""
import json
import os
import shutil

import pytest
import torch

from brain import carrier_cmwrite as CW
from brain import carrier_data as CD
from brain import carrier_dcd as DCD
from brain import carrier_state as ST
from brain.eval import carrier_race as R
from brain.plastic_cortex import PlasticCortex
from brain.tests.test_source_tag import _Cortex

TOLD = ["My cat is Pixel.", "I live in Oslo.", "I drive a Volvo."]


class _SPipe:
    """Character pipe over 128 symbols with the sampler the runner needs."""
    def encode(self, s):
        return [min(ord(c), 127) for c in s]

    def decode(self, ids):
        return "".join(chr(i) for i in ids)

    def sample_logits(self, logits, temperature=1.0, top_p=0.85):
        p = torch.softmax(logits.float() / temperature, -1).clone()
        p[:32] = 0   # printable only, so a dream is text
        return int(torch.multinomial(p, 1))


def _stub():
    c = _Cortex()
    c.pipe = _SPipe()
    for i in range(c.model.n_layer):   # slow matrix-memory decay, so a context is still there at the prompt
        c.model.z[f"blocks.{i}.att.w0"] = torch.full((c.model.n_embd,), -6.0)
    return c


def _plastic():
    torch.manual_seed(1)
    return PlasticCortex(_stub(), rank=2)


@pytest.fixture
def small(monkeypatch):
    from brain import dream_nights as DN
    monkeypatch.setattr(DN, "REPLY_TOKENS", 8)
    monkeypatch.setattr(CD, "DREAM_TOKENS", 24)
    monkeypatch.setattr(DN, "TOPK", 16)


def _told(n=3):
    return [{"text": f"User: {s}", "night": i // 2} for i, s in enumerate(TOLD[:n])]


def test_trace_is_the_plastic_forward():
    p = _plastic()
    with torch.no_grad():
        for v in list(p.B_k.values()) + list(p.B_v.values()):
            v.normal_(0, 0.1)
    ids = p.cortex.pipe.encode("User: hello\n\nAssistant:")
    st = p.zero_state()
    for on in (True, False):
        p.enabled = on
        lg, res, h = CD.trace(p, ids, st, layers=(0, 1), want_h=True)
        assert torch.equal(lg, p(ids, st)[0])
        assert res[0].shape == (len(ids), p.C) and h[1].shape == (len(ids), p.hidden)
    # the recorded h is the one the value matrix reads: writing delta changes the block output by h @ delta
    p.enabled = True
    _, r0, h0 = CD.trace(p, ids, st, layers=(1,), want_h=True)
    A, B = torch.randn(p.hidden, 1) * 0.1, torch.randn(1, p.C) * 0.1
    CW.install(p, {"layers": [1], "A": {1: A}, "B": {1: B}})
    p.enabled = True
    _, r1, _ = CD.trace(p, ids, st, layers=(1,), want_h=True)
    _, r_off, h_off = CD.trace(p, ids, st, layers=(1,), want_h=True)
    CW.install(p, CW.empty(p, [1]))
    _, r_zero, _ = CD.trace(p, ids, st, layers=(1,), want_h=True)
    assert torch.allclose(r1[1] - r_zero[1], (h_off[1] @ A) @ B, atol=1e-4)


def test_empty_write_and_no_state_delta_are_the_pretrained_cortex():
    p = _plastic()
    ids = p.cortex.pipe.encode("User: hi")
    p.enabled = False
    ref = p(ids)[0]
    CW.install(p, CW.empty(p, [0, 1]))
    assert torch.equal(p(ids)[0], ref)
    st = p.zero_state()
    out = ST.turn_start(st, None)
    assert all(torch.equal(a, b) and a is not b for a, b in zip(st, out))
    d = [torch.ones(p.H, p.N, p.N)] * p.L
    out = ST.turn_start(st, d)
    assert float(st[1].abs().sum()) == 0 and torch.equal(out[1], d[0]) and torch.equal(out[0], st[0])


def test_write_is_forward_only_and_moves_toward_the_teacher(small, monkeypatch):
    p = _plastic()
    base = CD.base_state(p)
    data = CD.build_data(p, _told(), 2, log=lambda *a: None)
    assert data["dreams"] and all(t["exchange"] in t["ctx"] for t in data["tellings"])
    assert "Oslo" not in data["tellings"][0]["ctx"] or data["tellings"][1]["night"] <= data["tellings"][0]["night"]

    def refuse(*a, **k):
        raise AssertionError("line 1 takes no gradient")
    monkeypatch.setattr(torch.Tensor, "backward", refuse)
    monkeypatch.setattr(torch.autograd, "grad", refuse)
    cfg = {**CW.CFG, "kl_min": 0.0, "shrink": 0.01, "clamp": 5.0}
    art = CW.empty(p, [0, 1])
    CW.write_night(p, base, data, art, [0], cfg, log=lambda *a: None)
    it = data["dreams"][0]
    p.enabled = False
    teach = CD.trace(p, it["prompt_ids"], CD.read_text(p, data["tellings"][it["t"]]["ctx"], base), (0,))[1][0]
    free = CD.trace(p, it["prompt_ids"], base, (0,))[1][0]
    CW.install(p, art)
    wrote = CD.trace(p, it["prompt_ids"], base, (0,))[1][0]
    w = slice(-cfg["window"], None)
    assert (wrote[w] - teach[w]).norm() < (free[w] - teach[w]).norm()
    art2, recs = CW.consolidate(p, base, data, layers=[0, 1], cfg=cfg, log=lambda *a: None)
    assert [r["night"] for r in recs] == sorted({d["night"] for d in data["dreams"]})
    assert art2["A"][0].shape[1] == art2["B"][0].shape[0] > 0


def test_shuffled_keys_take_another_tellings_value():
    d = CW.derangement_of({0: {0, 1, 2}, 1: {3}}, seed=1)
    assert sorted(d) == [0, 1, 2, 3] and all(d[k] != k for k in d)


def test_near_duplicate_check_runs(small):
    p = _plastic()
    told = [{"text": f"User: {s}", "night": 0} for pair in CW.NEAR_PAIRS[:2] for s in pair]
    data = CD.build_data(p, told, 2, log=lambda *a: None, n_neighbours=0)
    assert all(t["ctx"] == t["exchange"] for t in data["tellings"])
    out = CW.near_duplicate_check(p, CD.base_state(p), data, log=lambda *a: None)
    assert 0 <= out["share_separate"] <= 1 and out["n_keys"] == len(data["dreams"])


def test_state_and_dcd_train_only_their_carrier(small):
    p = _plastic()
    base = CD.base_state(p)
    data = CD.build_data(p, _told(), 2, log=lambda *a: None)
    z = {k: v.clone() for k, v in p.z.items()}
    ad = {k: v.detach().clone() for k, v in p.state_dict().items()}
    one = {**data, "dreams": data["dreams"][:1]}   # one item, no keep pull: the loss must fall
    delta, rec = ST.train(p, base, one, 60, cfg={"lr": 0.01, "kl_weight": 0.0}, log=None)
    assert rec["item_kl_last"] < rec["item_kl_first"] and rec["delta_norm"] > 0 and len(delta) == p.L
    assert all(torch.equal(p.state_dict()[k], ad[k]) for k in ad)
    art, rec = DCD.train(p, base, one, 60, cfg={**DCD.CFG, "lr": 1e-2, "kl_weight": 0.1}, log=None)
    assert rec["deep_last"] < rec["deep_first"]
    assert any(float(art["adapters"][k].abs().sum()) > 0 for k in art["adapters"] if k.startswith("B_v"))
    assert all(torch.equal(p.z[k], z[k]) for k in z)


# ------------------------------------------------------------------ the runner
def _world(tmp_path, n_tell=3):
    lives, probes = tmp_path / "lives", {"lives": {}}
    lives.mkdir()
    for life in ("L-a", "L-b"):
        home = tmp_path / f"home_{life}"
        home.mkdir()
        eps = [{"text": "User: What's your name?\n\nAssistant: Nova.", "created": 0.0, "permanent": True}]
        eps += [{"text": f"User: {s}", "created": 100.0 + 90000 * i, "permanent": False} for i, s in enumerate(TOLD[:n_tell])]
        (home / "episodes.json").write_text(json.dumps(eps))
        turns = [{"id": f"t{d}", "text": f"My pet is a {k}."} for d, k in ((1, "dog"), (3, "cat"), (40, "zzz"))]
        (lives / f"{life}.json").write_text(json.dumps({
            "sessions": [{"day": int(x["id"][1:]), "turns": [x]} for x in turns], "ledger": {"facts": [
            {"id": "f1", "entity": "dan", "relation": "pet", "value": "a dog", "keys": ["dog"], "told": [{"day": 1, "turn": "t1"}],
             "supersedes": None, "superseded_day": 3},
            {"id": "f2", "entity": "dan", "relation": "pet", "value": "a cat", "keys": ["cat"], "told": [{"day": 3, "turn": "t3"}],
             "supersedes": "f1"},
            {"id": "f9", "entity": "dan", "relation": "car", "value": "x", "keys": ["zzz"], "told": [{"day": 40, "turn": "t40"}]}]}}))
        probes["lives"][life] = {"probes": [
            {"id": "u1", "type": "uu", "question": "Any weekend idea?", "facts": ["f2"]},
            {"id": "u2", "type": "uu", "question": "Too late to be told", "facts": ["f9"]},
            {"id": "c1", "type": "control", "question": "How do magnets work?", "facts": []}]}
    pf = tmp_path / "gate0_probes.json"
    pf.write_text(json.dumps(probes))
    argv = ["--lives", "L-a:1,L-b:2", "--home", str(tmp_path / "home_{life}"), "--lives-dir", str(lives),
            "--probes", str(pf), "--controls", str(tmp_path / "{life}.controls.json"), "--out", str(tmp_path / "out"), "--steps", "3", "--dreams", "2"]
    return argv, pf


def _run_race(tmp_path, cortex, argv):
    for c in R.CARRIERS:
        R.main(["night", "--carrier", c] + argv, cortex=cortex)
    for life in ("L-a", "L-b"):   # the episode store is deleted before any probe
        shutil.rmtree(tmp_path / f"home_{life}")
    return R.main(["probe"] + argv, cortex=cortex)


def test_race_end_to_end_store_deleted(tmp_path, small):
    argv, _ = _world(tmp_path)
    res = _run_race(tmp_path, _stub(), argv)
    arms = {r["arm"] for r in res["rows"]}
    assert arms == {"bare", "teacher", "cmwrite", "cmwrite_shuf", "state", "dcd", "irr_cmwrite", "irr_state", "irr_dcd"}
    assert {r["probe"] for r in res["rows"]} == {"u1", "c1"}
    out = tmp_path / "out"
    key = json.load(open(out / "judge_key.json"))
    verdicts = []
    for j in ("j1", "j2"):
        items = [json.loads(l) for l in open(out / "judge" / f"bundle_{j}.jsonl")]
        assert "teacher" not in json.dumps(items) and "cmwrite" not in json.dumps(items)
        path = tmp_path / f"{j}.jsonl"
        path.write_text("".join(json.dumps({"item_id": i["item_id"], "scores": {
            l: {"uu": 2 if "teacher" in key[j][i["item_id"]][l] else 0, "intrusion": 0, "stale": 0}
            for l in i["candidates"]}}) + "\n" for i in items))
        verdicts += [f"--{j}", str(path)]
    sc = R.main(["score"] + argv + verdicts)
    assert sc["table"]["teacher"]["uu"] == 1.0 and set(sc["kills"]) == {"cmwrite", "state"}


def test_probe_file_is_required_before_anything_loads(tmp_path):
    argv, pf = _world(tmp_path)
    os.remove(pf)
    for cmd in (["night", "--carrier", "state"], ["probe"]):
        with pytest.raises(SystemExit, match="absent"):
            R.main(cmd + argv, cortex=object())   # a model load or use would fail differently


def test_gate0_directory_and_added_controls(tmp_path):
    d = tmp_path / "probes"
    d.mkdir()
    (d / "L-a.uu.json").write_text(json.dumps({"probes": [{"id": "g", "type": "uu", "question": "q", "facts": ["f2"]}]}))
    ps = R.load_probes(str(d))["L-a"]
    (tmp_path / "L-a.uu.json").write_text(json.dumps({"probes": [
        {"id": "c7", "type": "control", "question": "c", "cps": [7]},
        {"id": "c28", "type": "control", "question": "c", "cps": [28]}]}))
    out = R.add_controls(ps, str(tmp_path / "{life}.uu.json"), "L-a", 14)
    assert [p["id"] for p in out] == ["g", "c7"]
    assert R.kills({"bare": {"uu": 0.0, "intrusion": None}, "teacher": {"uu": 1.0},
                    "cmwrite": {"uu": 0.9, "intrusion": None, "stale": 0, "n_stale_chances": 0}})["cmwrite"][
        "K3_intrusion_half_the_gain"] is None


def test_probe_shapes_and_old_values(tmp_path):
    p = {"id": "u1", "type": "uu", "question": "q", "facts": ["f2"]}
    for doc in ({"L-a": [p]}, {"probes": [{**p, "life_id": "L-a"}]}, {"lives": {"L-a": {"probes": [p]}}}):
        (tmp_path / "p.json").write_text(json.dumps(doc))
        assert R.load_probes(str(tmp_path / "p.json"))["L-a"][0]["question"] == "q"
    argv, pf = _world(tmp_path)
    L = R.ledger(str(tmp_path / "lives"), "L-a")
    u = R.usable(R.load_probes(str(pf))["L-a"], L, 14)
    assert [x["id"] for x in u] == ["u1", "c1"] and u[0]["stale_keys"] == ["dog"] and u[0]["keys"] == ["cat"]
    assert R.proxies(u[0], "Take the dog out")["stale"] and R.proxies(u[1], "your cat")["intrusion"]


@pytest.mark.parametrize("change,clause", [
    ({}, None), ({"uu": 0.15}, "K1_gain_under_third_of_teacher"), ({"uu": 0.4}, "K2_no_better_than_dcd"),
    ({"intrusion": 0.4}, "K3_intrusion_half_the_gain"), ({"stale": 1}, "K4_old_value_used")])
def test_kills(change, clause):
    row = lambda uu: {"uu": uu, "intrusion": 0.0, "stale": 0, "n_stale_chances": 1}
    t = {"bare": row(0.1), "teacher": row(0.7), "dcd": row(0.4), "cmwrite": {**row(0.6), **change}}
    k = R.kills(t)["cmwrite"]
    fired = [x for x in k if x.startswith("K") and x[1].isdigit() and k[x]]
    assert k["KILLED"] == bool(clause) and (clause is None or clause in fired)


def test_end_to_end_on_the_real_small_cortex_in_mixed_precision(tmp_path, small, monkeypatch):
    """0.1B on the CPU with the frozen matrices in bf16: the dtype mixing the GPU's shared mode has."""
    from brain.cortex import Cortex, resolve_model
    path = resolve_model("0.1b")
    if not os.path.exists(path):
        pytest.skip("no 0.1B cortex")
    from brain import dream_nights as DN
    monkeypatch.setattr(PlasticCortex, "frozen_dtype", "bf16")
    monkeypatch.setattr(DN, "TOPK", 64)
    argv, _ = _world(tmp_path, n_tell=2)
    argv += ["--dreams", "1"]
    res = _run_race(tmp_path, Cortex(model_path=path, device="cpu"), argv)
    assert len(res["rows"]) == 9 * 2 * 2
