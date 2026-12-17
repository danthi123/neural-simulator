# Capability: Lifelong learning
# Scope: ELW Step 0 harness (brain/experiments/elw_s0.py + aew_s0.CreditHook "mask" mode): a masked forward is the plain forward bit for bit, m = 1 is the plain night bit for bit, the masked credit is linear in m and zero at m = 0, ENT rows are the entity tokens (VAL the value-predicting rows, ENT-RAND neither) on a word pipe, every fixed verdict branch, the engagement checks, and an end-to-end tiny run that never writes a source home
# Record: brain/research/2026-12-17-interference-design-round.md (section 4), brain/research/2026-12-17-entity-key-design-round.md (section 10)
# Expected-fail: none (mechanics only; whether entity-locus credit separates siblings at 1.5B is measured on the GPU, not here)
"""CPU only, no model weights: the random tiny RWKV-7-shaped PlasticCortex and stub lives of test_aew_s0 through the
REAL brain/sleep.py loop; a word pipe for the world."""
import json
import os
import subprocess
import sys

import pytest
import torch

import brain.experiments.aew_s0 as A
import brain.experiments.elw_s0 as E
import brain.experiments.wrb_s0 as W
from brain.tests.test_aew_s0 import L, TEXTS, _base, _live_tiny, _same, _sleep, _state, _stub_plastic_of, _tiny, \
    _tree_hash
from brain.tests.test_brain_key_switch import KW, ROOT
from brain.tests.test_keep_bank import SampStub, small  # noqa: F401  (fixture)
from brain.tests.test_update_oracle_night import WordPipe


def _specs(p, masks):
    """{ids tuple: {layer: {"k": m, "v": m}}} for TEXTS, masks[i] (T,) or a callable T -> (T,)."""
    out = {}
    for i, t in enumerate(TEXTS):
        ids = p.cortex.pipe.encode(t)
        m = masks[i](len(ids)) if callable(masks[i]) else masks[i]
        out[tuple(ids)] = {l: {"k": m, "v": m} for l in range(L)}
    return out


def _sparse(T, rows=(3, 7)):
    m = torch.zeros(T)
    m[list(rows)] = 1.0
    return m


# ---------------------------------------------------------------- the mask mode: forward and credit
@pytest.mark.parametrize("kind", ["ones", "zeros", "sparse"])
def test_mask_forward_is_the_plain_forward_bit_for_bit(kind):
    p = _tiny()
    ids = p.cortex.pipe.encode(TEXTS[1])
    plain = p(ids, _base())[0]
    f = {"ones": torch.ones, "zeros": torch.zeros, "sparse": _sparse}[kind]
    spec = _specs(p, [f] * len(TEXTS))
    with A.CreditHook(p, "mask", spec, {}) as hook:
        out = p(ids, _base())[0]
    assert torch.equal(plain, out)
    assert "forward" not in p.__dict__ and "_cmix" not in p.__dict__
    kept = {"ones": len(ids), "zeros": 0, "sparse": 2}[kind]
    assert hook.rec["centred_forwards"] == 1
    assert hook.rec["rows_projected"] == {"k": kept * L, "v": kept * L}
    assert hook.rec["rows_masked"] == {"k": (len(ids) - kept) * L, "v": (len(ids) - kept) * L}


def test_ones_mask_night_equals_U_and_the_plain_night_bit_for_bit():
    p0 = _tiny()
    l0 = _sleep(p0)                                          # no hook at all
    p1, p2 = _tiny(), _tiny()
    spec = _specs(p1, [torch.ones] * len(TEXTS))
    with A.CreditHook(p1, "off", spec) as h1:
        l1 = _sleep(p1)
    with A.CreditHook(p2, "mask", spec, {}) as h2:
        l2 = _sleep(p2)
    assert l0 == l1 == l2
    assert _same(_state(p0), _state(p1)) and _same(_state(p1), _state(p2))
    assert h1.draws == h2.draws and len(h2.draws) == 8 and h2.rec["centred_forwards"] == 8
    # a sparse mask: same draws and same first loss (forward unchanged), a different update
    p3 = _tiny()
    with A.CreditHook(p3, "mask", _specs(p3, [_sparse] * len(TEXTS)), {}) as h3:
        l3 = _sleep(p3)
    assert h3.draws == h1.draws and l3[0] == l1[0] and not _same(_state(p3), _state(p1))


def _grads(p, spec, ids):
    p.zero_grad()
    with A.CreditHook(p, "mask", spec, {}):
        p(ids, _base())[0].pow(2).sum().backward()
    return {(f, l): getattr(p, f)[str(l)].grad.detach().clone() for f in ("A_k", "B_k", "A_v", "B_v")
            for l in range(L)}


def test_mask_credit_is_linear_in_m_and_zero_at_m_zero():
    p = _tiny()
    ids = p.cortex.pipe.encode(TEXTS[0])
    T = len(ids)
    m1 = _sparse(T, (1, 4, 9))
    g1 = _grads(p, _specs(p, [m1] * len(TEXTS)), ids)
    g2 = _grads(p, _specs(p, [1 - m1] * len(TEXTS)), ids)
    g = _grads(p, _specs(p, [torch.ones(T)] * len(TEXTS)), ids)
    g0 = _grads(p, _specs(p, [torch.zeros(T)] * len(TEXTS)), ids)
    for k in g:
        assert torch.allclose(g1[k] + g2[k], g[k], atol=1e-6, rtol=1e-5), k
        assert torch.count_nonzero(g0[k]) == 0, k
        assert g1[k].abs().sum() > 0 or g[k].abs().sum() == 0
    # m = 1 at one row: the A_k credit is that row's k_in outer the gradient at its z (rank-1 in the row's input)
    m = _sparse(T, (5,))
    gr = _grads(p, _specs(p, [m] * len(TEXTS)), ids)
    rows = A._tap_rows(p, _base(), p.cortex.pipe, [TEXTS[0]])[0]["rows"]
    u = rows[0]["k"][5]
    proj = torch.outer(u, u @ gr[("A_k", 0)]) / (u @ u)
    assert torch.allclose(proj, gr[("A_k", 0)], atol=1e-6)


# ---------------------------------------------------------------- the masks (word pipe, the real world)
WTEXTS = ["User: My cat is called Pixel.\n\n", "User: My goldfish is called Oswin.\n\n", "User: I live in Norwich.\n\n",
          "User: Hello there, how was your day?\n\n",
          "User: I left my sysadmin job last month, and now I work as a beekeeper.\n\n",
          "User: My cat is called Pixel.\n\n"]


def test_ent_rows_are_the_entity_tokens_on_a_word_pipe():
    w = A.build_world(42)
    pipe = WordPipe()
    df = W.catalog_df(w)
    mk = E.build_masks(pipe, w, WTEXTS, df, 42)
    assert len(mk["eps"]) == 5                                   # the repeated telling is one episode
    tok = lambda ep, r: pipe.decode([ep["ids"][r]])              # noqa: E731
    for n, item, ent, val in ((0, "pixel", " cat", " Pixel"), (1, "d06", " goldfish", " Oswin"),
                              (4, "u_job", " work", " beekeeper")):
        ep = mk["eps"][n]
        assert ep["told"] and ep["located"] == [item]
        assert [tok(ep, r) for r in ep["ent_rows"]] == [ent]
        assert [tok(ep, r + 1) for r in ep["val_rows"]] == [val]   # the row that predicts the value
        T = ep["T"]
        for d in range(E.N_RAND):
            rr = ep["rand_rows"][d]
            assert len(rr) == len(ep["ent_rows"]) and not set(rr) & (set(ep["ent_rows"]) | set(ep["val_rows"]))
            assert all(0 <= r < T - 1 for r in rr)
        for arm, rows in (("ENT", ep["ent_rows"]), ("VAL", ep["val_rows"]), ("RAND-1", ep["rand_rows"][0])):
            m = mk["masks"][arm][n]
            assert torch.equal(m.nonzero().flatten(), torch.tensor(sorted(rows)))
            assert ep["kept"][arm] == len(rows)
        assert ep["kept"]["ONES"] == T
    nor, hello = mk["eps"][2], mk["eps"][3]
    assert not nor["told"] and nor["unlocated"] == ["u_city:old"]        # no entity word: credit unchanged
    assert not hello["told"] and hello["items"] == {}                     # no told item: credit unchanged
    for n in (2, 3):
        assert all(torch.equal(mk["masks"][a][n], torch.ones(mk["eps"][n]["T"])) for a in mk["arms"])
    # deterministic in (texts, seed); another seed draws other random rows
    mk2 = E.build_masks(WordPipe(), w, WTEXTS, df, 42)
    assert [e["rand_rows"] for e in mk2["eps"]] == [e["rand_rows"] for e in mk["eps"]]
    mk3 = E.build_masks(WordPipe(), w, WTEXTS, df, 43)
    assert [e["ent_rows"] for e in mk3["eps"]] == [e["ent_rows"] for e in mk["eps"]]
    assert [e["rand_rows"] for e in mk3["eps"]] != [e["rand_rows"] for e in mk["eps"]]
    assert E.day2_unlocated(w, mk) == [x for x in w["day2"] if x not in ("d06", "u_job")]
    sp = E.mask_specs(mk, "ENT", [0, 2])
    assert list(sp) == [tuple(e["ids"]) for e in mk["eps"]] and set(sp[tuple(mk["eps"][0]["ids"])]) == {0, 2}
    assert E.expected_kept(mk, "ENT", [0, 0, 3], 2) == {"kept": 2 * (1 + 1 + mk["eps"][3]["kept"]["ENT"]),
                                                        "masked": 2 * (2 * mk["eps"][0]["T"] + mk["eps"][3]["T"])
                                                        - 2 * (2 + mk["eps"][3]["kept"]["ENT"])}


def test_rand_rows():
    g = torch.Generator().manual_seed(0)
    r = E.rand_rows(10, 3, {0, 1, 2}, g)
    assert len(r) == 3 and all(3 <= x < 9 for x in r) and r == sorted(r)
    assert E.rand_rows(4, 5, {0}, g) == [1, 2]                       # short: every candidate
    assert E.rand_rows(4, 0, set(), g) == []


# ---------------------------------------------------------------- verdict (synthetic numbers)
def _m(sib, q, t):
    return {"transfer_sib": sib, "own_q": q, "own_told": t}


U = _m(1.0, 1.0, 2.0)


def _v(ent, rnd, seeds=None, val=None, void=None):
    pooled = {"U": U, "ENT": ent, "ENT-RAND": rnd, **({"VAL": val} if val else {})}
    per = seeds if seeds is not None else {"42": {"U": U, "ENT": ent}, "43": {"U": U, "ENT": ent}}
    return E.elw_verdict(pooled, per, void)


def test_elw_verdict_branches():
    go = _v(_m(0.3, 0.6, 1.2), _m(0.2, 0.2, 1.0))                   # E4a: random rows lose the question gain
    assert go["verdict"] == "GO-ELW" and go["checks"]["E4a"] and not go["checks"]["E4b"]
    go_b = _v(_m(0.3, 0.6, 1.2), _m(0.8, 0.6, 2.0))                 # E4b: random rows keep U's sibling transfer
    assert go_b["verdict"] == "GO-ELW" and go_b["checks"]["E4b"] and not go_b["checks"]["E4a"]
    assert _v(_m(0.5, 0.9, 2.0), _m(0.2, 0.2, 1.0))["verdict"] == "KILL"
    st = _v(_m(0.3, 0.4, 2.0), _m(0.2, 0.1, 1.0))
    assert st["verdict"] == "STOP-TRANSFER" and "plastic time-mix" in st["why"]
    assert _v(_m(0.3, 0.6, 0.9), _m(0.2, 0.1, 1.0))["verdict"] == "STOP-OWN-T"
    assert _v(_m(0.3, 0.6, 1.2), _m(0.5, 0.5, 1.0))["verdict"] == "STOP-SPARSE"   # 0.5/0.6 > 0.5, 0.5 < 0.75
    # boundaries are inclusive
    assert _v(_m(0.4, 0.5, 1.0), _m(0.75, 1.0, 1.0))["verdict"] == "GO-ELW"
    # pooled passes, one seed fails E2 -> UNSTABLE
    seeds = {"42": {"U": U, "ENT": _m(0.3, 0.9, 1.2)}, "43": {"U": U, "ENT": _m(0.3, 0.3, 1.2)}}
    v = _v(_m(0.3, 0.6, 1.2), _m(0.2, 0.2, 1.0), seeds)
    assert v["verdict"] == "UNSTABLE" and v["failed_seeds"] == ["43"]
    # a seed whose U is <= 0 cannot pass -> UNSTABLE
    seeds = {"42": {"U": U, "ENT": _m(0.3, 0.6, 1.2)}, "43": {"U": _m(-0.1, 1.0, 2.0), "ENT": _m(0.3, 0.6, 1.2)}}
    v = _v(_m(0.3, 0.6, 1.2), _m(0.2, 0.2, 1.0), seeds)
    assert v["verdict"] == "UNSTABLE" and not v["per_seed_checks"]["43"]["defined"]
    # a strong reversal passes E1 literally but is flagged
    v = _v(_m(-0.8, 0.6, 1.2), _m(0.2, 0.2, 1.0))
    assert v["verdict"] == "GO-ELW" and v["reversal"]


def test_elw_verdict_undefined_incomplete_void_and_val():
    assert E.elw_verdict({"U": _m(0.0, 1.0, 2.0), "ENT": _m(0.1, 1, 1), "ENT-RAND": _m(0.1, 1, 1)}, {})["verdict"] \
        == "UNDEFINED"
    assert E.elw_verdict({"U": U, "ENT": _m(0.1, 1, 1)}, {})["verdict"] == "INCOMPLETE"
    assert E.elw_verdict({"U": U, "ENT": _m(None, 1, 1), "ENT-RAND": _m(0.1, 1, 1)}, {})["verdict"] == "INCOMPLETE"
    v = _v(_m(0.3, 0.6, 1.2), _m(0.2, 0.2, 1.0), void={"ENT": ["centred_forwards 0 != replay draws 30"]})
    assert v["verdict"] == "VOID" and "ENT" in v["void_arms"]
    assert _v(_m(0.3, 0.6, 1.2), _m(0.2, 0.2, 1.0), void={"ENT-RAND": ["x"]})["verdict"] == "VOID"
    # VAL and ONES are diagnostics: their engagement never decides
    assert _v(_m(0.3, 0.6, 1.2), _m(0.2, 0.2, 1.0), void={"VAL": ["x"], "ONES": ["y"], "ENT": []})["verdict"] == "GO-ELW"
    v = _v(_m(0.5, 0.9, 2.0), _m(0.2, 0.2, 1.0), val=_m(0.9, 0.8, 1.9))
    assert v["verdict"] == "KILL" and abs(v["val_diagnostic"]["transfer_sib_vs_U"] - 0.9) < 1e-12
    assert v["val_diagnostic"]["reproduces_U_transfer (>= 0.75, report only)"]
    assert abs(v["ratios"]["ENT"]["own_told"] - 1.0) < 1e-12 and v["ratios"]["ENT"]["transfer"] is None


# ---------------------------------------------------------------- engagement
def _rec(mode, n=30, cf=None, kept=None, masked=None, draws=None):
    d = list(range(n)) if draws is None else draws
    eng = {"n_draws": len(d), "draws": d, "centred_forwards": (0 if mode == "off" else len(d)) if cf is None else cf,
           "rows_projected": {"k": kept, "v": kept} if kept is not None else {"k": 0, "v": 0}}
    if masked is not None:
        eng["rows_masked"] = {"k": masked, "v": masked}
    return {"steps_run": n, "engaged": eng}


def test_arm_void():
    exp = {"kept": 40, "masked": 200}
    u = list(range(30))
    assert E.arm_void(_rec("off"), "off", 30, None, None) == []
    assert E.arm_void(_rec("mask", kept=40, masked=200), "mask", 30, u, exp) == []
    assert E.arm_void(_rec("mask", kept=41, masked=199), "mask", 30, u, exp)       # a row kept that the mask drops
    assert E.arm_void(_rec("mask", kept=40, masked=200, cf=0), "mask", 30, u, exp)  # the hook never ran
    assert E.arm_void(_rec("mask", kept=40, masked=200, draws=list(range(1, 31))), "mask", 30, u, exp)
    assert E.arm_void(_rec("mask", n=29, kept=40, masked=200), "mask", 30, u[:29], exp)


def test_snap_diff():
    a = {("A_k", "0"): torch.zeros(2, 2), ("B_k", "0"): torch.ones(3)}
    assert E.snap_diff(a, {k: v.clone() for k, v in a.items()}) == 0.0
    b = {**a, ("B_k", "0"): torch.tensor([1.0, 1.5, 1.0])}
    assert E.snap_diff(a, b) == 0.5


def test_mini_steps_restores():
    old = A.MINI_STEPS
    with E.mini_steps(3):
        assert A.MINI_STEPS == 3
    assert A.MINI_STEPS == old


def test_cli_help_and_parse():
    a = E.parse_args(["--seeds", "42,43"])
    assert a.seeds == [42, 43] and a.steps == 30 and a.out == E.OUT_DEFAULT and "_scratch_elw" in a.work
    with pytest.raises(SystemExit):
        E.parse_args(["--steps", "0"])
    r = subprocess.run([sys.executable, "-m", "brain.experiments.elw_s0", "--help"], cwd=ROOT, capture_output=True,
                       text=True, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
    assert r.returncode == 0 and all(f in r.stdout for f in ("--seeds", "--model", "--device", "--data-root", "--out",
                                                               "--steps"))


# ---------------------------------------------------------------- end to end on a tiny lived life (CPU, no weights)
def test_end_to_end_tiny_run_never_writes_a_source_home(tmp_path, small, monkeypatch):
    from brain.brain import Brain
    monkeypatch.setattr(Brain, "_plastic", _stub_plastic_of)
    root = str(tmp_path / "brain_data")
    _live_tiny(root, 43, False)
    hashes = {d: _tree_hash(os.path.join(root, d)) for d in os.listdir(root)}
    out, work = str(tmp_path / "out"), str(tmp_path / "work")
    bkw = json.dumps({k: v for k, v in KW.items() if k != "sleep_on_restart"})
    old = A.MINI_STEPS
    v = E.main(["--seeds", "43", "--data-root", root, "--work", work, "--out", out, "--steps", "3", "--brain-kw", bkw],
               cortex=SampStub(), log=lambda *x: None)
    assert A.MINI_STEPS == old
    assert {d: _tree_hash(os.path.join(root, d)) for d in os.listdir(root)} == hashes   # sources untouched
    assert not os.path.exists(work)
    res = json.load(open(os.path.join(out, "elw_s0.json")))
    assert v == res["verdict"]["verdict"]
    assert v in ("GO-ELW", "KILL", "STOP-TRANSFER", "STOP-OWN-T", "STOP-SPARSE", "UNSTABLE", "UNDEFINED", "VOID")
    sd = res["seeds"]["43"]
    assert sd["told_episodes"] > 0
    ex = sd["bit_exact"]
    assert ex["U_equals_PLAIN"] and ex["ONES_equals_U"] and ex["U_first_last_loss_equal_PLAIN"]
    eng = sd["engaged"]
    assert set(eng) == {"U", "ONES", "ENT", "VAL", "RAND-1", "RAND-2", "RAND-3"}
    for arm, e in eng.items():
        assert e["steps_run"] == 3 and e["n_draws"] == 3 and e["draws_equal_U"] and e["before_max_diff_vs_U"] == 0.0
        if arm == "U":
            assert e["centred_forwards"] == 0
        else:
            assert e["centred_forwards"] == 3
            assert e["rows_kept"]["k"] == e["expected"]["kept"] and e["rows_masked"]["k"] == e["expected"]["masked"]
    # every told episode: ENT keeps its entity rows only; the episodes without a located item keep every row
    for ep in sd["episodes"]:
        if ep["told"]:
            assert ep["kept"]["ENT"] == len(ep["ent_rows"]) > 0 and ep["kept"]["VAL"] == len(ep["val_rows"])
            assert ep["kept"]["RAND-1"] <= ep["kept"]["ENT"] and ep["kept"]["ONES"] == ep["T"]
        else:
            assert all(k == ep["T"] for k in ep["kept"].values())
    assert abs(sd["metrics"]["ONES"]["cos_update_vs_U"] - 1.0) < 1e-6 and sd["metrics"]["ONES"]["update_norm_ratio"] == 1.0
    assert set(res["pooled"]) == {"U", "ENT", "ENT-RAND", "VAL"}
    md = open(os.path.join(out, "elw_s0.md")).read()
    assert "**Verdict:" in md and "## Rules" in md and "| pooled | U |" in md and "## Engagement" in md
