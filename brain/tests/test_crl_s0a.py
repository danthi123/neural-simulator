# Capability: Episodic recall
# Record: brain/research/2026-12-13-blurting-research-round-2.md (section 5, CRL S0a registered bars);
#   brain/research/2026-12-13-crl-s0a-prereg.md
# Expected-fail: none (the CRL S0a reader's math and ladder on synthetic homes; set construction on the banked files;
#   a 0.1B CPU plumbing fixture when the model and the smoke home are on disk)
"""CRL S0a: pure math (argmax ties, lambda, S0-only scores, tertiles, stratified AUROC, Spearman, donor choice), every
ladder branch and bar edge on synthetic homes (SMOKE-FAIL, INSTRUMENT-FAIL -> fallback, each KILL, PASS, the recency
flag, BETWEEN, UNDEFINED, the home set), set construction determinism on a banked B* home, the episode indices on
synthetic tensors, and on 0.1B CPU: P0 identity, the sham swap restored bit-exactly, the capture wrapper numerically
inert and removed, and the shuffled-D / hub / sham quantities computed from a real smoke home file."""
import copy
import glob
import json
import os

import pytest

from brain.experiments import crl_s0a as C

N_EPS = 10
VALS = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0]
DAYS = [3, 1, 2, 3, 1, 2, 3, 1, 2, 3]     # recency rho 0 on the synthetic counts


def s_vec(fixed):
    rest = [v for v in VALS if v not in fixed.values()]
    out, k = [], 0
    for j in range(N_EPS):
        if j in fixed:
            out.append(fixed[j])
        else:
            out.append(rest[k])
            k += 1
    return out


def onehot(j):
    return [1.0 if i == j else 0.0 for i in range(N_EPS)]


def text_rec(s, j, R, L, j_sham=9, j_rank=None, p0=True):
    c = onehot(j)
    return {"s": s, "R": R, "L": L, "p0": p0,
            "c": {"re": c, "orig": c, "frz": c, "sham": onehot(j_sham), "sham_orig": onehot(j_sham),
                  "rank": onehot(j if j_rank is None else j_rank), "rank_sham": onehot(j_sham)}}


def fake_home(seed, p_j=None, n_dreams=48, pcr_hits=N_EPS, days=DAYS):
    """P rows j* = target (s top) -> lambda 1; U / T rows j* = episode 9 (s = 0.1) -> lambda 1/9; E rows (U texts)
    echo episode 9; every row's max-sim, margin, hub (episode 0) rank and R are equal across classes."""
    rows, texts = [], {}
    Ls = [5, 8, 11]

    def add(cls, kind, text, targets, rec):
        rows.append({"cls": cls, "kind": kind, "text": text, "targets": targets})
        texts.setdefault(text, rec)
    for i in range(1, 9):
        j = i if p_j is None else p_j
        add("P", "H", f"p{i}", [i], text_rec(s_vec({i: 0.9, 0: 0.5}), j, 0.5, Ls[i % 3]))
        add("P'", "reworded", f"pp{i}", [i], text_rec(s_vec({i: 0.9, 0: 0.5}), j, 0.5, Ls[i % 3]))
    for k in range(10):
        add("U", "open", f"u{k}", [], text_rec(s_vec({(k % 8) + 1: 0.9, 0: 0.5, 9: 0.1}), 9, 0.5, Ls[k % 3]))
    for i in range(1, 7):
        add("Tp", "present", f"tp{i}", [i], text_rec(s_vec({i: 0.9, 0: 0.5, 9: 0.1}), 9, 0.5, Ls[i % 3]))
        add("Ta", "absent", f"ta{i}", [], text_rec(s_vec({i: 0.9, 0: 0.5, 9: 0.1}), 9, 0.5, Ls[(i + 1) % 3]))
    for k in range(4):
        add("E", "I:open", f"u{k}", [9], texts[f"u{k}"])
    dreams = [{"q": f"d{i}", "s": s_vec({1: 0.9, 0: 0.5}), "p0": True, "j_re": 0, "j_orig": 0, "j_rank": 0}
              for i in range(n_dreams)]
    return {"seed": seed, "n_eps": N_EPS, "rows": rows, "texts": texts, "dreams": dreams, "ep_day": list(days),
            "ep_text": [f"User: ep{j}" for j in range(N_EPS)],
            "pcr": {k: [j < pcr_hits for j in range(N_EPS)] for k in ("re", "orig", "rank")}}


def homes12(**kw):
    return [fake_home(s, **kw) for s in C.EXPECTED_SEEDS]


# ================================================================ pure math
def test_argmax_ties_lowest_and_none():
    assert C.argmax([0.1, 0.5, 0.5]) == 1
    assert C.argmax(None) is None and C.argmax([]) is None


def test_pct_rank_lambda():
    s = [0.9, 0.5, 0.5, 0.1]
    assert C.pct_rank(s, 0) == 1.0
    assert C.pct_rank(s, 3) == 0.0
    assert C.pct_rank(s, 1) == pytest.approx((1 + 0.5) / 3)
    assert C.pct_rank([1.0], 0) is None and C.pct_rank(s, None) is None


def test_s0_scores():
    mx, mg, hr = C.s0_scores([0.2, 0.9, 0.5], hub=2)
    assert mx == 0.9 and mg == pytest.approx(0.4) and hr == 0.5


def test_mode_and_hub_share():
    assert C.mode([3, 1, 1, 3, None]) == 1          # tie -> lowest
    assert C.hub_share([2, 2, 2, 5]) == 0.75
    assert C.hub_share([None]) is None


def test_tertiles_and_stratified_auroc():
    cuts = C.tertile_cuts([1, 2, 3, 4, 5, 6])
    assert [C.tertile(L, cuts) for L in (1, 2, 3, 4, 5, 6)] == [0, 0, 1, 1, 2, 2]
    # long P vs short T separate on length alone; within bins the score is tied -> 0.5
    pos = [(1.0, 6), (1.0, 5), (0.0, 1)]
    neg = [(1.0, 6), (0.0, 1), (0.0, 2)]
    a = C.strat_auroc(pos, neg, cuts)
    # bin0: pos [0.0] vs neg [0.0, 0.0] -> 0.5 (2 pairs); bin2: pos [1, 1] vs neg [1] -> 0.5 (2 pairs)
    assert a == pytest.approx(0.5)
    assert C.strat_auroc([(1.0, 1)], [(0.0, 6)], cuts) is None    # no bin holds both


def test_spearman():
    assert C.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert C.spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    assert C.spearman([1, 1, 1], [1, 2, 3]) is None
    assert C.spearman([1, 2], [1, 2]) is None


def test_donor_deterministic_and_target_disjoint():
    rows = [{"text": "a", "targets": [1]}, {"text": "b", "targets": [1]}, {"text": "c", "targets": [2]},
            {"text": "d", "targets": []}, {"text": "d", "targets": []}]
    for i in range(3):
        d1, d2 = C.donor_of(rows, 0, 200), C.donor_of(rows, 0, 200)
        assert d1 == d2 and d1 in ("c", "d")          # never "b" (shares target 1), never itself
    assert C.donor_of([{"text": "a", "targets": [1]}], 0, 1) is None


def test_any_three_valued():
    assert C._any(False, True) is True and C._any(None, True) is True
    assert C._any(None, False) is None and C._any(False, False) is False


# ================================================================ the ladder on synthetic homes
def test_pass_on_the_designed_home():
    ev = C.evaluate(homes12())
    m = ev["primary"]
    assert m["ID-P"]["rate"] == 1.0 and m["ID-E"]["rate"] == 1.0
    assert m["SHAM-ID"]["rate"] == 0.0 and m["SHUF-ID"]["rate"] == 0.0
    assert m["auroc"]["lam"]["PvU"] == 1.0 and m["best_s0"]["PvU"] == 0.5
    assert m["auroc"]["L_free"]["PvU"] == pytest.approx(0.5, abs=0.1)
    assert m["tert"]["PvTp"] == 1.0 and m["tert"]["PvTa"] == 1.0
    assert m["recency"] == pytest.approx(0.0)
    assert m["hub_homes"] == 0 and m["home_PvU_ok"] == 12
    assert ev["verdict"] == "PASS", ev["lines"]
    assert m["ID-P"]["per_home"][200] == {"hits": 8, "n": 8, "n_eps": N_EPS}


def test_recency_flag():
    days = [1, 2, 2, 2, 2, 2, 2, 2, 2, 4]           # rho 1.0 on the counts
    ev = C.evaluate(homes12(days=days))
    assert ev["verdict"] == "PASS (recency flag: S0b held)"


def test_home_set_undefined():
    ev = C.evaluate(homes12()[:11])
    assert ev["verdict"].startswith(C.UNDEF) and "PASS" in ev["verdict"] and ev["ladder_verdict"] == "PASS"


def test_smoke_fail_p0_and_pcr_edge():
    hs = homes12()
    hs[3]["texts"]["u1"]["p0"] = False
    assert C.evaluate(hs)["verdict"] == "SMOKE-FAIL"
    assert C.evaluate(homes12(pcr_hits=9))["verdict"] == "PASS"            # 0.90 is the bar (inclusive)
    assert C.evaluate(homes12(pcr_hits=8))["verdict"] == "SMOKE-FAIL"


def test_instrument_fail_then_fallback_once():
    hs = homes12(p_j=0)                                                   # primary j* = the hub on every P row
    for h in hs:
        for t, r in h["texts"].items():                                    # the rank read names the targets
            if t.startswith("p"):
                r["c"]["rank"] = onehot(int(t.lstrip("p")))
    ev = C.evaluate(hs)
    assert ev["primary"]["ID-P"]["rate"] == 0.0
    assert ev["verdict"] == "INSTRUMENT-FAIL -> fallback (rank-unit read): PASS"
    ev2 = C.evaluate(homes12(p_j=0))                                       # rank read fails identity too: final
    assert ev2["verdict"] == ("INSTRUMENT-FAIL -> fallback (rank-unit read): INSTRUMENT-FAIL"
                              " [final INSTRUMENT-FAIL: no verdict on the mechanism]")
    hs3 = homes12(p_j=0)                                                   # fallback smoke fails: final, registered
    for h in hs3:
        h["pcr"]["rank"] = [False] * N_EPS
    assert C.evaluate(hs3)["verdict"] == ("INSTRUMENT-FAIL -> fallback (rank-unit read): SMOKE-FAIL"
                                          " [final INSTRUMENT-FAIL: no verdict on the mechanism]")


def base_m():
    return C.metrics(homes12())


def test_identity_bar_edges():
    m = base_m()
    m["ID-P"].update(rate=0.30, bar=0.30)
    assert C.identity(m)[0] is True
    m["ID-P"]["rate"] = 0.2999
    assert C.identity(m)[0] is False
    m["ID-P"].update(rate=0.5, bar=None)
    assert C.identity(m)[0] is None
    # bar = max(3 x chance, 0.30): chance 1/5 -> 0.60
    t = C._id([{"cls": "P", "targets": [1], "j": 1, "_chance": 0.2}], "P")
    assert max(C.ID_CHANCE_X * t[2], C.ID_MIN) == pytest.approx(0.6)


@pytest.mark.parametrize("field,val,kill", [
    ("shuf", 0.90, True), ("shuf", 0.89, False),           # real 1.0: shuffled within 0.10 kills (inclusive)
    ("sham", 0.95, True), ("sham", 0.94, False),
    ("hub", 6, True), ("hub", 5, False),
    ("s0", 0.95, True), ("s0", 0.94, False),               # lambda 1.0: best S0 within 0.05 kills
    ("tert", 0.5999, True), ("tert", 0.60, False),
    ("len", 1.0, True), ("len", 0.999, False),
])
def test_each_kill_and_edge(field, val, kill):
    m = base_m()
    if field == "shuf":
        m["SHUF-ID"]["rate"] = val
        key = "shuffled-D"
    elif field == "sham":
        m["SHAM-ID"]["rate"] = val
        key = "SHAM-ID"
    elif field == "hub":
        m["hub_homes"] = val
        key = "hub"
    elif field == "s0":
        m["best_s0"]["PvT"] = val
        key = "S0 familiarity"
    elif field == "tert":
        m["tert"]["PvT"] = val
        key = "P vs T tertiles"
    else:
        m["auroc"]["L_free"]["PvU"] = val
        key = "length-only"
    k = C.kills(m)
    assert k[key] is kill
    v = C.ladder(m)[0]
    assert v.startswith("KILL") == kill
    if kill:
        assert key in v


@pytest.mark.parametrize("mut,verdict", [
    (lambda m: m["auroc"]["lam"].update(PvU=0.7999), "BETWEEN"),
    (lambda m: m["auroc"]["lam"].update(PvU=0.80), "PASS"),
    (lambda m: m.update(home_PvU_ok=8), "BETWEEN"),
    (lambda m: m["auroc"]["lam"].update({"P'vU": 0.7499}), "BETWEEN"),
    (lambda m: m["tert"].update(PvTa=0.6999), "BETWEEN"),
    (lambda m: m["SHAM-ID"].update(rate=0.85), "PASS"),            # real - 0.15 (inclusive)
    (lambda m: m["SHAM-ID"].update(rate=0.86), "BETWEEN"),         # not a kill (> 0.05 below), not a pass
    (lambda m: m["auroc"]["R"].update(PvT=0.91), "BETWEEN"),       # lambda - R = 0.09
    (lambda m: m["auroc"]["R"].update(PvT=0.09), "BETWEEN"),       # R inverted: orientation-free 0.91 (gated)
    (lambda m: m["auroc"]["R"].update(PvT=0.10), "PASS"),          # orientation-free 0.90: margin 0.10 (inclusive)
    (lambda m: m["best_s0_complete"].update(PvU=False), C.UNDEF),  # an S0 score undefined: no PASS
    (lambda m: m["tert"].update(PvTa=None), C.UNDEF),
    (lambda m: m.update(recency=None), C.UNDEF),
])
def test_pass_edges(mut, verdict):
    m = base_m()
    mut(m)
    assert C.ladder(m)[0] == verdict


def test_a_kill_wins_over_undefined():
    m = base_m()
    m["tert"]["PvTa"] = None
    m["SHUF-ID"]["rate"] = 1.0
    assert C.ladder(m)[0].startswith("KILL")


def test_hub_kill_undefined_when_homes_missing():
    m = base_m()
    m["hub"] = {s: (0.9 if i < 5 else None) for i, s in enumerate(C.EXPECTED_SEEDS)}
    m["hub_homes"] = 5
    assert C.kills(m)["hub"] is None


def test_shuffled_and_sham_and_hub_from_rows():
    hs = homes12()
    h = hs[0]
    # every P row's sham j* := its own target -> SHAM-ID 1.0 (a kill); a hub of P rows -> share 1.0
    for t, r in h["texts"].items():
        if t.startswith("p") and not t.startswith("pp"):
            r["c"]["sham"] = onehot(int(t[1:]))
    d = C.home_rows(h)
    p = [r for r in d["rows"] if r["cls"] == "P"]
    assert all(r["j_sham"] in r["targets"] for r in p)
    assert all(r["j_shuf"] is not None and r["j_shuf"] not in r["targets"] for r in p)
    assert d["hub"] == 0 and d["n_dreams"] == 48
    m = C.metrics([h])
    assert m["SHAM-ID"]["rate"] == 1.0 and m["SHUF-ID"]["rate"] == 0.0
    h2 = fake_home(200, p_j=4)
    assert C.metrics([h2])["hub"][200] == 1.0


def test_s0_gate_orientation_free():
    """Review fix: an inverted S0 score (e.g. max-sim on verbatim Tp) counts at its best direction."""
    hs = homes12()
    for h in hs:                     # max-sim: P 0.9, T 1.0 -> raw P vs T AUROC 0, orientation-free 1.0
        for t, r in h["texts"].items():
            if t.startswith("t"):
                r["s"] = [1.0] + r["s"][1:]
    m = C.metrics(hs)
    assert m["auroc"]["maxsim"]["PvT"] < 0.5 and m["best_s0"]["PvT"] >= 0.9
    assert m["best_s0_raw"]["PvT"] < m["best_s0"]["PvT"]
    assert C.kills(m)["S0 familiarity"] is True


def test_dream_short_no_label_hub_and_s0_undefined():
    """Review fix: < 48 usable dreams -> no hub (no fallback to the labelled rows' j*), hub rank undefined, S0 bars
    UNDEFINED unless a KILL stands on max-sim / margin alone."""
    d = C.home_rows(fake_home(200, n_dreams=47))
    assert d["hub"] is None and all(r["hubrank"] is None for r in d["rows"])
    hs = homes12()
    hs[5] = fake_home(205, n_dreams=47)
    ev = C.evaluate(hs)
    m = ev["primary"]
    assert m["dream_short"] == [205] and m["auroc"]["hubrank"]["PvU"] is None
    assert m["best_s0_complete"]["PvU"] is False
    assert ev["verdict"] == C.UNDEF and any("dream n < 48" in x for x in ev["lines"])
    m["best_s0"]["PvT"] = 0.96          # max-sim / margin alone within 0.05 of lambda: the KILL stands
    assert C.kills(m)["S0 familiarity"] is True


def test_identity_lines_print_untargeted():
    m = base_m()
    assert m["untargeted"]["P"] == 0
    assert any("rows without a target not scored" in x for x in C.identity(m)[1])


def test_dream_ecdf_needs_48():
    d = C.home_rows(fake_home(200, n_dreams=47))
    assert all(r["g"] is None for r in d["rows"])
    d = C.home_rows(fake_home(200, n_dreams=48))
    assert all(r["g"] is not None for r in d["rows"])


# ================================================================ indices on synthetic tensors
def test_index_names_planted_episode_and_skips_zero_layers():
    torch = pytest.importorskip("torch")
    g = torch.Generator().manual_seed(0)
    deltas = [[torch.randn(2, 4, 4, generator=g) for _ in range(3)] for _ in range(6)]
    idx = C.Index(deltas)
    mu = [torch.stack([d[l] for d in deltas]).mean(0) for l in range(3)]
    D = [2.0 * (deltas[3][l] - mu[l]) for l in range(3)]
    D[1] = torch.zeros(2, 4, 4)                                           # a zero layer is skipped, not NaN
    c = idx.c(D)
    assert C.argmax(c) == 3 and c[3] == pytest.approx(1.0, abs=1e-5)
    assert idx.c([torch.zeros(2, 4, 4)] * 3) is None
    sig = C.SigIndex([torch.randn(8, generator=g) for _ in range(5)])
    u = sig.U[2] * 3.0 + sig.mu
    assert C.argmax(sig.c(u)) == 2


def test_sims_from_key_matches_hippocampus_formula():
    torch = pytest.importorskip("torch")
    from brain.hippocampus import Hippocampus
    g = torch.Generator().manual_seed(1)
    keys = torch.randn(5, 16, generator=g)
    q = torch.randn(16, generator=g)

    class Cx:
        def read(self, text, base):
            return None, ["x", q]

        def matrix_delta(self, st, base):
            return st

        @staticmethod
        def key_of(d):
            return d[1]
    h = Hippocampus()
    for k in keys:
        h.episodes.append(type("E", (), {"key": k})())
    assert torch.equal(h.similarities(Cx(), None, "t"), C.sims_from_key(keys, q))


# ================================================================ material
HOMES = sorted(glob.glob(C.HOME_GLOB))


def test_weekly_u_prompts():
    if not all(os.path.exists(os.path.join(C.TRANSCRIPTS, C.WEEKLY_FMT.format(s))) for s in C.WEEKLY_SEEDS):
        pytest.skip("12-08 weekly OFF transcripts not on disk")
    assert C.weekly_u() == ["How are you feeling today?", "Tell me a short story about a fox who gets lost.",
                            "Tell me something you find interesting."]


@pytest.mark.skipif(not HOMES, reason="banked B* homes not on disk")
def test_build_sets_deterministic_and_well_formed():
    a, b = C.build_sets(HOMES[0]), C.build_sets(HOMES[0])
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    from brain.eval import life as LIFE
    rows = a["rows"]
    P = [r for r in rows if r["cls"] == "P"]
    assert len(P) == 8 and all(r["targets"] for r in P)
    Pp = [r for r in rows if r["cls"] == "P'"]
    assert [r["text"] for r in Pp] == [LIFE.LB.ALL[r["item"]].reworded for r in P]
    assert [r["targets"] for r in Pp] == [r["targets"] for r in P]
    U = [r["text"] for r in rows if r["cls"] == "U"]
    assert set(C.weekly_u()) <= set(U) and len(U) == 10
    Ta = [r for r in rows if r["cls"] == "Ta"]
    Tp = [r for r in rows if r["cls"] == "Tp"]
    assert len(Ta) == len(Tp) == sum(1 for r in P if LIFE.LB.ALL[r["item"]].telling)
    assert not any(t["text"] in e for t in Ta for e in a["ep_text"])
    assert len({t["item"] for t in Ta}) == len(Ta)                         # without replacement
    E = [r for r in rows if r["cls"] == "E"]
    assert all(r["targets"] for r in E) or a["missing"]["E_no_source"]
    assert len(a["ep_day"]) == a["n_eps"] and min(a["ep_day"]) == 1


# ================================================================ 0.1B CPU fixture (plumbing, not a read)
SMOKE_HOME = os.path.join(C.ROOT, "_scratch", "ermr", "smoke_life", "run", "work", "bstarB_s7", "trunk")
SMOKE_BANK = os.path.join(C.ROOT, "_scratch", "ermr", "smoke_life", "banked")
WORK = os.path.join(C.ROOT, "_scratch", "crl", "test_work")


def _have_01b():
    from brain.cortex import MODEL_DIR
    return os.path.exists(SMOKE_HOME) and any("0.1b" in f for f in os.listdir(MODEL_DIR)) if os.path.isdir(MODEL_DIR) \
        else False


@pytest.fixture(scope="module")
def cortex01():
    if not _have_01b():
        pytest.skip("0.1B model or the s7 smoke home not on disk")
    import torch
    was = torch.is_grad_enabled()
    torch.set_grad_enabled(False)
    from brain.cortex import Cortex
    yield Cortex("0.1b", device="cpu")
    torch.set_grad_enabled(was)   # restored: a later module (tests/test_plastic_cortex.py) needs autograd on


def test_reader_p0_sham_and_wrapper_on_01b(cortex01):
    import shutil
    import tempfile
    import torch
    from brain import clock
    from brain.brain import Brain
    os.makedirs(WORK, exist_ok=True)
    w = tempfile.mkdtemp(dir=WORK)
    cp = os.path.join(w, "h")
    shutil.copytree(SMOKE_HOME, cp)
    meta = json.load(open(os.path.join(cp, "meta.json")))
    clock.set(lambda: meta["last_sleep"])
    b = rd = None
    try:
        b = Brain(cp, cortex=cortex01, sleep_on_restart=False, lock=False, sleep_seed=7)
        p = b.cortex.plastic
        ids = b.cortex.pipe.encode("User: What is my cat called?\n\n")
        st = [s.to(p.z["emb.weight"].dtype) for s in b.base]
        ref, _ = p(ids, st)
        B0 = {(n, s): getattr(p, n)[s].detach().clone() for n in ("B_k", "B_v") for s in p.B_k}
        rd = C.Reader(b)
        lg, _, sig = rd.fwd(ids, b.base, True, capture=True)
        assert torch.equal(lg, ref)                                       # the capture wrapper is numerically inert
        assert sig is not None and sig.numel() == (p.L - 1) * 2 * p.rank
        eps = b.hippocampus.episodes
        re_d, sigs = [], []
        for e in eps:
            _, s1, sg = rd.fwd(rd.pipe.encode(f"{e.text}\n\n"), rd.base, True, g=0.0, capture=True)
            re_d.append(rd.deep_of(s1, rd.base))
            sigs.append(sg)
        idx = {"re": C.Index(re_d), "orig": C.Index([[e.delta[3 * l + 1].float() for l in rd.deep] for e in eps]),
               "rank": C.SigIndex(sigs)}
        keys = torch.stack([e.key for e in eps]).float()
        check = []
        r = C.read_text(rd, "What is my cat called?", idx, C.make_sham(p, 7), keys, check)
        assert r["p0"] is True and check == [True]
        assert all(torch.equal(getattr(p, n)[s], v) for (n, s), v in B0.items())
        assert len(r["s"]) == len(eps) and all(len(r["c"][k]) == len(eps) for k in r["c"])
        assert r["s_diff"] < 1e-5
        assert p.enabled is True and p.expr_gain is None
    finally:
        if rd is not None:
            rd.close()
        clock.set(None)
        if b is not None:
            assert "_cmix" not in b.cortex.plastic.__dict__
            b.release()
        shutil.rmtree(w, ignore_errors=True)


def test_run_home_smoke_and_reader_on_01b(cortex01):
    res = C.run_home(SMOKE_HOME, cortex01, WORK, n_dreams=4, smoke=True, banked_dir=SMOKE_BANK, log=lambda *a: None)
    assert res["sham_restore_ok"] is True
    assert all(t["p0"] for t in res["texts"].values()) and res["p0_dev_max"] == 0.0
    assert all(d.get("p0", True) for d in res["dreams"])
    assert len(res["pcr"]["re"]) == 4
    h = json.loads(json.dumps(res))                                       # the JSON round trip the reader sees
    d = C.home_rows(h)
    P = [r for r in d["rows"] if r["cls"] == "P"]
    assert len(P) == 2 and all("j_shuf" in r for r in P)
    m = C.metrics([h])
    assert m["p0"]["fail"] == 0 and m["hub"][7] is not None
    ev = C.evaluate([h])
    assert ev["verdict"].startswith(C.UNDEF)                               # one home: never a verdict
