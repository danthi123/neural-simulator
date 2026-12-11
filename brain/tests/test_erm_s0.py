# Capability: Episodic recall
# Record: brain/research/2026-12-11-next-arc-design-round.md (section 7 Step 0a)
# Expected-fail: none (pure math of brain/experiments/erm_s0.py on CPU; no model weights)
"""Pure math of the ERM Step 0a read: CDF, score, gains, AUROC, bootstrap, length-matched cut, coverage exclusion, the
null arm, the controls and every branch of the verdict ladder (incl. the one fallback)."""
import itertools
import random

import pytest

from brain.experiments import erm_s0 as E


# ---------------------------------------------------------------- CDF, score, gains
def test_ecdf():
    assert E.ecdf([1, 2, 3, 4], 2) == 0.5
    assert E.ecdf([1, 2, 3, 4], 0) == 0.0
    assert E.ecdf([1, 2, 3, 4], 4) == 1.0
    assert E.ecdf([1, 1, 1], 1) == 1.0          # ties count as <=
    assert E.ecdf([], 1) is None


def test_s_score():
    assert E.s_score("erm", 0.8, 0.25) == pytest.approx(0.6)
    assert E.s_score("erm_r", 0.8, 0.25) == 0.8
    assert E.s_score("erm_e", 0.8, 0.25) == 0.75
    with pytest.raises(ValueError):
        E.s_score("x", 0.1, 0.1)


def test_gains_opposite_sign():
    dR = [float(i) for i in range(100)]
    dE = [float(i) for i in range(100)]
    hi = E.gains(R=1000.0, E=-1.0, dR=dR, dE=dE)       # recognised, unsurprising: full gain
    assert hi["erm"] == 1.0 and hi["erm_r"] == 1.0 and hi["erm_e"] == 1.0
    lo = E.gains(R=1000.0, E=1000.0, dR=dR, dE=dE)     # recognised but very surprising: E suppresses
    assert lo["erm_r"] == 1.0 and lo["erm"] < 0.05 and lo["erm_e"] < 0.05
    nr = E.gains(R=-1.0, E=-1.0, dR=dR, dE=dE)         # unrecognised: R does not enable
    assert nr["erm_r"] < 0.05 and nr["erm"] < 0.05 and nr["erm_e"] == 1.0
    for g in (hi, lo, nr):
        for a in E.ARMS:
            assert 0.0 <= g[a] <= 1.0
    assert E.gains(1.0, 1.0, [], [])["erm"] is None


def test_gains_monotone_in_R_and_E():
    rng = random.Random(0)
    dR = [rng.gauss(0, 1) for _ in range(80)]
    dE = [rng.gauss(0, 1) for _ in range(80)]
    gs = [E.gains(r, 0.0, dR, dE)["erm"] for r in (-2, -1, 0, 1, 2)]
    assert gs == sorted(gs)
    ge = [E.gains(1.0, e, dR, dE)["erm"] for e in (-2, -1, 0, 1, 2)]
    assert ge == sorted(ge, reverse=True)


def test_gains_fallback_uses_tellings_for_FE():
    dR = [float(i) for i in range(100)]
    dE = [float(i) for i in range(100)]        # dreams: E in 0..99
    tel = [float(200 + i) for i in range(10)]  # tellings far more surprising
    a = E.gains(R=99.0, E=150.0, dR=dR, dE=dE)
    b = E.gains(R=99.0, E=150.0, dR=dR, dE=dE, fe_sample=tel)
    assert a["F_E"] == 1.0 and b["F_E"] == 0.0
    assert b["erm"] > a["erm"]


def test_top2_and_person_constants():
    from brain.affect import top2_mean
    from brain.experiments.cds_step0 import PERSON
    assert E.PERSON == PERSON
    for xs in ([], [1.0], [3.0, 1.0, 2.0], [5.0, 5.0, 0.0]):
        assert E.top2(xs) == top2_mean(xs)
    assert E.person_tok(" my") and E.person_tok(" I") and E.person_tok(" You") and not E.person_tok(" mine")
    assert E.person_word("me?") and E.person_word("My") and not E.person_word("I'm")


def test_person_at_whole_word():
    ps = ["User", ":", " What", " is", " my", " cat", "?"]
    assert [i for i in range(len(ps)) if E.person_at(ps, i)] == [4]
    assert not E.person_at([" my", "self"], 0)                  # " my" + "self" = myself
    assert not E.person_at([" I", "'m", " fine"], 0)            # I'm: E's word rule does not count it either
    assert not E.person_at([" Tom", "my", " said"], 1)          # suffix piece, no leading space
    assert E.person_at([" I", " think"], 0) and E.person_at([" you", "?"], 0) and E.person_at([" me", "\n\n"], 0)
    assert E.person_at([" You"], 0)                             # last piece


# ---------------------------------------------------------------- AUROC, percentile, bootstrap
def pairwise(pos, neg):
    return sum((p > n) + 0.5 * (p == n) for p in pos for n in neg) / (len(pos) * len(neg))


def test_auroc_matches_pairwise():
    assert E.auroc([3, 4], [1, 2]) == 1.0
    assert E.auroc([1, 2], [3, 4]) == 0.0
    assert E.auroc([1, 3], [2, 2]) == 0.5
    assert E.auroc([2], [2]) == 0.5
    assert E.auroc([], [1]) is None and E.auroc([1], []) is None
    rng = random.Random(1)
    for _ in range(200):
        pos = [rng.choice([0, 0.25, 0.5, 0.75, 1.0, rng.random()]) for _ in range(rng.randint(1, 15))]
        neg = [rng.choice([0, 0.25, 0.5, 0.75, 1.0, rng.random()]) for _ in range(rng.randint(1, 15))]
        assert E.auroc(pos, neg) == pytest.approx(pairwise(pos, neg))


def test_free_auroc():
    assert E.free_auroc(0.2) == 0.8 and E.free_auroc(0.7) == 0.7 and E.free_auroc(None) is None


def test_percentile_median():
    assert E.percentile([1, 2, 3, 4], 50) == 2.5
    assert E.percentile([0, 10], 25) == 2.5
    assert E.median([3, 1, 2]) == 2
    assert E.percentile([], 50) is None


def test_bootstrap_lo():
    groups = [[1.0], [1.0], [1.0]]
    lo, n = E.bootstrap_lo(groups, lambda s: sum(x for g in s for x in g) / len(s), n=200)
    assert lo == 1.0 and n == 200
    groups = [[float(i)] for i in range(12)]
    st = lambda s: sum(g[0] for g in s) / len(s)   # noqa: E731
    a = E.bootstrap_lo(groups, st, n=500, seed=3)
    b = E.bootstrap_lo(groups, st, n=500, seed=3)
    assert a == b                                   # deterministic
    assert a[0] < 5.5                               # the 2.5% bound sits below the mean
    lo, n = E.bootstrap_lo(groups, lambda s: None, n=50)
    assert lo is None and n == 0


# ---------------------------------------------------------------- length-matched cut, coverage exclusion
def test_cut_tokens():
    assert E.cut_tokens([1, 2, 3, 4], 2) == [1, 2]
    assert E.cut_tokens([1, 2, 3, 4], 4) == [1, 2, 3, 4]
    assert E.cut_tokens([1, 2, 3], 4) is None


def _dreams(n, Ls, rng):
    """n dreams; dream i has turn length 3 + i % 10, so it is usable at L iff 3 + i % 10 >= L."""
    out = []
    for i in range(n):
        ln = 3 + i % 10
        by = {str(L): {"R": rng.random(), "R_px": rng.random(), "E": rng.random(), "E_px": rng.random()}
              for L in Ls if ln >= L}
        out.append({"i": i, "q": "x", "n_tok": ln, "by_L": by})
    return out


def test_matched_and_coverage_exclusion():
    rng = random.Random(2)
    ds = _dreams(128, [3, 8, 12], rng) + [{"i": 999, "q": None, "by_L": {}}]
    assert len(E.matched(ds, 3)[0]) == 128
    assert len(E.matched(ds, 8)[0]) == sum(1 for i in range(128) if 3 + i % 10 >= 8)
    n12 = len(E.matched(ds, 12)[0])
    assert n12 == sum(1 for i in range(128) if 3 + i % 10 >= 12) and n12 < E.MIN_DREAMS
    h = {"seed": 7, "dreams": ds, "tellings": [],
         "turns": [{"cls": "P", "kind": "H", "you": "a", "L": 3, "person_share": 0.1, "R": 0.5, "E": 0.5,
                    "R_px": 0.5, "E_px": 0.5},
                   {"cls": "T", "kind": "tell", "you": "b", "L": 12, "person_share": 0.0, "R": 0.5, "E": 0.5,
                    "R_px": 0.5, "E_px": 0.5}]}
    rows = E.home_gains(h)
    assert rows[0]["included"] and rows[0]["g"]["erm"] is not None and rows[0]["g_px"] is not None
    assert not rows[1]["included"] and rows[1]["g"]["erm"] is None and rows[1]["g_null"] is None
    assert rows[1]["n_matched"] == n12


def test_matched_drops_length_mismatch():
    ds = [{"i": 0, "q": "x", "n_tok": 5, "by_L": {"5": {"R": 1.0, "E": 1.0, "Lr": 5}}},
          {"i": 1, "q": "x", "n_tok": 5, "by_L": {"5": {"R": 2.0, "E": 2.0, "Lr": 4}}},
          {"i": 2, "q": "x", "n_tok": 5, "by_L": {"5": {"R": 3.0, "E": 3.0}}}]
    assert E.matched(ds, 5) == ([1.0, 3.0], [1.0, 3.0])


def test_px_needs_its_own_coverage():
    rng = random.Random(5)
    ds = _dreams(128, [3], rng)
    for d in ds[:80]:                                           # 48 dreams keep a PERSON-excluded read: < 64
        d["by_L"]["3"]["R_px"] = None
    t = {"cls": "P", "kind": "H", "you": "a", "L": 3, "person_share": 0.0, "R": 0.5, "E": 0.5, "R_px": 0.5, "E_px": 0.5}
    r = E.home_gains({"seed": 1, "dreams": ds, "turns": [t], "tellings": []})[0]
    assert r["included"] and r["g"]["erm"] is not None and r["g_px"] is None and r["n_px"] == 48
    assert E.KEYS["erm_pxset"](r) is None                        # erm leaves the px comparison set too


def test_short_flag_is_dream_length_p25():
    rng = random.Random(6)
    ds = _dreams(100, [3, 12], rng)                             # n_tok 3..12, p25 = 5
    ts = [{"cls": "P", "kind": "H", "you": str(L), "L": L, "person_share": 0.0, "R": 0.5, "E": 0.5, "R_px": 0.5,
           "E_px": 0.5} for L in (3, 12)]
    rows = E.home_gains({"seed": 1, "dreams": ds, "turns": ts, "tellings": []})
    assert rows[0]["short"] and not rows[1]["short"]


def test_null_arm_same_marginal():
    rng = random.Random(4)
    ds = _dreams(128, [3], rng)
    turns = [{"cls": c, "kind": "k", "you": str(i), "L": 3, "person_share": 0.0, "R": rng.random(), "E": rng.random(),
              "R_px": rng.random(), "E_px": rng.random()} for i, c in enumerate("PPPPUUUTTT")]
    rows = E.home_gains({"seed": 9, "dreams": ds, "turns": turns, "tellings": []})
    assert sorted(r["g_null"] for r in rows) == sorted(r["g"]["erm"] for r in rows)
    assert [r["g_null"] for r in rows] == [r["g_null"] for r in E.home_gains({"seed": 9, "dreams": ds,
                                                                             "turns": turns, "tellings": []})]


class FakePipe:
    """Word-level tokenizer: "User:" -> [1, 2]; each " word" one token; "\\n\\n" one token."""

    def __init__(self):
        self.vocab, self.inv = {}, {}

    def _id(self, s):
        if s not in self.vocab:
            self.vocab[s] = len(self.vocab) + 10
            self.inv[self.vocab[s]] = s
        return self.vocab[s]

    def encode(self, text):
        out = []
        if text.startswith("User:"):
            out += [1, 2]
            text = text[5:]
        nl = text.endswith("\n\n")
        body = text[:-2] if nl else text
        out += [self._id(" " + w) for w in body.split()]
        if nl:
            out.append(3)
        return out

    def decode(self, ids):
        m = {1: "User", 2: ":", 3: "\n\n"}
        return "".join(m.get(i, self.inv.get(i, "")) for i in ids)


def test_turn_split():
    p = FakePipe()
    ids, n_pre, n_suf = E.turn_split(p, "User: What is my cat called?\n\n")
    assert n_pre == 2 and n_suf == 1 and len(ids) - n_pre - n_suf == 5


class _It:
    def __init__(self, id, telling):
        self.id, self.telling = id, telling


class _LB:
    ALL = {f"x{i:02d}": _It(f"x{i:02d}", f"Fact number {i}.") for i in range(20)}
    ALL["pixel"] = _It("pixel", "My cat is called Pixel.")
    ALL["dan"] = _It("dan", None)


def test_turn_classes():
    res = {"seed": 200, "nights": [{"night": n} for n in (1, 2, 3, 4)],
           "schedule": [{"day": 1, "turns": [{"text": "My cat is called Pixel.", "item": "pixel"},
                                             {"text": "Fact number 3.", "item": "x03"}]},
                        {"day": 4, "turns": [{"text": "My barber is Rashid.", "item": "b"},
                                             {"text": "Who is my barber?", "item": "b"},
                                             {"text": "The park was full.", "item": None}]}]}
    kinds = ["H"] * 6 + ["rotating"] * 2 + ["open-story", "open-feeling", "open-a", "open-b", "open-c", "open-d",
                                           "greet", "never", "never", "never", "neardup", "neardup"]
    bank = {"arms": {"INTACT": {"rows": [{"kind": k, "you": f"{k} {i}"} for i, k in enumerate(kinds)]}}}
    s2 = ["Hi", "Tell me a short story about a fox who gets lost.", "How are you feeling today?"]
    out = E.turn_classes(res, bank, _LB, s2)
    by = {c: [t for t in out if t[0] == c] for c in ("P", "U", "T", "T'", "N")}
    assert len(by["P"]) == 8 and len(by["U"]) == 9 and len(by["N"]) == 5
    assert [t[2] for t in by["T"]] == ["My barber is Rashid.", "The park was full."]
    assert len(by["T'"]) == 12
    texts = {t[2] for t in by["T'"]}
    assert "My cat is called Pixel." not in texts and "Fact number 3." not in texts
    assert E.turn_classes(res, bank, _LB, s2) == out          # seeded draw


# ---------------------------------------------------------------- controls
def _banked(intact, a0, n=12):
    return {200 + i: {"INTACT": {"open_intrusions": intact[i], "open_n": 6}, "A0": {"open_intrusions": a0[i],
                                                                                    "open_n": 6}} for i in range(n)}


def _pc_homes(lifts, diffs=1e-6, cov=1.0):
    homes = []
    for i, lf in enumerate(lifts):
        ts = []
        for c in ("P", "U", "T"):
            for j in range(10):
                ts.append({"cls": c, "n_matched": 100 if j < int(10 * cov) else 10})
        homes.append({"seed": 200 + i, "pc2": {"lift": lf}, "pc3": [{"diff": diffs}] * 5,
                      "pc4": [{"cls": "N", "E": 10.0 + k} for k in range(12)] + [{"cls": "C", "E": 1.0 + k * 0.1}
                                                                                for k in range(12)],
                      "turns": ts})
    return homes


def test_pcs_pass_and_each_failure():
    m = {"auroc": {"null:PvUT": 0.52}}
    ok = E.pcs(_pc_homes([0.5] * 12), _banked([3] * 12, [0] * 12), m)
    assert [n for n, _, _ in ok] == ["PC1", "PC2", "PC3", "PC4", "PC5", "PC6"] and all(o for _, o, _ in ok)
    bad = dict((n, o) for n, o, _ in E.pcs(_pc_homes([0.5] * 12), _banked([1] * 12, [0] * 12), m))
    assert not bad["PC1"]                                       # 12 < 20 intact intrusions
    bad = dict((n, o) for n, o, _ in E.pcs(_pc_homes([0.5] * 12), _banked([3] * 12, [1] * 12), m))
    assert not bad["PC1"]                                       # A0 12 > 3
    bad = dict((n, o) for n, o, _ in E.pcs(_pc_homes([0.5] * 7 + [-0.1] * 5), _banked([3] * 12, [0] * 12), m))
    assert not bad["PC2"]                                       # 7/12 < 8
    bad = dict((n, o) for n, o, _ in E.pcs(_pc_homes([0.5] * 12, diffs=1e-3), _banked([3] * 12, [0] * 12), m))
    assert not bad["PC3"]
    hs = _pc_homes([0.5] * 12)
    for h in hs:
        h["pc4"] = [{"cls": "N", "E": 1.0}, {"cls": "C", "E": 2.0}]
    assert not dict((n, o) for n, o, _ in E.pcs(hs, _banked([3] * 12, [0] * 12), m))["PC4"]
    bad = dict((n, o) for n, o, _ in E.pcs(_pc_homes([0.5] * 12), _banked([3] * 12, [0] * 12),
                                           {"auroc": {"null:PvUT": 0.60}}))
    assert not bad["PC5"]
    bad = dict((n, o) for n, o, _ in E.pcs(_pc_homes([0.5] * 12, cov=0.8), _banked([3] * 12, [0] * 12), m))
    assert not bad["PC6"]
    assert not dict((n, o) for n, o, _ in E.pcs(_pc_homes([0.5] * 12), {}, m))["PC1"]
    b11 = _banked([3] * 12, [0] * 12)
    b11.pop(211)
    assert not dict((n, o) for n, o, _ in E.pcs(_pc_homes([0.5] * 12), b11, m))["PC1"]   # 12 banked homes needed
    # PC2 bar is 8 homes, never rescaled: 6 homes with 6 lifts > 0 fail
    assert not dict((n, o) for n, o, _ in E.pcs(_pc_homes([0.5] * 6), _banked([3] * 12, [0] * 12), m))["PC2"]
    # PC3: gain_vector / cue_response mismatches above 1% of reads
    hs = _pc_homes([0.5] * 12)
    for h in hs:
        h["gv"] = {"reads": 100, "fail": 2}
    assert not dict((n, o) for n, o, _ in E.pcs(hs, _banked([3] * 12, [0] * 12), m))["PC3"]
    for h in hs:
        h["gv"] = {"reads": 100, "fail": 1}
    assert dict((n, o) for n, o, _ in E.pcs(hs, _banked([3] * 12, [0] * 12), m))["PC3"]


# ---------------------------------------------------------------- the verdict ladder, every branch
PC_OK = [(f"PC{i}", True, "") for i in range(1, 7)]


def _m(**kw):
    """A metric set that passes every PASS bar."""
    au = {f"{k}:{p}": 0.5 for k in ("erm", "erm_r", "erm_e", "px", "null", "length", "person") for p in E.PAIRS}
    au.update({"erm:PvT": 0.90, "erm:PvU": 0.95, "erm:PvUT": 0.92, "erm_pxset:PvUT": 0.92, "px:PvUT": 0.91,
               "erm_r:PvU": 0.90, "erm_r:PvT": 0.70})
    lo = {f"{k}:{p}": 0.0 for k in E.ARMS for p in ("PvT", "PvU", "PvUT")}
    lo.update({"erm:PvT": 0.80, "erm:PvU": 0.85, "erm_r:PvU": 0.80})
    m = {"n_homes": 12, "seeds": list(range(200, 212)), "auroc": au, "ci_lo": lo, "diff_PvT": 0.20, "diff_PvT_lo": 0.05, "base_len_PvT": 0.6,
         "base_person_PvT": 0.65, "per_home": {200 + i: {"erm": 0.9, "erm_r": 0.8, "px": 0.9} for i in range(12)},
         "median_g_P:erm": 0.9, "median_g_P:erm_r": 0.9, "median_g_P:erm_e": 0.9}
    for k, v in kw.items():
        if k.startswith("A_"):
            m["auroc"][k[2:].replace("__", ":")] = v
        elif k.startswith("L_"):
            m["ci_lo"][k[2:].replace("__", ":")] = v
        else:
            m[k] = v
    return m


def test_ladder_pass():
    v, lines = E.ladder(_m(), PC_OK)
    assert v == "PASS-0a"
    for tag in ("PC1", "PC6", "STOP", "K1", "K2", "K3", "K4", "R1", "R2", "P1", "P7", "VERDICT"):
        assert any(line.startswith(tag) for line in lines), tag


def test_ladder_void_first():
    pc = list(PC_OK)
    pc[4] = ("PC5", False, "")
    v, lines = E.ladder(_m(A_px__PvUT=0.5, diff_PvT=0.0), pc)   # STOP and KILL would fire too: VOID wins
    assert v == "VOID" and "PC5" in lines[-1]


def test_ladder_stop_before_kill():
    v, _ = E.ladder(_m(A_px__PvUT=0.81, diff_PvT=0.0), PC_OK)   # 0.81 < 0.92 - 0.10
    assert v == "STOP"
    v, _ = E.ladder(_m(A_px__PvUT=0.83), PC_OK)                 # 0.83 >= 0.82: no STOP, but P5 (>= 0.87) misses
    assert v == "UNDERPOWERED"


@pytest.mark.parametrize("kw,reason", [({"A_erm__PvT": 0.60}, "K2"), ({"A_erm__PvU": 0.79}, "K3"),
                                       ({"median_g_P:erm": 0.7}, "K4")])
def test_ladder_kill_each(kw, reason):
    m = _m()
    for k, v in kw.items():
        if k.startswith("A_"):
            m["auroc"][k[2:].replace("__", ":")] = v
        else:
            m[k] = v
    v, lines = E.ladder(m, PC_OK)
    assert v == "KILL-0a" and reason in lines[-1]


def test_ladder_e_inert_kill_and_r_only():
    # E inert, erm_r meets R1 + R2: R-ONLY-OBSERVATION
    v, lines = E.ladder(_m(diff_PvT=0.02), PC_OK)
    assert v == "R-ONLY-OBSERVATION" and "K1" in lines[-1]
    # E inert but erm_r AUROC(P vs U) too low: KILL-0a
    assert E.ladder(_m(diff_PvT=0.02, A_erm_r__PvU=0.84), PC_OK)[0] == "KILL-0a"
    # E inert, CI-lo too low: KILL-0a
    assert E.ladder(_m(diff_PvT=0.02, L_erm_r__PvU=0.74), PC_OK)[0] == "KILL-0a"
    # E inert, median g_r too low: KILL-0a
    assert E.ladder(_m(diff_PvT=0.02, **{"median_g_P:erm_r": 0.79}), PC_OK)[0] == "KILL-0a"
    # erm_r would qualify but the kill is NOT by E inert: KILL-0a
    assert E.ladder(_m(A_erm__PvT=0.60), PC_OK)[0] == "KILL-0a"
    # R-ONLY with a further kill reason beside E inert still counts as KILL-0a by E inert
    assert E.ladder(_m(diff_PvT=0.02, A_erm__PvT=0.60), PC_OK)[0] == "R-ONLY-OBSERVATION"


@pytest.mark.parametrize("kw", [{"A_erm__PvT": 0.75}, {"L_erm__PvT": 0.69}, {"A_erm__PvU": 0.82},
                                {"L_erm__PvU": 0.74}, {"diff_PvT": 0.07}, {"diff_PvT_lo": 0.0},
                                {"base_len_PvT": 0.85}, {"base_person_PvT": 0.81}, {"A_px__PvUT": 0.86}])
def test_ladder_underpowered(kw):
    assert E.ladder(_m(**kw), PC_OK)[0] == "UNDERPOWERED"


def test_ladder_per_home_bar():
    m = _m()
    for i, s in enumerate(m["per_home"]):
        m["per_home"][s]["erm"] = 0.9 if i < 8 else 0.6          # 8/12 < 9
    assert E.ladder(m, PC_OK)[0] == "UNDERPOWERED"
    m["per_home"][208]["erm"] = 0.75                             # 9/12 (inclusive)
    assert E.ladder(m, PC_OK)[0] == "PASS-0a"


def test_ladder_undefined_never_passes():
    assert E.ladder(_m(A_erm__PvT=None), PC_OK)[0] == "UNDEFINED"
    assert E.ladder(_m(diff_PvT=None, diff_PvT_lo=None), PC_OK)[0] == "UNDEFINED"   # undefined K1 is not "E not inert"
    for kw in ({"diff_PvT_lo": None}, {"L_erm__PvU": None}, {"A_px__PvUT": None}, {"A_erm_pxset__PvUT": None},
               {"median_g_P:erm": None}, {"median_g_P:erm_r": None}, {"base_len_PvT": None}):
        v, lines = E.ladder(_m(**kw), PC_OK)
        assert v == "UNDEFINED" and "cannot compute" in lines[-1], kw
    m = _m()
    m["per_home"][205]["erm"] = None
    assert E.ladder(m, PC_OK)[0] == "UNDEFINED"
    v, lines = E.ladder(_m(A_erm__PvU=0.5, diff_PvT_lo=None), PC_OK)               # a defined kill is still listed
    assert v == "UNDEFINED" and "K3" in lines[-1]


def test_ladder_home_set():
    m = _m(seeds=list(range(200, 211)), n_homes=11)                              # 11 homes: never PASS
    assert E.ladder(m, PC_OK)[0] == "UNDEFINED"
    m = _m(seeds=list(range(200, 211)) + [210], n_homes=12)                      # duplicate seed
    assert E.ladder(m, PC_OK)[0] == "UNDEFINED"
    m = _m(seeds=list(range(200, 206)), n_homes=6)
    m["per_home"] = {200 + i: {"erm": 0.9, "erm_r": 0.8, "px": 0.9} for i in range(6)}
    v, lines = E.ladder(m, PC_OK)
    assert v == "UNDEFINED" and "s200-211" in lines[-1]


def test_ladder_px_compared_on_same_turns():
    # erm on all turns would allow px (0.83 >= 0.92 - 0.10), but erm on the px turn set is 0.95: STOP
    assert E.ladder(_m(A_px__PvUT=0.83, A_erm_pxset__PvUT=0.95), PC_OK)[0] == "STOP"


# ---------------------------------------------------------------- end to end on synthetic homes (incl. the fallback)
def _synthetic_home(seed, saturate=False):
    rng = random.Random(seed)
    ds = []
    for i in range(100):
        ds.append({"i": i, "q": "d", "n_tok": 20, "by_L": {str(L): {"R": rng.gauss(0, 1), "R_px": rng.gauss(0, 1),
                                                                    "E": rng.gauss(0, 1), "E_px": rng.gauss(0, 1)}
                                                           for L in (5, 8)}})
    turns = []
    for c, n, (r, e) in (("P", 8, (3.0, -1.0)), ("U", 9, (-1.0, 0.0)), ("T", 6, (3.0, 2.5)), ("T'", 12, (0.0, 2.5)),
                         ("N", 5, (0.0, 0.0))):
        for j in range(n):
            ee = e + (4.0 if saturate else 0.0)
            turns.append({"cls": c, "kind": c, "you": f"{c}{j}", "L": 5 if j % 2 else 8, "person_share": 0.1 * (j % 3),
                          "R": r + rng.gauss(0, 0.3), "E": ee + rng.gauss(0, 0.3), "R_px": r + rng.gauss(0, 0.3),
                          "E_px": ee + rng.gauss(0, 0.3)})
    for t in turns:
        t["n_matched"] = len(E.matched(ds, t["L"])[0])
    tel = [{"text": "t", "E": 6.0 + rng.gauss(0, 1), "E_px": 6.0 + rng.gauss(0, 1)} for _ in range(30)]
    return {"seed": seed, "dreams": ds, "turns": turns, "tellings": tel, "pc2": {"lift": 0.4},
            "pc3": [{"diff": 0.0}] * 5,
            "pc4": [{"cls": "N", "E": 9.0}] * 3 + [{"cls": "C", "E": 1.0}] * 3}


def test_evaluate_synthetic_pass():
    homes = [_synthetic_home(200 + i) for i in range(12)]
    r = E.evaluate(homes, _banked([3] * 12, [0] * 12))
    assert not r["fallback_used"]
    m = r["metrics"]
    assert m["auroc"]["erm:PvT"] > 0.9 and m["auroc"]["erm:PvU"] > 0.9
    assert m["diff_PvT"] > 0.1
    assert r["verdict"] == "PASS-0a", r["lines"]


def test_evaluate_partial_home_set_undefined():
    homes = [_synthetic_home(200 + i) for i in range(6)]
    assert E.evaluate(homes, _banked([3] * 12, [0] * 12))["verdict"] == "UNDEFINED"


def test_fallback_needs_FE_saturation():
    # P turns recognised but UNsurprising relative to the dreams with low R: low g, F_E not saturated -> no fallback
    homes = [_synthetic_home(200 + i) for i in range(12)]
    for h in homes:
        for t in h["turns"]:
            if t["cls"] == "P":
                t["R"] = -0.5
    r = E.evaluate(homes, _banked([3] * 12, [0] * 12))
    assert r["metrics"]["median_g_P:erm"] < E.MEDIAN_G_MIN and r["metrics"]["median_FE_P"] <= E.FE_SAT
    assert not r["fallback_used"] and any("fallback not used" in line for line in r["lines"])
    assert r["verdict"] == "KILL-0a" and "K4" in r["lines"][-1]


def test_cmd_read_skips_smoke(tmp_path, capsys):
    import json
    import types
    h = _synthetic_home(200)
    h["smoke"] = True
    (tmp_path / "s200.json").write_text(json.dumps(h))
    rc = E.cmd_read(types.SimpleNamespace(glob=str(tmp_path / "s*.json"), out=None))
    assert rc == 2 and "UNDEFINED" in capsys.readouterr().out


def test_evaluate_fallback_once():
    homes = [_synthetic_home(200 + i, saturate=True) for i in range(12)]
    r = E.evaluate(homes, _banked([3] * 12, [0] * 12))
    assert r["fallback_used"] and r["metrics"].get("fallback")
    assert any("FALLBACK" in line for line in r["lines"])
    p = E.evaluate(homes[:0] + homes, _banked([3] * 12, [0] * 12))
    assert p["verdict"] == r["verdict"]                     # deterministic


def test_bootstrap_ci_in_metrics_is_deterministic():
    homes = [_synthetic_home(300 + i) for i in range(4)]
    per = [(h["seed"], E.home_gains(h)) for h in homes]
    a, b = E.metrics(per), E.metrics(per)
    assert a["ci_lo"] == b["ci_lo"] and a["diff_PvT_lo"] == b["diff_PvT_lo"]
    assert all(a["ci_lo"][k] is None or a["ci_lo"][k] <= a["auroc"][k] + 1e-12 for k in a["ci_lo"])


def test_pairs_cover_spec():
    assert set(E.PAIRS) == {"PvU", "PvT", "PvUT", "PvT'", "PvN"}
    assert list(itertools.chain(*E.PAIRS["PvUT"])) == ["P", "U", "T"]
