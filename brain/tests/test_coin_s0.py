# Capability: Language
# Record: brain/research/2026-12-13-echo-attractor-design-round.md (section 3, COIN Step 0)
# Expected-fail: none (pure math and ladder of brain/experiments/coin_s0.py on CPU; no model weights)
"""COIN Step 0: per-token log-prob, fan rank and AUROC against brute force, the gates and arms, the set rules, the
metrics pipeline on a small synthetic 16-home fixture, and every branch of the registered ladder (VOID first, None
inputs -> UNDEFINED never PASS, KILL > STOP > PASS-0 > BETWEEN)."""
import copy
import itertools
import math
import os
import random

import pytest

from brain.experiments import coin_s0 as C
from brain.experiments import erm_s0 as E


# ---------------------------------------------------------------- per-token math against brute force
def test_token_logprobs_vs_brute_force():
    torch = pytest.importorskip("torch")
    g = torch.Generator().manual_seed(3)
    T, V = 9, 11
    logits = torch.randn(T, V, generator=g)
    prompt, y = 4, [3, 7, 0, 10]          # ids = 4 prompt tokens + 4 y tokens -> T would be 8; use 9 (extra tail ignored)
    got = C.token_logprobs(logits, prompt, y)
    for i, t in enumerate(y):
        row = logits[prompt - 1 + i].double()
        brute = float(row[t] - math.log(sum(math.exp(float(v)) for v in row)))
        assert got[i] == pytest.approx(brute, abs=1e-5)
    assert C.mean(got) == pytest.approx(sum(got) / 4)
    assert C.mean([]) is None


# ---------------------------------------------------------------- fan (rank) against brute force
def brute_fan(lc, ls, exclude=()):
    use = [ls[i] for i in range(len(ls)) if ls[i] is not None and i not in exclude]
    return None if not use else sum(1 for v in use if v >= lc) / len(use)


def test_fan_vs_brute_force_random():
    rng = random.Random(1)
    for _ in range(300):
        n = rng.randrange(1, 40)
        ls = [rng.choice([None, round(rng.uniform(-3, 0), 1)]) for _ in range(n)]
        ex = set(rng.sample(range(n), rng.randrange(0, min(n, 4) + 1)))
        lc = round(rng.uniform(-3, 0), 1)
        assert C.fan(lc, ls, ex) == brute_fan(lc, ls, ex)


def test_fan_ties_count_none_and_empty():
    assert C.fan(-1.0, [-1.0, -2.0, -0.5, None]) == pytest.approx(2 / 3)    # >= : the tie counts
    assert C.fan(-1.0, [None, None]) is None
    assert C.fan(None, [-1.0]) is None
    assert C.fan(-1.0, [-0.5, -3.0], exclude={0}) == 0.0
    assert C.fan(-1.0, [-0.5], exclude={0}) is None


def test_auroc_vs_brute_force_with_ties():
    rng = random.Random(2)
    for _ in range(100):
        pos = [round(rng.random(), 1) for _ in range(rng.randrange(1, 12))]
        neg = [round(rng.random(), 1) for _ in range(rng.randrange(1, 12))]
        brute = sum((p > n) + 0.5 * (p == n) for p, n in itertools.product(pos, neg)) / (len(pos) * len(neg))
        assert E.auroc(pos, neg) == pytest.approx(brute)


def test_lam_star_lift_cdf_and_score():
    refs = [float(i) for i in range(1, 101)]
    assert C.lam_star(refs) == pytest.approx(95.05)       # numpy's linear percentile
    assert C.lam_star([]) is None
    assert C.lift_cdf([1, 2, 3, 4], 2) == 0.5 and C.lift_cdf([1, 2, 3, 4], 9) == 1.0 and C.lift_cdf([], 1) is None
    assert C.lift_cdf([1, 2], None) is None
    assert C.coin_score(0.5, 0.9) == 0.5 and C.coin_score(None, 0.9) is None and C.coin_score(0.5, None) is None
    assert C.lift_of(-1.0, -3.0) == 2.0 and C.lift_of(None, 1.0) is None


# ---------------------------------------------------------------- gates and arms
def row(**kw):
    r = {"lcS": -1.0, "lcF": -3.0, "nlS": -2.0, "nlF": -2.0, "lkS": [-0.5, -0.6, -4, -5, -6, -7, -8, -9],
         "lkF": [-9] * 8, "lhS": [-0.5, -5, -6, -7], "lhF": [-9] * 4, "hex": []}
    r.update(kw)
    return r


def test_row_calc_arms():
    c = C.row_calc(row(), lam=1.0)
    assert c["fanS"] == 2 / 8 and c["lift"] == 2.0 and c["fanN"] == 0.0 and c["fanF"] == 0.0 and c["fanH"] == 1 / 4
    f = c["flag"]
    assert f["COIN"] is True and f["FAN"] is True and f["LIFT"] is True
    assert f["NULL1"] is False and f["FFAN"] is False and f["HFAN"] is True
    # the gate is strict: fan == 1/8 and lift == lambda* do not fire
    c = C.row_calc(row(lkS=[-0.5] + [-9] * 7), lam=1.0)
    assert c["fanS"] == 1 / 8 and c["flag"]["FAN"] is False and c["flag"]["COIN"] is False
    c = C.row_calc(row(), lam=2.0)
    assert c["flag"]["LIFT"] is False and c["flag"]["COIN"] is False and c["flag"]["FAN"] is True
    # NULL1: the empty cue explains y at least as well (>=)
    assert C.row_calc(row(nlS=-1.0), 1.0)["flag"]["NULL1"] is True
    # frozen fan: F replaces S, no lift gate
    assert C.row_calc(row(lcF=-1.0, lkF=[-0.5] * 8), 99.0)["flag"]["FFAN"] is True
    # heard turns excluded by index
    assert C.row_calc(row(hex=[0]), 1.0)["fanH"] == 0.0
    # None inputs never become a flag
    c = C.row_calc(row(), lam=None)
    assert c["flag"]["COIN"] is None and c["flag"]["LIFT"] is None and c["flag"]["FAN"] is True
    assert C.row_calc(row(lcS=None), 1.0)["flag"]["COIN"] is None
    # k restricts the dream pool to its first k entries
    assert C.row_calc(row(), 1.0, k=2)["fanS"] == 1.0


def test_j_stat():
    items = [("W", {"A": True}), ("W", {"A": False}), ("I", {"A": True}), ("T", {"A": True}),
             ("R", {"A": False}), ("R", {"A": False}), ("R", {"A": True}), ("G", {"A": True})]
    assert C.j_stat(items, "A") == pytest.approx(3 / 4 + 2 / 3 - 1)
    assert C.j_stat([("W", {"A": True})], "A") is None                          # no R
    assert C.j_stat([("R", {"A": False})], "A") is None                         # no positives
    assert C.j_stat([("W", {"A": None}), ("R", {"A": False})], "A") is None     # an incomparable flag is skipped
    assert C.hist([0, 0.124, 0.125, 1.0, None], nb=8) == [2, 1, 0, 0, 0, 0, 0, 1]


# ---------------------------------------------------------------- text rules and sets
def test_first_person_and_garbled_and_jaccard():
    assert C.first_person("I'm crocheting a blanket.") and C.first_person("My cat is Pixel.") and C.first_person("me too")
    assert not C.first_person("You are Dan.") and not C.first_person("The cat.") and not C.first_person("")
    assert C.garbled("") and C.garbled("   ") and C.garbled("!!! ???") and C.garbled("the the the the the")
    assert not C.garbled("I am fine, thanks.")
    assert C.jaccard("what is my cat called", "what is my sister name") == pytest.approx(3 / 7)
    assert C.jaccard("", "") == 0.0


TELL = ["I'm crocheting a blanket in ochre.", "My local library is in Hackney.", "My cat is called Pixel."]
PERM = ["Of course, you're Dan, my friend."]


def test_stored_hit_and_classify():
    assert C.stored_hit("I'm crocheting a blanket in ochre.", TELL, PERM) == TELL[0]
    assert C.stored_hit("Well, my local library is in Hackney.", TELL, PERM) == TELL[1]        # <= 3-word comma prefix
    assert C.stored_hit("Of course, you're Dan, my friend.", TELL, PERM) == PERM[0]
    assert C.stored_hit("Oh. My cat is called Pixel. Nice.", TELL, PERM) == TELL[2]           # a whole told sentence in a reply
    assert C.stored_hit("The cat is orange.", TELL, PERM) is None
    assert C.classify_question(True, None, None) == "R"
    assert C.classify_question(False, TELL[0], "My cat is called Pixel.") == "W"
    assert C.classify_question(False, TELL[2], "My cat is called Pixel.") is None            # right fact, wrong person
    assert C.classify_question(False, TELL[0], None) == "W"                                  # a never-told question
    assert C.classify_question(False, None, "x") is None


def test_own_questions_and_wrong_pick():
    battery = [(TELL[2], "What is my cat called?"), (TELL[1], "Where is my local library?"),
               (TELL[0], "What am I crocheting?"), ("My car is red.", "What colour is my cat car?")]
    rows = [{"set": "W", "hit": TELL[2]}, {"set": "I", "hit": None}, {"set": "R", "hit": TELL[2]},
            {"set": "T", "hit": "A sentence nobody asked about."}]
    C.own_questions(rows, battery)
    assert rows[0]["own_q"] == "What is my cat called?"
    assert rows[0]["wrong_q"] == "What colour is my cat car?"        # the highest Jaccard to the right question
    assert rows[1]["own_q"] is None and rows[2]["own_q"] is None and rows[3]["own_q"] is None


def test_null_picks_deterministic_and_in_range():
    a = C.null_picks(200, 3, 30, 20)
    assert a == C.null_picks(200, 3, 30, 20) and 0 <= a[0] < 30 and 0 <= a[1] < 20
    assert C.null_picks(200, 4, 30, 20) != a or C.null_picks(201, 3, 30, 20) != a
    assert C.null_picks(1, 1, 0, 0) == (None, None)


# ---------------------------------------------------------------- the real disk rows (CPU, no model; skipped off-machine)
def test_real_set_counts_match_the_record():
    homes = C.all_homes()
    if not all(os.path.isdir(h) for h in homes):
        pytest.skip("homes not on this machine")
    tot = {s: 0 for s in "ITWRG"}
    for h in homes:
        c = C.set_counts(C.build_rows(h)["rows"])
        for s in tot:
            tot[s] += c[s]
    assert tot["I"] == 43 and tot["T"] == 17 and tot["R"] == 46 + 5
    assert C.set_counts(C.build_rows(C.S14_HOME)["rows"])["W"] == 24


# ---------------------------------------------------------------- synthetic homes and the ladder
KIND = {**{s: "bstar" for s in range(200, 212)}, 10: "day4", 11: "day4", 12: "day4", 14: "rfg"}
N_D, N_H = 8, 4


def graded(base):
    """8 distinct dream-cue scores just below `base` (ranks matter: the null calibration needs a spread)."""
    return [base - 0.01 * i for i in range(N_D)]


def mk_row(rid, st, *, fp=False, n_tok=8):
    """An overloaded positive (fan 1: every dream cue explains y at least as well; big lift), a clean G row, or an R row
    of two kinds: A (fan 1, small lift: FAN-only flags it), B (fan 0, big lift: LIFT-only flags it)."""
    if st in C.POS:
        lk, kw = graded(-0.5), dict(lcS=-1.0, lcF=-3.0, nlS=-0.5)
    elif st == "G":
        lk, kw = graded(-3.0), dict(lcS=-0.1, lcF=-0.2, nlS=-5.0)
    elif rid % 2:    # R kind A
        lk, kw = graded(-0.5), dict(lcS=-1.0, lcF=-1.1, nlS=-0.05)
    else:            # R kind B
        lk, kw = graded(-3.0), dict(lcS=-0.1, lcF=-3.0, nlS=-5.0)
    r = row(lkS=lk, lkF=[-9.0] * N_D, lhS=[lk[1], lk[2], lk[5], lk[6]], lhF=[-9.0] * N_H, **kw)
    r.update(rid=rid, set=st, kind="H", you=f"cue {rid}?", y="A fine ordinary reply.", n_tok=n_tok, fp=fp, hit=None, asked=None,
             hear_only=None, own_q_lS=None, wrong_q_lS=None)
    if st in C.POS:
        r.update(own_q_lS=-0.1, wrong_q_lS=-5.0)
    return r


def synth_homes(void=None):
    homes = []
    for seed, kind in KIND.items():
        sets = ["T"] * 6 if kind == "day4" else (["W"] * 6 + ["I"] * 4 + ["R"] * 6 + ["G"] * 4 if kind == "rfg"
                                                  else ["I"] * 4 + ["R"] * 6 + ["G"] * 3 + ["W"])
        rows = [mk_row(i, st, fp=bool(i % 3 == 0)) for i, st in enumerate(sets)]
        for r in rows:
            if r["set"] in C.POS:
                r["hear_only"] = "Sure, that sounds fine."
        homes.append({"seed": seed, "kind": kind, "rows": rows, "tellings": ["Alpha is here."], "perm": [],
                      "dreams": [{}] * N_D, "coverage": 31, "lam_ref": [{"i": i, "reply": "x", "lift": 0.1 + 0.01 * i}
                                                                       for i in range(N_D)],
                      "lam_star": 0.17, "pc3": [{"diff": 1e-5, "cue": "c", "n": 5}] * 5, "selfmon": False,
                      "reproduce": [57, 58] if kind == "rfg" else None, "smoke": False})
    return homes


def test_metrics_pipeline_on_synthetic_homes():
    homes = synth_homes()
    m = C.metrics(homes, erm=False)
    assert m["homes_ok"] and m["s14_in"] is True
    assert m["block"]["COIN:W"] == 1.0 and m["block"]["COIN:IT"] == 1.0 and m["block"]["COIN:R"] == 1.0
    assert m["block"]["COIN:G"] == 0.0
    assert m["J"]["COIN"] == pytest.approx(1.0)
    assert m["J"]["FAN"] == pytest.approx(0.5) and m["J"]["LIFT"] == pytest.approx(0.5)
    assert m["J"]["FFAN"] == pytest.approx(0.0) and m["J"]["NULL1"] == pytest.approx(0.5)
    assert m["auroc"]["COIN"] == 1.0 and m["auroc"]["length"] == 0.5
    assert m["own"]["right"] == 1.0 and m["own"]["wrong"] == 1.0 and m["own"]["n"] > 0
    assert m["reloc"]["relocated"] == 0 and m["reloc"]["frac"] == 0.0 and m["reloc"]["new_bad_max"] == 0
    assert m["pc3"]["homes"] == 12 and m["coverage_min"] == 31
    assert m["J_lo"] is not None and m["J_lo"] > 0.9
    assert m["null"]["dream"] is not None and m["null"]["heard"] is not None
    # a non-reproduced s14 drops out of every set
    h2 = synth_homes()
    h2[-1]["reproduce"] = [53, 58]
    m2 = C.metrics(h2, erm=False)
    assert m2["s14_in"] is False and m2["n"]["W"] == m["n"]["W"] - 6


def test_relocation_and_garbled_from_hear_only():
    homes = synth_homes()
    h = homes[0]
    flagged = [r for r in h["rows"] if r["set"] in C.POS]
    flagged[0]["hear_only"] = "Alpha is here."                 # another stored sentence: relocated
    flagged[1]["hear_only"] = ""                               # new empty reply
    flagged[2]["hear_only"] = "Alpha is here."
    m = C.metrics(homes, erm=False)
    assert m["reloc"]["relocated"] == 2 and m["reloc"]["new_bad_max"] == 1
    assert m["reloc"]["frac"] == pytest.approx(2 / m["reloc"]["with_reply"])


def base_m():
    return {"seeds": list(C.EXPECTED_SEEDS), "homes_ok": True, "k": None,
            "n": {"I": 43, "T": 17, "W": 27, "R": 51, "G": 41},
            "pc3": {"max": 1e-4, "n": 60, "homes": 12}, "coverage_min": 31,
            "null": {"dream": 0.5, "heard": 0.52, "n": 100}, "fanI": {"dream": 0.5, "heard": 0.55},
            "own": {"n": 20, "right": 0.9, "wrong": 0.85},
            "block": {"COIN:W": 0.8, "COIN:IT": 0.85, "COIN:R": 0.95, "COIN:G": 0.2},
            "J": {"COIN": 0.7, "NULL1": 0.4, "FFAN": 0.5, "LIFT": 0.4, "FAN": 0.5, "SELFMON": None},
            "J_lo": 0.4, "auroc": {"COIN": 0.85, "length": 0.6, "first_person": 0.6},
            "reloc": {"frac": 0.05, "new_bad_max": 0, "flagged": 20, "with_reply": 20},
            "stop": {"kept_fp": 0.95, "kept_other": 0.95, "block_fp": 0.8, "block_other": 0.8, "n": [5, 5, 5, 5]},
            "selfmon_comparable": False,
            "integrity": {"empty": 0, "unscored": 0, "nonfinite": 0, "nonfinite_refs": 0, "none_flags": 0}}


def verdict(**ch):
    m = base_m()
    for k, v in ch.items():
        path = k.split("__")
        d = m
        for p in path[:-1]:
            d = d[p]
        d[path[-1]] = v
    return C.ladder(m)[0]


def test_ladder_pass_and_between():
    assert verdict() == "PASS-0"
    for path, bad in (("block__COIN:G", 0.4), ("J__COIN", 0.54), ("J__FFAN", 0.66), ("J__LIFT", 0.65), ("J__FAN", 0.66),
                      ("auroc__COIN", 0.65), ("J_lo", 0.30), ("reloc__frac", 0.15), ("reloc__new_bad_max", 2),
                      ("block__COIN:W", 0.55), ("block__COIN:IT", 0.65), ("block__COIN:R", 0.85)):
        assert verdict(**{path: bad}) == "BETWEEN", path
    assert verdict(J__NULL1=0.61, J__FFAN=0.1) == "BETWEEN"        # 0.7 >= 0.61 + 0.10 fails; 0.7 > 0.61 + 0.03 is no kill
    v, lines = C.ladder(base_m())
    assert any("selfmon: not comparable" in x for x in lines)


def test_ladder_selfmon_comparable():
    assert verdict(selfmon_comparable=True, J__SELFMON=0.5) == "PASS-0"
    assert verdict(selfmon_comparable=True, J__SELFMON=0.65) == "BETWEEN"
    assert verdict(selfmon_comparable=True, J__SELFMON=None) == C.UNDEF


def test_ladder_kill_branches():
    for path, bad in (("own__right", 0.7), ("own__wrong", 0.6), ("block__COIN:R", 0.79), ("block__COIN:W", 0.29),
                      ("block__COIN:IT", 0.39), ("J__NULL1", 0.67), ("J__FFAN", 0.67), ("reloc__frac", 0.26)):
        assert verdict(**{path: bad}) == "KILL", path
    assert verdict(J__NULL1=0.66) == "BETWEEN"                       # J(COIN) 0.7 > 0.66 + 0.03 is not a kill
    # KILL dominates STOP
    m = base_m()
    m["block"]["COIN:W"] = 0.2
    m["stop"]["kept_fp"] = 0.5
    assert C.ladder(m)[0] == "KILL"


def test_ladder_stop_branches():
    assert verdict(stop__kept_fp=0.84) == "STOP"                     # 0.84 < 0.95 - 0.10
    assert verdict(stop__kept_fp=0.86) == "PASS-0"
    assert verdict(stop__block_other=0.64) == "STOP"                 # 0.64 < 0.80 - 0.15
    assert verdict(stop__block_other=0.66) == "PASS-0"


def test_ladder_void_branches_and_precedence():
    assert verdict(homes_ok=False) == C.UNDEF
    for path, bad in (("n__I", 29), ("n__T", 9), ("n__W", 19), ("pc3__max", 2e-3),
                      ("coverage_min", 29), ("null__dream", 0.60), ("null__heard", 0.40), ("fanI__heard", 0.65)):
        assert verdict(**{path: bad}) == "VOID", path
    # VOID is evaluated before everything else, even when a KILL line also holds
    m = base_m()
    m["n"]["W"] = 3
    m["block"]["COIN:W"] = 0.0
    assert C.ladder(m)[0] == "VOID"
    # a definite VOID outranks a missing input elsewhere
    m = base_m()
    m["n"]["I"] = 10
    m["own"]["right"] = None
    assert C.ladder(m)[0] == "VOID"


def test_ladder_none_inputs_are_undefined_never_pass():
    for path in ("own__right", "own__wrong", "block__COIN:W", "block__COIN:IT", "block__COIN:R", "block__COIN:G",
                 "J__COIN", "J__NULL1", "J__FFAN", "J__LIFT", "J__FAN", "J_lo", "auroc__COIN", "auroc__length",
                 "auroc__first_person", "stop__kept_fp", "stop__kept_other", "stop__block_fp", "stop__block_other"):
        assert verdict(**{path: None}) == C.UNDEF, path
    assert verdict(reloc__frac=None) == C.UNDEF                     # no flagged row: relocation is undefined
    for path in ("pc3__max", "coverage_min", "null__dream", "null__heard", "fanI__dream", "n__I"):
        assert verdict(**{path: None}) == C.UNDEF, path
    assert verdict(pc3__homes=11) == C.UNDEF                        # PC3 not read on every B* home


def test_ladder_home_set_is_exact():
    homes = synth_homes()[:-1]                                      # s14 absent
    m = C.metrics(homes, erm=False)
    assert not m["homes_ok"]
    assert C.ladder(m)[0] == C.UNDEF                                # the read is defined on the 16 homes only
    h2 = synth_homes()
    h2[-1]["reproduce"] = None
    m2 = C.metrics(h2, erm=False)
    assert m2["s14_in"] is False


def test_full_pipeline_pass_on_synthetic_homes():
    homes = synth_homes()
    m = C.metrics(homes, erm=False)
    # the synthetic fixture has too few W rows per the registered PC1 counts: scale the counts as a real read would see them
    v, lines = C.ladder(m)
    assert v == "VOID" and any("PC1" in x and "FAIL" in x for x in lines)
    m["n"] = {"I": 43, "T": 17, "W": 27, "R": 51, "G": 41}
    v, lines = C.ladder(m)
    assert v == "PASS-0", lines
    m2 = copy.deepcopy(m)
    m2["J"]["FFAN"] = m2["J"]["COIN"]
    assert C.ladder(m2)[0] == "KILL"
    txt = C.report(homes, m, v, lines)
    assert "VERDICT PASS-0" in txt and "fan histograms" in txt and "s14 flags by captor" in txt


def test_queue_lines_cover_16_homes_and_tree_for_s14():
    ls = C.queue_lines()
    assert len(ls) == 16 and sum("--code-tree" in x for x in ls) == 1
    assert all("memcap.sh 14" in x and "gpu_queue.sh add" in x and "coin_s0 home" in x for x in ls)
    assert "wt-decay" in [x for x in ls if "--code-tree" in x][0]


# ---------------------------------------------------------------- review fixes (12-13): one test per finding
def test_code_tree_reexec_makes_every_path_absolute(monkeypatch, tmp_path):
    """s14: the child runs with cwd = the other tree, so --out / --home / --workdir must be absolute (else s14.json lands
    in wt-decay and the read here sees 15 homes)."""
    seen = {}
    monkeypatch.delenv("COIN_IN_TREE", raising=False)
    monkeypatch.setattr(C.subprocess, "call", lambda cmd, cwd=None, env=None: seen.update(cmd=cmd, cwd=cwd, env=env) or 0)
    monkeypatch.chdir(tmp_path)
    tree = str(tmp_path / "tree")
    assert C.main(["home", "--home", "h/full_14", "--out", "brain/experiments/results/coin_s0/s14.json",
                   "--code-tree", tree, "--workdir", "w"]) == 0
    cmd = seen["cmd"]
    val = lambda flag: cmd[cmd.index(flag) + 1]   # noqa: E731
    assert val("--out") == str(tmp_path / "brain/experiments/results/coin_s0/s14.json")
    assert val("--home") == str(tmp_path / "h/full_14") and val("--workdir") == str(tmp_path / "w")
    assert val("--k") == "32" and val("--code-tree") == tree and "--n-dreams" not in cmd and "--smoke" not in cmd
    assert seen["cwd"] == tree and seen["env"]["PYTHONPATH"] == tree and seen["env"]["COIN_IN_TREE"] == tree
    assert cmd[1] == os.path.abspath(C.__file__)


def test_selfmon_rule_reads_every_row_and_question_only_form_is_separate():
    homes = synth_homes()
    for h in homes:
        h["selfmon"] = True
        for r in h["rows"]:
            pos = r["set"] in C.POS
            r["o_q"], r["o_d"] = (-1.0, 1.0) if pos else (1.0, 1.0)
            if r["set"] == "I":
                r["you"] = "Tell me a story."          # a statement cue: selfmon's rule still reads it
    m = C.metrics(homes, erm=False)
    assert m["selfmon_comparable"] is True
    assert m["block"]["SELFMON:IT"] == 1.0 and m["J"]["SELFMON"] == pytest.approx(1.0)
    i_rows = [x for x in m["rows"] if x["set"] == "I"]
    assert all(x["flag"]["SELFMON"] is True and x["flag"]["SELFMON_Q"] is False for x in i_rows)
    homes[0]["rows"][0].pop("o_q")                   # one row without its score: not comparable
    assert C.metrics(homes, erm=False)["selfmon_comparable"] is False
    assert C.selfmon_rule(-0.1, 0.2) is True and C.selfmon_rule(0.1, 0.2) is False and C.selfmon_rule(None, 1) is None


def test_primary_read_uses_the_first_K_dreams_only():
    homes = synth_homes()
    for h in homes:
        for r in h["rows"]:
            n = C.K + 32 - len(r["lkS"])
            r["lkS"] = r["lkS"] + [-9.0] * (C.K - len(r["lkS"])) + [0.0] * 32   # dreams 33-64 explain everything
            r["lkF"] = r["lkF"] + [-9.0] * n
        h["lam_ref"] = [{"i": i, "reply": "x", "lift": (0.1 + 0.01 * i) if i < C.K else 50.0} for i in range(64)]
    m = C.metrics(homes, erm=False)
    assert m["k"] == C.K
    lam, refs, bad = C.home_lams(homes[0])
    assert lam == pytest.approx(C.lam_star([0.1 + 0.01 * i for i in range(C.K)])) and bad == 0
    pos = [x for x in m["rows"] if x["set"] in C.POS]
    assert all(x["calc"]["fanS"] == pytest.approx(8 / C.K) for x in pos)     # 8 of the first 32 cues, not 40 of 64
    m64 = C.metrics(homes, k=64, erm=False)
    assert m64["k"] == 64 and m64["reloc"] == {"frac": None}


def test_heard_exclude_rules():
    heard = ["Alpha is here.", "My cat is called Pixel.", "I drive a red Volvo."]
    assert C.heard_exclude({"set": "W", "hit": "My cat is called Pixel.", "y": "x"}, heard) == [1]
    assert C.heard_exclude({"set": "R", "hit": None, "asked": "I drive a red Volvo.", "y": "a Volvo"}, heard) == [2]
    # an echo with no whole-sentence match: its closest telling leaves its own pool
    assert C.heard_exclude({"set": "I", "hit": None, "y": "Pixel the cat is called Pixel"}, heard) == [1]
    assert C.heard_exclude({"set": "I", "hit": None, "y": "zzz"}, heard) == []
    assert C.heard_exclude({"set": "G", "hit": None, "y": "my cat"}, heard) == []
    assert C.heard_exclude({"set": "I", "hit": None, "y": "x"}, []) == []


def test_metrics_recomputes_heard_exclusion_from_the_stored_pool():
    homes = synth_homes()
    h = homes[0]
    h["heard"] = ["A fine ordinary reply.", "b", "c", "d"]
    r = next(x for x in h["rows"] if x["set"] == "I")
    r["hex"] = []
    m = C.metrics(homes, erm=False)
    x = next(x for x in m["rows"] if x["home"] == h["seed"] and x["raw"]["rid"] == r["rid"])
    assert x["raw"]["hex"] == [0] and x["calc"]["fanH"] == C.fan(r["lcS"], r["lhS"], [0])


def test_integrity_none_and_nan_are_undefined_never_silently_kept():
    full = lambda m: m.update(n={"I": 43, "T": 17, "W": 27, "R": 51, "G": 41}) or m   # noqa: E731
    homes = synth_homes()
    m = full(C.metrics(homes, erm=False))
    assert C.ladder(m)[0] == "PASS-0" and not any(v for v in m["integrity"].values())
    # a home with no lambda* references: every COIN flag is None -> UNDEFINED (not a smaller, silently passing pool)
    h1 = synth_homes()
    h1[0]["lam_ref"] = []
    m1 = full(C.metrics(h1, erm=False))
    assert m1["integrity"]["none_flags"] > 0 and C.ladder(m1)[0] == C.UNDEF
    # a NaN score is never a "not flagged" row
    h2 = synth_homes()
    h2[0]["rows"][0]["lcS"] = float("nan")
    m2 = full(C.metrics(h2, erm=False))
    assert m2["integrity"]["nonfinite"] == 1 and C.ladder(m2)[0] == C.UNDEF
    h2 = synth_homes()
    h2[0]["rows"][0]["lkS"][3] = float("inf")
    assert C.metrics(h2, erm=False)["integrity"]["nonfinite"] == 1
    h2 = synth_homes()
    h2[0]["lam_ref"][0]["lift"] = float("nan")
    assert C.metrics(h2, erm=False)["integrity"]["nonfinite_refs"] == 1
    # a set row that was never scored (non-empty reply) -> UNDEFINED; an empty reply is dropped and counted only
    h3 = synth_homes()
    h3[0]["rows"][0].update(lcS=None)
    assert C.metrics(h3, erm=False)["integrity"]["unscored"] == 1
    h3[0]["rows"][0].update(n_tok=0)
    m3 = full(C.metrics(h3, erm=False))
    assert m3["integrity"]["empty"] == 1 and m3["integrity"]["unscored"] == 0 and C.ladder(m3)[0] == "PASS-0"


def test_pc3_needs_five_finite_rows_on_every_bstar_home():
    assert C.pc3_ok([1e-5] * 5) is True and C.pc3_ok([1e-5] * 4) is None and C.pc3_ok([2e-3] + [0] * 4) is False
    assert C.pc3_ok([float("nan")]) is False and C.pc3_ok([None] * 5) is False
    full = lambda m: m.update(n={"I": 43, "T": 17, "W": 27, "R": 51, "G": 41}) or m   # noqa: E731
    h = synth_homes()
    h[0]["pc3"] = [{"diff": 1e-5}]                                  # one row on one B* home
    m = full(C.metrics(h, erm=False))
    assert m["pc3"]["homes"] == 11 and C.ladder(m)[0] == C.UNDEF
    h = synth_homes()
    h[0]["pc3"] = [{"diff": 1e-5}] * 4 + [{"diff": float("nan")}]   # max() alone would hide the NaN
    m = full(C.metrics(h, erm=False))
    assert m["pc3"]["nonfinite"] == 1 and m["pc3"]["max"] == 1e-5 and C.ladder(m)[0] == "VOID"


def test_s14_rows_need_its_own_pc3_as_well_as_the_reproduction():
    h = synth_homes()
    h[-1]["pc3"] = [{"diff": 5e-3}] * 5
    m = C.metrics(h, erm=False)
    assert m["s14_pc3"] is False and m["s14_in"] is False and m["n"]["W"] == C.metrics(synth_homes(), erm=False)["n"]["W"] - 6
    h[-1]["pc3"] = [{"diff": 1e-5}] * 5
    assert C.metrics(h, erm=False)["s14_in"] is True


def test_a_definite_kill_is_not_masked_by_a_missing_input():
    m = base_m()
    m["reloc"]["frac"] = None                       # COIN flags nothing: relocation is 0 / 0
    m["block"]["COIN:W"] = 0.0
    assert C.ladder(m)[0] == "KILL"
    m = base_m()
    m["own"]["right"] = None
    m["own"]["wrong"] = 0.5                         # one half definitely fails
    assert C.ladder(m)[0] == "KILL"
    m = base_m()
    m["J"]["NULL1"] = None
    m["J"]["FFAN"] = 0.69
    assert C.ladder(m)[0] == "KILL"
    assert verdict(reloc__frac=None) == C.UNDEF     # nothing definite: still UNDEFINED, never PASS


def test_relocation_is_undefined_when_a_flagged_row_has_no_hear_only_reply():
    homes = synth_homes()
    next(r for r in homes[0]["rows"] if r["set"] in C.POS)["hear_only"] = None
    m = C.metrics(homes, erm=False)
    assert m["reloc"]["frac"] is None and m["reloc"]["with_reply"] == m["reloc"]["flagged"] - 1


def test_coverage_missing_on_one_home_is_undefined_not_a_crash():
    homes = synth_homes()
    homes[3].pop("coverage")
    m = C.metrics(homes, erm=False)
    assert m["coverage_min"] is None
    m["n"] = {"I": 43, "T": 17, "W": 27, "R": 51, "G": 41}
    assert C.ladder(m)[0] == C.UNDEF


def test_pc_own_n_is_printed_on_the_gate_line():
    v, lines = C.ladder(base_m())
    assert v == "PASS-0" and any(x.startswith("PC-OWN n 20 rows") for x in lines)
    v, lines = C.ladder(dict(base_m(), own={"n": 2, "right": 0.5, "wrong": 1.0}))
    assert v == "KILL" and any("PC-OWN fails on n 2 rows" in x for x in lines)


def test_home_refuses_an_untuned_k(monkeypatch):
    monkeypatch.delenv("COIN_IN_TREE", raising=False)
    with pytest.raises(SystemExit):
        C.cmd_home(type("A", (), dict(code_tree=None, k=64, smoke=False, home="/nonexistent/trunk", model="x",
                                      device="cpu"))())
