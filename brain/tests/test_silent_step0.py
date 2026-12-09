# Capability: Lifelong learning
# Record: brain/research/2026-12-09-silent-replay-step0-prereg.md
# Expected-fail: none (reader boundaries, VOID checks and the plan on synthetic files; the effect is the 1.5B run)
"""The Step-0 reader on synthetic files: every GO / KILL line at its boundary, precedence, VOID, lines verbatim."""
import json
import os

import pytest

from brain.experiments import silent_step0 as S

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MODEL = "rwkv7-g1l-1.5b-20261031-ctx34304"

# counts right per read (k of the set size; floor = k of n_floor). The default passes every GO line on both seeds.
GO = {("trunk", 1): {"A": 4, "B": 4, "floor": 2}, ("control", 1): {"A": 0, "B": 4, "floor": 2},
      ("trunk", 4): {"A": 1, "B": 4, "C": 4, "floor": 2},
      ("trunk", 5): {"A": 5, "D": 2, "B": 4, "C": 4, "floor": 2}, ("control", 5): {"A": 2, "D": 2, "B": 4, "C": 4,
                                                                                    "floor": 2}}


def _plan(seed, n_set, n_floor):
    p = {"seed": seed, "bank": "test", "n_set": n_set, "n_fill": n_set, "smoke": False}
    for s in "ABCD":
        p[s] = [f"{s.lower()}{seed}_{i}" for i in range(n_set)]
    p["fill"] = {str(d): [f"f{d}_{i}" for i in range(n_set)] for d in (2, 3, 4)}
    p["floor"] = [f"q{seed}_{i}" for i in range(n_floor)]
    p["n_floor"] = n_floor
    return p


def synth(d, seed=7, counts=None, n_set=8, n_floor=16, edit=None):
    counts = {k: dict(v) for k, v in (counts or GO).items()}
    plan = _plan(seed, n_set, n_floor)
    json.dump(plan, open(os.path.join(d, f"plan_{seed}.json"), "w"))
    base = {"model": MODEL, "smoke": False, "seconds": 1.0}
    files = {}
    files[("day", "trunk", 1)] = {**base, "branch": {"per_item": {i: 2 for i in plan["A"]}, "composition": {"A": 0}}}
    for line in S.LINE_NAMES:
        for n in S.NIGHTS:
            if n > 1:
                files[("day", line, n)] = dict(base)
            if line == "trunk":
                rep = 2 * n_set if n == 1 else 0 if n < 5 else n_set
                sil = 0 if n == 1 else 2 * n_set
            else:
                rep, sil = (0 if n < 5 else n_set), 0
            files[("night", line, n)] = {**base, "steps": S.STEPS, "replayed": {"A": rep}, "n_silent": sil,
                                         "silent_by_set": {"A": sil}, "adapter_norm": 1.0}
    files[("day", "trunk", 2)]["silenced"] = {i: 2 for i in plan["A"]}
    for (line, n), sets in S.READS.items():
        c = counts[(line, n)]
        rows = []
        for s in sets:
            rows += [{"set": s, "item": i, "ok": k < c[s], "logodds": 0.0} for k, i in enumerate(plan[s])]
        rows += [{"set": "floor", "item": i, "slot_false": k < c["floor"]} for k, i in enumerate(plan["floor"])]
        files[("probe", line, n)] = {**base, "sets": list(sets), "rows": rows}
    if edit:
        edit(files)
    for (kind, line, n), f in files.items():
        if f is not None:
            json.dump(f, open(S._out(d, kind, line, seed, n), "w"))


def both(d, c7=None, c8=None, **kw):
    os.makedirs(d, exist_ok=True)
    synth(d, 7, c7, **kw)
    synth(d, 8, c8, **kw)
    return S.read(d)


def _with(changes):
    c = {k: dict(v) for k, v in GO.items()}
    for (line, n, s), v in changes.items():
        c[(line, n)][s] = v
    return c


def test_go(tmp_path):
    o = both(str(tmp_path))
    assert o["verdict"] == "GO" and all(o["gos"].values()) and not any(o["kills"].values())


def test_b_minus_a_boundary(tmp_path):
    at = _with({("trunk", 4, "A"): 2})            # B 4/8 - A 2/8 = 2/8 exactly; A 0.25 <= floor 0.125 + 0.10? no
    o = both(str(tmp_path / "a"), at, at, n_floor=16)
    assert o["seeds"][7]["go"]["GO_BA"] is True
    below = _with({("trunk", 4, "A"): 3})
    assert both(str(tmp_path / "b"), below, below)["seeds"][7]["go"]["GO_BA"] is False


def test_floor_boundary(tmp_path):
    at = _with({("trunk", 4, "A"): 2, ("trunk", 4, "floor"): 3})   # A 0.25 = floor 3/20 + 0.10
    o = both(str(tmp_path / "a"), at, at, n_floor=20)
    assert o["seeds"][7]["go"]["GO_floor"] is True and o["verdict"] == "GO"
    over = _with({("trunk", 4, "A"): 2, ("trunk", 4, "floor"): 2})  # A 0.25 > 0.10 + 0.10
    o = both(str(tmp_path / "b"), over, over, n_floor=20)
    assert o["seeds"][7]["go"]["GO_floor"] is False and o["verdict"] == "OTHERWISE"


def test_c_boundary(tmp_path):
    base = {("trunk", 1, "A"): 5, ("trunk", 1, "B"): 5, ("trunk", 4, "A"): 1, ("trunk", 4, "B"): 5,
            ("trunk", 4, "C"): 4, ("trunk", 5, "A"): 6, ("trunk", 5, "D"): 2, ("control", 5, "A"): 3}
    at = _with(base)                                             # C 4/10 = B(n1) 5/10 - 0.10
    o = both(str(tmp_path / "a"), at, at, n_set=10)
    assert o["seeds"][7]["go"]["GO_C"] is True and o["verdict"] == "GO"
    under = _with({**base, ("trunk", 4, "C"): 3})
    o = both(str(tmp_path / "b"), under, under, n_set=10)
    assert o["seeds"][7]["go"]["GO_C"] is False and o["verdict"] == "OTHERWISE"


def test_relearn_boundaries(tmp_path):
    at = _with({("trunk", 5, "A"): 4, ("control", 5, "A"): 2})   # savings exactly 2/8, A 4 > D 2
    assert both(str(tmp_path / "a"), at, at)["seeds"][7]["go"]["GO_relearn"] is True
    tie = _with({("trunk", 5, "D"): 5})                          # A relearned = D: "A relearned > D" fails
    o = both(str(tmp_path / "b"), tie, tie)
    assert o["seeds"][7]["go"]["GO_relearn"] is False and o["verdict"] == "OTHERWISE"
    short = _with({("trunk", 5, "A"): 4, ("control", 5, "A"): 3})
    assert both(str(tmp_path / "c"), short, short)["seeds"][7]["go"]["GO_relearn"] is False


def test_go_needs_both_seeds(tmp_path):
    bad = _with({("trunk", 4, "A"): 3})
    o = both(str(tmp_path), GO, bad)
    assert o["verdict"] == "OTHERWISE" and o["gos"]["GO_BA"] is False


def test_kill_encoding_at_the_line_on_one_seed(tmp_path):
    at = _with({("trunk", 1, "A"): 2, ("trunk", 1, "B"): 2, ("trunk", 1, "floor"): 2})   # 4/16 = 2/20 + 0.15
    o = both(str(tmp_path / "a"), GO, at, n_floor=20)
    assert o["kills"]["KILL_encoding"] is True and o["verdict"] == "KILL"
    above = _with({("trunk", 1, "A"): 3, ("trunk", 1, "B"): 2, ("trunk", 1, "floor"): 2})   # 5/16 > 0.25
    o = both(str(tmp_path / "b"), GO, above, n_floor=20)
    assert o["kills"]["KILL_encoding"] is False


def test_kill_confound_c_equal_a(tmp_path):
    eq = _with({("trunk", 4, "C"): 1})        # C 1/8 = A 1/8 at night 4
    o = both(str(tmp_path / "a"), GO, eq)
    assert o["kills"]["KILL_confound"] is True and o["verdict"] == "KILL"
    up = _with({("trunk", 4, "C"): 2})
    assert both(str(tmp_path / "b"), GO, up)["kills"]["KILL_confound"] is False


def test_kill_savings_needs_both_seeds(tmp_path):
    zero = _with({("trunk", 5, "A"): 2, ("control", 5, "A"): 2, ("trunk", 5, "D"): 1})
    o = both(str(tmp_path / "a"), zero, zero)
    assert o["kills"]["KILL_savings"] is True and o["verdict"] == "KILL"
    o = both(str(tmp_path / "b"), GO, zero)
    assert o["kills"]["KILL_savings"] is False and o["verdict"] == "OTHERWISE"


def test_kill_beats_go(tmp_path):
    # every GO line holds and KILL_confound fires: C 1/8 = A 1/8 at night 4, with B(night 1) only 1/8
    c = _with({("trunk", 1, "B"): 1, ("trunk", 1, "floor"): 0, ("trunk", 4, "C"): 1})
    o = both(str(tmp_path), c, c)
    assert all(o["gos"].values()) and o["kills"]["KILL_confound"] and o["verdict"] == "KILL"


@pytest.mark.parametrize("what", ["missing", "smoke", "silent", "replayed", "steps", "model", "prune", "rows"])
def test_void(tmp_path, what):
    def edit(files):
        if what == "missing":
            files[("night", "control", 3)] = None
        elif what == "smoke":
            files[("probe", "trunk", 4)]["smoke"] = True
        elif what == "silent":
            files[("night", "trunk", 3)]["n_silent"] = 15
        elif what == "replayed":
            files[("night", "trunk", 2)]["replayed"]["A"] = 1
        elif what == "steps":
            files[("night", "trunk", 1)]["steps"] = 480
        elif what == "model":
            files[("night", "control", 5)]["model"] = "rwkv7-g1d-0.1b"
        elif what == "prune":
            files[("day", "trunk", 1)]["branch"]["per_item"]["a7_0"] = 1
        elif what == "rows":
            files[("probe", "control", 5)]["rows"].pop(0)
    synth(str(tmp_path), 7, edit=edit)
    synth(str(tmp_path), 8)
    o = S.read(str(tmp_path))
    assert o["verdict"] == "VOID" and o["problems"]


def test_lines_are_verbatim():
    syn = open(os.path.join(ROOT, "brain", "research", "2026-12-09-forgetting-research-round.md")).read()
    pre = open(os.path.join(ROOT, "brain", "research", "2026-12-09-silent-replay-step0-prereg.md")).read()
    for k, v in S.LINES.items():
        if k == "otherwise":
            assert v in pre
        else:
            assert v in syn, k
            assert v in pre, k


def test_plan_is_deterministic_disjoint_and_floor_never_told():
    for seed in S.DEV_SEEDS:
        p, q = S.make_plan(seed), S.make_plan(seed)
        assert p == q
        told = p["A"] + p["B"] + p["C"] + p["D"] + sum(p["fill"].values(), [])
        assert len(told) == len(set(told)) == 4 * S.N_SET + 3 * S.N_FILL
        assert not set(p["floor"]) & set(told) and len(p["floor"]) == S.N_FLOOR
        bank = S._bank()
        keys = [k.lower() for i in told + p["floor"] for k in bank.ALL[i].keys]
        assert len(keys) == len(set(keys))
    assert S.make_plan(7)["A"] != S.make_plan(8)["A"]


def test_day_turns_tell_twice_then_once():
    bank = S._bank()
    p = S.make_plan(7)
    for n, want in ((1, 2), (2, 2), (3, 2), (4, 2), (5, 1)):
        t = S.day_turns(p, 7, n, bank)
        assert t[0]["kind"] == "greet"
        items = [x["item"] for x in t[1:]]
        assert all(items.count(i) == want for i in set(items))
        assert t == S.day_turns(p, 7, n, bank)
    assert set(x["item"] for x in S.day_turns(p, 7, 5, bank)[1:]) == set(p["A"] + p["D"])
    assert S.told_days(p, "control")[p["A"][0]] == [5] and S.told_days(p, "trunk")[p["A"][0]] == [1, 5]
