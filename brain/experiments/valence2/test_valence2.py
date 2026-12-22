# Capability: Lifelong learning
# Record: brain/research/2026-12-22-growth-native-architecture-design.md (VALENCE-2 §9.3 + Amendment G; before_you_build.sh "VALENCE incremental link closing entity fact store language growth")
# Expected-fail: Lifelong learning is NOT-READY in brain/PREREQUISITES.md (no consolidation, no schema/transfer measures); at 0.25M-4M tokens the KN3 curve is not yet flat, so a growth-slope win was not expected to be decidable here (Amendment G.0 honest limit). Added at commit time, after the run.
"""Unit tests for the VALENCE-2 CPU twin: link opening / closing, partial (soft) closing, one-shot fact store,
corrections, counterfactual credit, composition, and the lesion / falsifier arms.

Run: PYTHONPATH=. python -m pytest brain/experiments/valence2/test_valence2.py -q
"""
import math

import numpy as np

from brain.experiments.valence2.engine import Config, Valence2, R1, R2
from brain.experiments.valence2.probes import auc, e2c


class Voc:
    def __init__(self):
        self.d = {}

    def __call__(self, s):
        return [self.d.setdefault(w, len(self.d) + 1) for w in s.split()]


def mk(**kw):
    return Valence2(2000, Config(seed=1, **kw))


def test_link_opens_and_closes():
    v, m = Voc(), mk(growth=False)
    for _ in range(30):
        m.read_doc(v("x a b y"))
    a, b = v("a b")
    r1a = m.lex[a][0]
    assert m.kind[r1a] == R1 and m.kind[m.lex[a][1]] == R2
    assert m.law[r1a].get(b, 0) > 20                 # R1(a) has been closed by b ~30 times
    m.new_doc()
    m.step(v("x")[0]); m.step(a)
    roles = [bd[0] for bd in m.bonds]
    assert r1a in roles                              # reading a opens R1(a)
    pb = m.prob(b)
    assert pb > 0.3                                  # the open bond predicts its closer
    m.step(b)
    assert all(bd[0] != r1a for bd in m.bonds)       # R1 closes at age 1, then is dropped
    # R2(x) skip bond survives past age 1 (closable at ages 2-8)
    assert any(bd[0] == m.lex[v("x")[0]][1] for bd in m.bonds)


def test_partial_closing_soft_vs_greedy_vs_none():
    for mode, check in (("soft", lambda om: 0.2 < om < 0.8), ("greedy", lambda om: om in (0.0, 1.0)),
                        ("none", lambda om: om == 1.0)):
        v, m = Voc(), mk(growth=False, consume=mode)
        w, x, y = v("w x y")
        m.new_doc()
        # two hand-built bonds with identical laws -> each carries about half the responsibility for w
        ra, rb = m._new_role(R1, (1.0, 0, 0, 0, 0, 0, 0, 0)), m._new_role(R1, (1.0, 0, 0, 0, 0, 0, 0, 0))
        for r in (ra, rb):
            m.law[r][w] = 10.0; m.ltot[r] = 10.0
        m.bonds = [[ra, -1, None, 1, 1.0, (x, -1), (), None, False, -8], [rb, -1, None, 1, 1.0, (y, -1), (), None, False, -8]]
        bonds = list(m.bonds)
        m.step(w)
        oms = [b[4] for b in bonds]
        assert all(check(om) for om in oms), (mode, oms)
        if mode == "greedy":
            assert sorted(oms) == [0.0, 1.0]


def test_counterfactual_credit_is_exact():
    v, m = Voc(), mk(growth=False)
    for _ in range(20):
        m.read_doc(v("p q r s q r t"))
    m.new_doc()
    for w in v("p q"):
        m.step(w)
    w = v("r")[0]
    bonds = list(m.bonds)
    full = m.prob(w)
    uw = m.u(w)
    ws = m._weights(bonds)
    A = sum(ws)
    qs = [m._q(b, w, uw) for b in bonds]
    S = sum(a * q for a, q in zip(ws, qs))
    from brain.experiments.valence2.engine import LAMS
    lam = LAMS[m.lam_i]
    for i in range(len(bonds)):
        Pm = (1 - lam) * (S - ws[i] * qs[i]) / (A - ws[i]) + lam * uw if len(bonds) > 1 else uw
        m.bonds = bonds[:i] + bonds[i + 1:]
        assert abs(m.prob(w) - Pm) < 1e-12
    m.bonds = bonds
    assert abs(m.prob(w) - full) < 1e-15


def _fact_world(m, v, n_bg=120):
    places = ["Pl%d" % i for i in range(40)]
    for i in range(n_bg):
        e = "Ent%d" % i
        m.read_doc(v("the cat sat on the mat . the dog ran ."))
        m.read_doc(v("%s is here . %s was born in %s . the end ." % (e, e, places[i % 40])))
    return places


def test_one_shot_fact_store_and_binding_lesion():
    res = {}
    for binding in (True, False):
        v, m = Voc(), mk(growth=False, binding=binding)
        places = _fact_world(m, v)
        hits = 0
        for j in range(20):
            e, p = "New%d" % j, places[(7 * j + 3) % 40]
            m.read_doc(v("%s is here . %s was born in %s ." % (e, e, p)))        # one exposure
            m.read_doc(v("%s is here . %s was born in" % (e, e)), learn=False)
            cands = places[:20] if p in places[:20] else places[:19] + [p]
            sc = {c: m.prob(v(c)[0]) for c in cands}
            hits += max(sc, key=sc.get) == p
        res[binding] = hits / 20
    assert res[True] >= 0.8, res                      # one-shot recall through the binding channel
    assert res[False] <= 0.3, res                     # without bindings the frame cannot tell the fillers apart


def test_correction_versions_and_history():
    v, m = Voc(), mk(growth=False)
    places = _fact_world(m, v)
    m.read_doc(v("Velm is here . Velm was born in %s ." % places[3]))
    m.read_doc(v("Velm is here . Velm was born in %s ." % places[9]))
    cells = [c for (h, pk), c in m.bind.items() if h == v("Velm")[0] and places[3] in
             [k for k, x in v.d.items() if x in (c[2] or []) + [c[0]]]]
    assert cells, "no binding with the old value"
    c = cells[0]
    assert c[0] == v(places[9])[0] and v(places[3])[0] in c[2]     # current = new, old moved to history
    m.read_doc(v("Velm is here . Velm was born in"), learn=False)
    assert m.prob(v(places[9])[0]) > m.prob(v(places[3])[0])


def test_composition_two_hop():
    v, m = Voc(), mk(growth=False)
    _fact_world(m, v, n_bg=60)
    # teach the composed frame on other chains: X born in P ; P capital of C ; X born in the country of C
    for i in range(30):
        x, p, c = "Px%d" % i, "Pp%d" % i, "Pc%d" % (i % 10)
        m.read_doc(v("%s is here . %s is the capital of %s ." % (p, p, c)))
        m.read_doc(v("%s is here . %s was born in %s . %s was born in the country of %s ." % (x, x, p, x, c)))
    assert m.comp, "no composition pairs learned"
    m.read_doc(v("Qp is here . Qp is the capital of Pc3 ."))
    m.read_doc(v("Qx is here . Qx was born in Qp ."))
    m.read_doc(v("Qx is here . Qx was born in the country of"), learn=False)
    sc = {c: m.prob(v(c)[0]) for c in ["Pc%d" % i for i in range(10)]}
    assert max(sc, key=sc.get) == "Pc3", sc


def test_frozen_growth_and_frozen_all():
    v = Voc()
    text = v("a b c d e f g a c e g b d f " * 50)
    m = mk(freeze_growth_at=300)
    m.read_doc(text)
    st = m.stats()
    m2 = mk(freeze_growth_at=300)
    m2.read_doc(text[:300])
    assert st["proposed"] == m2.stats()["proposed"]  # no proposals after the freeze
    assert m.utot == len(text)                       # counts keep writing
    m3 = mk(freeze_all_at=300)
    m3.read_doc(text)
    assert m3.utot == 300 and m3.t == 300            # nothing writes after the freeze


def test_enum_arm_has_no_frontier_semantics():
    v = Voc()
    m = mk(enum=True, binding=False, merges="none")
    m.read_doc(v("Ab is here . Ab was born in Cd . " * 5))
    assert len(m.bind) == 0
    m.new_doc()
    for w in v("Ab was born"):
        m.step(w)
    assert all(b[4] == 1.0 for b in m.bonds)         # bonds are never consumed (fixed-position features)
    assert all(b[1] == -1 for b in m.bonds)          # no hosts


def test_merges_js_vs_shuffled_vs_none():
    v = Voc()
    rng = np.random.default_rng(0)
    nouns = v("n1 n2 n3 n4 n5 n6")
    dets = v("the a this that")
    verbs = v("v1 v2 v3 v4 v5 v6")
    docs = []
    for _ in range(400):
        docs.append([dets[rng.integers(4)], nouns[rng.integers(6)], verbs[rng.integers(6)],
                     dets[rng.integers(4)], nouns[rng.integers(6)]])
    out = {}
    for mode in ("js", "shuffled", "none"):
        m = mk(merges=mode, growth=False)
        for d in docs:
            m.read_doc(d)
        n = m.sweep() if mode != "none" else 0
        out[mode] = (n, {m.find(m.lex[x][0]) for x in dets})
    assert out["js"][0] >= 1
    assert len(out["js"][1]) < 4                     # determiner R1 roles (same filler law) were merged
    assert out["shuffled"][0] == out["js"][0]        # the control merges the same number of pairs
    assert out["none"][0] == 0


def test_auc_and_e2c():
    assert auc([3, 4], [1, 2]) == 1.0 and auc([1], [1]) == 0.5
    assert e2c({1: 0.9, 2: 0.9, 3: 0.9, 5: 0.9, 8: 0.9}) == 1.0
    assert e2c({1: 0.5, 2: 0.6, 3: 0.7, 5: 0.75, 8: 0.79}) == 16.0
    x = e2c({1: 0.6, 2: 1.0, 3: 1.0, 5: 1.0, 8: 1.0})
    assert abs(x - 2 ** 0.5) < 1e-9
