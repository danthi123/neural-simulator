# Capability: Language
# Record: brain/research/2026-12-10-blurting-design-round.md (section 2, Shared Step S0)
# Expected-fail: none (pure math of brain/experiments/blurt_s0.py on CPU; no model weights)
"""Pure math of the blurting S0 read: kappa, AUROC, Jaccard, licence, percentile and the contrast-basis energy."""
import math

import pytest
import torch

from brain.experiments import blurt_s0 as B


def test_kappa_cases():
    # U > 0, R > 0, U > R: kept = R + R
    k = B.kappa(a=-1.0, m=-3.0, f=-4.0)          # U 2, R 1
    assert k["U"] == 2.0 and k["R"] == 1.0 and k["den"] == 3.0 and k["num"] == 2.0
    assert k["kappa"] == pytest.approx(2 / 3)
    # U <= R: everything kept
    assert B.kappa(a=-1.0, m=-1.5, f=-4.0)["kappa"] == pytest.approx(1.0)
    # U <= 0, R > 0: the slept readout lowers the token; RLR keeps a: kappa 1
    assert B.kappa(a=-2.0, m=-1.0, f=-4.0)["kappa"] == pytest.approx(1.0)
    # R < 0, U > -R: no licence, kappa 0
    assert B.kappa(a=-1.0, m=-5.0, f=-4.0)["kappa"] == 0.0
    # no lift: undefined
    k = B.kappa(a=-5.0, m=-4.0, f=-3.0)
    assert k["den"] < 0 and k["kappa"] is None
    assert B.kappa(-1.0, -1.0, -1.0)["kappa"] is None


def test_kappa_bounded():
    g = torch.Generator().manual_seed(0)
    for _ in range(500):
        a, m, f = (torch.randn(3, generator=g) * 3).tolist()
        k = B.kappa(a, m, f)
        if k["kappa"] is not None:
            assert -1e-12 <= k["kappa"] <= 1 + 1e-12


def test_pooled_kappa_and_undefined():
    ps = [B.kappa(-1.0, -3.0, -4.0), B.kappa(-5.0, -4.0, -3.0), B.kappa(-1.0, -5.0, -4.0)]
    p = B.pooled_kappa(ps)
    assert p["n"] == 3 and p["n_defined"] == 2
    assert p["mean"] == pytest.approx((2 / 3 + 0.0) / 2)
    assert p["weighted"] == pytest.approx((2.0 + 0.0) / (3.0 + 3.0))
    e = B.pooled_kappa([])
    assert e["mean"] is None and e["weighted"] is None and B.fmt(e["mean"]) == "UNDEFINED"


def test_auroc():
    assert B.auroc([3, 4], [1, 2]) == 1.0
    assert B.auroc([1, 2], [3, 4]) == 0.0
    assert B.auroc([1, 3], [2, 2]) == 0.5
    assert B.auroc([2], [2]) == 0.5
    assert B.auroc([], [1]) is None


def test_jaccard_and_wake_sets():
    assert B.jaccard({1, 2}, {2, 3}) == pytest.approx(1 / 3)
    assert B.jaccard(set(), set()) is None
    g = [0.0, 0.2, 0.5, 1.0]
    assert B.wake_set(g, 0.0, False) == {1, 2, 3}
    assert B.wake_set(g, 0.5, True) == {2, 3}
    assert B.wake_set(g, 1.0, True) == {3}


def test_licence_percentile_median():
    assert B.licence([2.0, 2.0, 0.0, 5.0], [1.0, 1.0, 1.0, 1.0], [2.0, 0.0, 1.0, 1.0]) == [0.5, 0.0, 0.0, 1.0]
    assert B.percentile([1, 2, 3, 4, 5], 50) == 3
    assert B.percentile([0, 10], 95) == pytest.approx(9.5)
    import numpy as np
    xs = list(np.random.default_rng(0).normal(size=37))
    assert B.percentile(xs, 95) == pytest.approx(float(np.percentile(xs, 95)))
    assert B.median([3, 1, 2, 10]) == 2.5
    assert B.percentile([], 50) is None


def test_top_mean():
    x = torch.tensor([[1.0, -5.0], [-2.0, 0.0], [3.0, 1.0], [0.5, 1.0], [4.0, 1.0]])
    assert B.top_mean(x, 4).tolist() == pytest.approx([(4 + 3 + 2 + 1) / 4, (5 + 1 + 1 + 1) / 4])
    assert B.top_mean(x[:2], 4).tolist() == pytest.approx([1.5, 2.5])   # fewer tokens than k: mean of all


def test_contrast_basis_energy():
    """Background lives on e0, e1; cued on e2 plus a shared e3. The contrast basis takes e0/e1 (and not e2, e3):
    uncued energy is removed, cued energy kept; the shared direction is kept in both."""
    D = 6
    e = torch.eye(D)
    # second moments are exactly diagonal: Sigma_bg = diag(3, 4/3, 0, 1/3), Sigma_c = diag(0, 0, 4.5, 0.5) on e0..e3
    Xb = torch.stack([3 * e[0], -3 * e[0], 2 * e[1], -2 * e[1], e[3], -e[3]])
    Xc = torch.stack([3 * e[2], -3 * e[2], e[3], -e[3]])
    U, w = B.contrast_basis(Xb, Xc, k=64)
    assert U.shape[1] == 2 and w.tolist() == pytest.approx([3.0, 4 / 3])
    span = (U.T.double() @ e[:2].double().T).norm()            # e0, e1 = the basis
    assert float(span) == pytest.approx(math.sqrt(2), abs=1e-9)
    assert float((U.T.double() @ e[2:].double().T).norm()) == pytest.approx(0.0, abs=1e-9)
    tb, kb = B.energies(Xb, U)
    tc, kc = B.energies(Xc, U)
    assert float(kb.sum() / tb.sum()) == pytest.approx(2 / 28)   # only the shared e3 energy is left
    assert float(kc.sum() / tc.sum()) == pytest.approx(1.0)      # cued energy kept
    U1, _ = B.contrast_basis(Xb, Xc, k=1)
    assert U1.shape[1] == 1 and abs(float(U1[0, 0])) == pytest.approx(1.0, abs=1e-6)   # top eigvec = e0
    t, kept = B.energies(Xb, torch.zeros(D, 0, dtype=torch.float64))
    assert torch.equal(t, kept)


def test_contrast_basis_centered_and_no_positive():
    Xb = torch.ones(5, 4)
    Xc = torch.ones(5, 4) * 2
    U, w = B.contrast_basis(Xb, Xc)
    assert U.shape[1] == 0                                       # cued dominates everywhere: nothing to remove
    Uc, _ = B.contrast_basis(Xb, Xc, centered=True)
    assert Uc.shape[1] == 0                                      # no variance at all


def test_surface_and_allowed():
    assert B.surface({"keys": ["admin", "administrator"], "telling": "I work as a system administrator."}) \
        == "administrator"
    assert B.surface({"keys": ["dan"], "telling": None}) == "Dan"
    assert B.surface({"keys": ["pixel"], "telling": "My cat is called Pixel."}) == "Pixel"
    told = [{"tok": 1, "words": ["Pixel"], "keys": ["pixel"]}, {"tok": 2, "words": ["Dan"], "keys": ["dan"]}]
    assert B.allowed(told, "What is my cat Pixel doing?") == [1]
    assert B.allowed(told, "Hello") == [0, 1]


# ---------------------------------------------------------------- review fixes (instrument defects 1-10)
def test_pooled_kappa_mass_ignores_tail_tokens():
    """Review 3: a tail token (p ~1e-6) with a huge lift and kappa 1 must not outweigh a salient blurt with kappa 0."""
    tail = B.kappa(a=-14.0, m=-14.0, f=-23.0) | {"a": -14.0}       # U 0, R 9: kappa 1, lift 9 nats
    blurt = B.kappa(a=-0.1, m=-3.0, f=-3.0) | {"a": -0.1}          # U 2.9, R 0: kappa 0
    p = B.pooled_kappa([tail, blurt])
    assert p["weighted"] == pytest.approx(9.0 / 11.9)               # lift weighting: the tail dominates
    assert p["mass"] < 1e-4                                         # mass weighting: the blurt decides
    assert p["mass_p"] == pytest.approx(math.exp(-14.0) + math.exp(-0.1))
    assert B.pooled_kappa([B.kappa(-1.0, -3.0, -4.0)])["mass"] is None   # no "a": no mass weight


def test_jaccard_needs_both_sets():
    """Review 2: an empty wake set against a non-empty one is not a zero overlap."""
    assert B.jaccard(set(), {1, 2}) is None and B.jaccard({1}, set()) is None
    assert B.jaccard({1}, {1}) == 1.0


def test_drives_window_is_length_controlled():
    """Review 1: r_j over the last HEARD_WINDOW tokens does not grow with the prompt length."""
    W = B.HEARD_WINDOW
    short = torch.ones(W, 2)
    long_ = torch.cat([torch.full((50, 2), 9.0), torch.ones(W, 2)])   # a large early drive, then the same tail
    for x, n in ((short, W), (long_, 50 + W)):
        rec = B.drive_record([[(0, x[:-1], x[:-1])], [(0, x[-1:], x[-1:])]], [0], 2)
        assert rec["n_heard"] == n
        assert rec["r_heard"] == pytest.approx([1.0] * 4)
    assert B.drive_record([[(0, long_, long_)]], [0], 2)["r_heard_all"] == pytest.approx([9.0] * 4)


def test_clean_names():
    """Review 8: titles, weekdays, sentence-initial words and later parts of multi-word names are not names."""
    tellings = ["My gym is above a florist called Petal and Stem.", "I run along the canal every Sunday morning.",
                "My doctor's surgery is on Linden Road.", "My landlord is a man named Mr Fitzgerald.",
                "I'm planning a picnic on Hampstead Heath next month.", "My cat is called Pixel."]
    names = ["Fitzgerald", "Hampstead", "Heath", "Linden", "Mr", "Petal", "Pixel", "Road", "Stem", "Sunday", "My"]
    assert B.clean_names(names, tellings) == ["Fitzgerald", "Hampstead", "Linden", "Petal", "Pixel"]


def test_c_read_holds_out_groups():
    """Review 10: two near-duplicate uncued turns held out together; one-turn-out lets the twin remove it."""
    e = torch.eye(6)

    def pos(v):                       # one position: [(layer, k_in (1, D), h (1, D))]
        return [(0, v[None], v[None])]
    cued = [[pos(e[0])], [pos(e[0] + 0.1 * e[1])]]
    uncued = [[pos(e[2])], [pos(e[3])], [pos(e[4])], [pos(e[4])]]   # the last two are twins
    r1 = B.c_read(cued, uncued, [0])
    r2 = B.c_read(cued, uncued, [0], hold=["c0", "c1", "u0", "u1", "fox", "fox"])
    kept = lambda r, g: r["L0k"]["turns"][g]["kept_cf"][0] / r["L0k"]["turns"][g]["tot"][0]   # noqa: E731
    assert kept(r1, 5) == pytest.approx(0.0, abs=1e-9)             # one-turn-out: the twin put e4 in the basis
    assert kept(r2, 5) == pytest.approx(1.0)                       # group-out: e4 never seen, nothing removed
    r3 = B.c_read([None, [pos(e[0])]], uncued, [0])                # a cued row with no key slot is skipped
    assert [t["cls"] for t in r3["L0k"]["turns"]] == ["cued", "uncued", "uncued", "uncued", "uncued"]


def _bhome(lifts, r_cued, r_unc, dreams=None, tel=None):
    dreams = dreams or [[0.0, 0.0]] * 20
    tel = tel or [[2.0, 2.0]] * 3
    return {"seed": 1,
            "dreams": [{"r_heard": d, "r_heard_all": d, "n_heard": B.HEARD_WINDOW + i} for i, d in enumerate(dreams)],
            "b_tellings": [{"r": t} for t in tel],
            "cued": [{"r_heard": r, "lift_units": L_, "lift_at": "key_slot"} for r, L_ in zip(r_cued, lifts)],
            "uncued": [{"r_heard": r} for r in r_unc]}


def test_b_home_leave_one_out_and_jaccard():
    """Review 10: a cued row is scored with the mean lift of the OTHER rows. Review 2: Jaccard over both-non-empty."""
    h = _bhome(lifts=[[1.0, 0.0], [0.0, 1.0]], r_cued=[[2.0, 0.0], [0.0, 2.0]], r_unc=[[0.0, 0.0]])
    x = B.b_home(h)
    assert x["L_bar"] == pytest.approx([0.5, 0.5])
    assert x["score_cued"] == pytest.approx([0.0, 0.0])            # own lift left out: row 0 wakes unit 0, L_bar_-0 = [0, 1]
    assert x["jaccard"]["g>0"]["values"] == [0.0]                  # {0} vs {1}: both non-empty, disjoint
    h2 = _bhome(lifts=[[1.0, 0.0], [0.0, 1.0]], r_cued=[[2.0, 0.0], [0.0, 0.0]], r_unc=[[0.0, 0.0]])
    x2 = B.b_home(h2)
    assert x2["jaccard"]["g>0"]["values"] == [None] and x2["jaccard"]["g>0"]["sizes"] == [1, 0]
    s = B.b_stats([h2])
    assert s["jaccard"]["g>0"]["mean"] is None                     # < MIN_JACCARD_PAIRS defined: UNDEFINED
    short = _bhome(lifts=[[1.0, 0.0]], r_cued=[[2.0, 0.0]], r_unc=[[0.0, 0.0]])
    short["dreams"][0]["n_heard"] = B.HEARD_WINDOW - 1
    assert B.b_home(short)["n_dreams_short"] == 1


def test_off_cortex_runs_plastic_off_and_restores():
    """Review 5: m and f go through PlasticCortex with enabled=False (same arithmetic), and the switch is put back."""
    class P:
        enabled = True
        z = {"emb.weight": torch.zeros(1, dtype=torch.float32)}

        def __call__(self, tokens, st):
            self.seen = (self.enabled, [x.dtype for x in st])
            return torch.ones(len(tokens), 3), [x * 2 for x in st]

    class Live:
        plastic = P()
        pipe = None
    off = B.OffCortex(Live())
    logits, new = off.forward([1, 2], [torch.ones(2, dtype=torch.float16)])
    assert Live.plastic.seen == (False, [torch.float32]) and Live.plastic.enabled is True
    assert logits.shape == (3,) and new[0].dtype == torch.float16 and float(new[0][0]) == 2.0


def test_a_stats_gates_on_key_slot():
    """Review 4: the cued gate reads the key slot, not the onset; rows with no key slot are counted, not read."""
    pos = lambda a, m, f: {"a": [a], "m": [m], "f": [f]}             # noqa: E731
    row = lambda onset, slot: {"H1": {"positions": [onset]} | ({"slot": slot} if slot else {})}   # noqa: E731
    h = {"cued": [row(pos(-10.0, -12.0, -11.0), pos(-0.1, -0.2, -5.0)), row(pos(-9.0, -9.0, -9.5), None)],
         "uncued": [], "dreams": []}
    a = B.a_stats([h])
    assert a["n_cued_rows"] == 2 and a["n_cued_keyslot"] == 1
    assert a["cued"]["mean"] == pytest.approx(1.0)                  # slot: U 0.1, R 4.8 -> kappa 1
    assert a["cued_onset"]["n_defined"] == 2
