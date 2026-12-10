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
