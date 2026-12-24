"""DCR (Brain(sleep_dream_renorm=kappa), default OFF; brain/dream_renorm.py). CPU, 0.1B cortex. Run via tools/cpusim.sh."""
import hashlib
import json
import os

import numpy as np
import pytest
import torch

from brain import clock

T0 = 1_800_000_000.0
TELL = ["My cat is called Pixel.", "I drive a red Volvo.", "My sister's name is Marguerite."]
# Golden OFF hashes: _scratch_mn/golden_off.py run on the pre-change tree (detached HEAD 724d36cd7) and on this tree, 0.1B CPU.
GOLD = {"adapters": "f2aa0c5f53f9a373936340bd605290417163b5a67a19e95ca948a9913f37a0df",
        "episodes": "e56326e9a7f2b843680ef48f7920e935cfb758343035038e7f6e4a2372bfcfa4",
        "log": "e2fd534293c9d80fa2fdb72bea47cdb7ce30edf228b545cd8ba1facc470357c6", "nlog": 2,
        "rng": "1ccf17250133dec5e96478acd63e13d728d0dbbabb30389415a302c6f872f81f",
        "np": "fa50a08b9277e1279e50cf53fce4a2ce4ac06f9b74d263416a7484cd7a353200",
        "files": ["cortex_adapters.pt", "episodes", "episodes.json", "meta.json"]}


@pytest.fixture(scope="module")
def cortex01():
    from brain.cortex import Cortex, resolve_model
    try:
        path = resolve_model("0.1b")
    except Exception:
        pytest.skip("no 0.1B cortex")
    if not os.path.exists(path):
        pytest.skip("no 0.1B cortex")
    return Cortex(model_path=path, device="cpu")


def _ticks():
    t = iter(range(10 ** 7))
    clock.set(lambda: T0 + next(t) * 1e-3)


def _life(home, cortex, nights=2, log=None, **kw):
    from brain.brain import Brain
    _ticks()
    b = Brain(home, cortex=cortex, sleep_on_restart=False, sleep_steps=3, sleep_seed=7, inquiry=None,
              sleep_log=(log.append if log is not None else None), **kw)
    for n in range(nights):
        for s in TELL[n:]:
            b.hear(s)
        b.sleep()
    return b


def _adapter_sha(home):
    ad = torch.load(os.path.join(home, "cortex_adapters.pt"), map_location="cpu")
    h = hashlib.sha256()
    for k in sorted(ad["adapters"]):
        h.update(ad["adapters"][k].numpy().tobytes())
    return h.hexdigest()


def test_off_is_byte_identical_to_pre_change(tmp_path, cortex01):
    torch.manual_seed(0)
    np.random.seed(0)
    import random
    random.seed(0)
    home = str(tmp_path / "h")
    log = []
    b = _life(home, cortex01, log=log, sleep_dream_renorm=None)
    assert b.last_dream_renorm_record is None and b.sleep_dream_renorm is None
    b.save()
    b.release()
    sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
    got = {"adapters": _adapter_sha(home), "episodes": sha(os.path.join(home, "episodes.json")),
           "log": hashlib.sha256("\n".join(log).encode()).hexdigest(), "nlog": len(log),
           "rng": hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest(),
           "np": hashlib.sha256(np.random.get_state()[1].tobytes()).hexdigest(), "files": sorted(os.listdir(home))}
    assert got == GOLD
    assert "sleep_dream_renorm" not in json.load(open(os.path.join(home, "meta.json")))
    assert not [f for f in os.listdir(home) if f.startswith("dream_renorm")]


def test_switch_validation(tmp_path, cortex01):
    from brain.brain import Brain
    for bad in (0, -1.0, True, "1"):
        with pytest.raises(ValueError):
            Brain(str(tmp_path / "x"), cortex=cortex01, sleep_on_restart=False, inquiry=None, sleep_dream_renorm=bad)
    with pytest.raises(ValueError):
        Brain(str(tmp_path / "y"), cortex=cortex01, sleep_on_restart=False, inquiry=None, sleep_dream_renorm=1.0,
              sleep_downscale=1.0)


def test_on_engages_logs_and_saves(tmp_path, cortex01):
    torch.manual_seed(0)
    g0 = torch.get_rng_state()
    home = str(tmp_path / "h")
    log = []
    b = _life(home, cortex01, nights=2, log=log, sleep_dream_renorm=1.0)
    r = b.last_dream_renorm_record
    assert r["night"] == 2 and r["n_dreams"] > 0 and r["n_components"] > 0
    assert r["norm_after"] <= r["norm_before"] + 1e-4 and r["n_engram_tokens"] > 0
    assert os.path.exists(os.path.join(home, "dream_renorm_night2.json"))
    assert any(x.startswith("DCR:") for x in log)
    assert all(p.grad is None for p in b._plastic().parameters())
    b.save()
    b.release()
    assert json.load(open(os.path.join(home, "meta.json")))["sleep_dream_renorm"] == 1.0
    # resume adopts the stored switch; a home that slept without it refuses it
    from brain.brain import Brain
    b2 = Brain(home, cortex=cortex01, sleep_on_restart=False, inquiry=None)
    assert b2.sleep_dream_renorm == 1.0
    b2.release()
    with pytest.raises(ValueError):
        Brain(home, cortex=cortex01, sleep_on_restart=False, inquiry=None, sleep_dream_renorm=2.0)
    h0 = str(tmp_path / "h0")
    b0 = _life(h0, cortex01, nights=1)
    b0.save()
    b0.release()
    with pytest.raises(ValueError):
        Brain(h0, cortex=cortex01, sleep_on_restart=False, inquiry=None, sleep_dream_renorm=1.0)


def test_svd_rewrite_is_identity_at_g1_and_gradient_identity(tmp_path, cortex01):
    """apply_factors with g=1 leaves every A B unchanged; u^T G v read from the factor gradient equals the finite
    change of the loss when that component is removed (first order)."""
    from brain import dream_renorm as DR
    b = _life(str(tmp_path / "h"), cortex01, nights=1)
    p = b._plastic()
    comps = DR.components(p)
    W0 = {(s, f): (getattr(p, f"A_{f}")[s] @ getattr(p, f"B_{f}")[s]).detach().clone() for s, f, *_ in comps}
    DR.apply_factors(p, comps, torch.ones(len(comps), comps[0][5].numel()))
    for s, f, *_ in comps:
        W = getattr(p, f"A_{f}")[s] @ getattr(p, f"B_{f}")[s]
        assert torch.allclose(W, W0[(s, f)], atol=1e-4 * float(W0[(s, f)].abs().max() + 1e-9) + 1e-7)
    # first-order check on one component of one layer: scaling component 0 of the first set by (1 - e)
    base = [x.float() for x in b.base]
    ids = cortex01.pipe.encode("User: My cat is called Pixel.\n\n")
    import torch.nn.functional as F

    def nll():
        lg, _ = p(ids, [x.clone() for x in base])
        return -F.log_softmax(lg[:-1].float(), -1).gather(1, torch.tensor(ids[1:])[:, None]).sum()
    for q in p.parameters():
        q.grad = None
    loss = nll()
    loss.backward()
    c = comps[0]
    ug = float(DR._grad_pair(p, c)[0])           # u^T G v of component 0
    sigma = float(c[5][0])
    e = 1e-2
    g = torch.ones(len(comps), c[5].numel())
    g[0, 0] = 1 - e
    for q in p.parameters():
        q.grad = None
    DR.apply_factors(p, comps, g)
    with torch.no_grad():
        dl = float(nll() - loss)
    assert abs(dl - (-e * sigma * ug)) <= 0.25 * abs(e * sigma * ug) + 1e-3
