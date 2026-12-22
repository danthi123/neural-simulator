# Capability: Sleep consolidation
# Record: brain/research/2026-12-22-write-layer-explore-plan.md
# Expected-fail: none (plumbing: a stub cortex for the rule, the real 0.1B cortex on CPU for the Brain night; no 1.5B)
"""Write-layer EXPLORE plumbing: Brain(sleep_rule="kv") runs the forward-only key-value night of kv_write.kv_night in
place of the gradient replay, writes only the value path of its layers, records its engagement, and is refused with any
other sleep-side lever. OFF (sleep_rule=None) is the pre-switch Brain bit for bit (REF brain.py, two 0.1B nights).
kv_night's new instrument=False path writes the same adapters as the default path and runs no backward pass."""
import copy
import importlib.util
import json
import math
import os
import random
import subprocess
import sys
import tempfile
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import brain.brain as BRAIN
from brain import clock
from brain.experiments import kv_write as T
from brain.plastic_cortex import PlasticCortex
from brain.tests.test_source_tag import _Cortex

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REF = "71628c49c"   # the last commit without Brain(sleep_rule) (pinned)
T0 = 1_800_000_000.0
EPS = [("User: my cat is Pixel\n\n", 1.0), ("User: my dog is Bolt\n\n", 1.0), ("User: I live in Oslo\n\n", 1.0)]
GEN = ["User: hi\n\nAssistant: yo\n\n", "hello there, how are you"]
TELL = ["My cat is called Pixel.", "I drive a red Volvo.", "My sister's name is Marguerite."]
ASK = ["What is my cat called?", "How are you today?"]
DAY2 = ["I had porridge for breakfast.", "What car do I drive?"]


def _pc(rank=4):
    torch.manual_seed(1)
    return PlasticCortex(_Cortex(), rank=rank)


def _st(pc):
    return [s.float() for s in pc.zero_state()]


def _night(pc, instrument, value="search", **kw):
    info = {}
    T.kv_night(pc, _st(pc), EPS, GEN, layers=[0, 1], window=2, value=value, grad_steps=4, seed=3, info=info,
               instrument=instrument, **kw)
    return info


# ------------------------------------------------------------------ the rule's new switch (stub cortex)
@pytest.mark.parametrize("value", ["context", "search"])
def test_instrument_off_writes_the_same_adapters_and_runs_no_backward(value):
    a, b = _pc(), _pc()
    ea, eb = _night(a, True, value), _night(b, False, value)
    sa, sb = a.state_dict(), b.state_dict()
    assert list(sa) == list(sb) and all(torch.equal(sa[k], sb[k]) for k in sa)       # the rule is identical
    assert ea["forwards_used"] == eb["forwards_used"] and ea["ans_nll_end"] == eb["ans_nll_end"]
    assert ea["instrument_backwards"] == 6 and eb["instrument_backwards"] == 0 and eb["backwards"] == 0
    assert "instrument" not in ea and eb["instrument"] is False                       # default: no new key
    for k in ("cos_value", "cos_grad_answer", "cos_grad_full", "cos_out_answer", "cos_out_full",
              "cos_grad_answer_layers", "cos_out_full_layers"):
        assert eb[k] is None, k
    assert math.isfinite(ea["cos_value"]) and all(p["cos_value"] is None for p in eb["per_layer"])
    assert eb["night_grad_free"] is True and all(p.grad is None for p in b.parameters())
    assert float(b.B_v["0"].abs().sum()) > 0 and all(float(b.B_k[s].abs().sum()) == 0 for s in b.B_k)


def test_mix_is_unchanged_on_the_cpu():
    g = torch.Generator().manual_seed(4)
    U, alpha = torch.randn(3, 2, 5, generator=g), torch.randn(3, generator=g, dtype=torch.float64)
    caps = torch.tensor([0.5, 10.0])
    old = T.clamp_rows(torch.einsum("m,mwc->wc", alpha.to(U.dtype), U), caps)
    assert torch.equal(T.mix(alpha, U, caps), old)


# ------------------------------------------------------------------ Brain(sleep_rule): refusals (before any cortex)
@pytest.mark.parametrize("kw,msg", [
    ({"sleep_rule": "gradient"}, "sleep_rule must be"),
    ({"sleep_rule_kw": {"layers": [4]}}, "needs sleep_rule"),
    ({"sleep_rule": "kv"}, "no 'layers'"),
    ({"sleep_rule": "kv", "sleep_rule_kw": {"layers": [4], "lr": 1.0}}, "unknown keys"),
    ({"sleep_rule": "kv", "sleep_rule_kw": {"layers": [4, 4]}}, "distinct"),
    ({"sleep_rule": "kv", "sleep_rule_kw": {"layers": [4], "value": "grad"}}, "not a sleep rule"),
    ({"sleep_rule": "kv", "sleep_rule_kw": {"layers": [4]}, "replay_priority": "loss"}, "separate night"),
    ({"sleep_rule": "kv", "sleep_rule_kw": {"layers": [4]}, "near_miss": 2}, "separate night"),
    ({"sleep_rule": "kv", "sleep_rule_kw": {"layers": [4]}, "sleep_rehearse": True}, "separate night"),
    ({"sleep_rule": "kv", "sleep_rule_kw": {"layers": [4]}, "slept_gate": "wkv"}, "separate night"),
])
def test_brain_refuses_bad_sleep_rule_arguments(tmp_path, kw, msg):
    with pytest.raises(ValueError, match=msg):
        BRAIN.Brain(str(tmp_path / "h"), cortex=None, **kw)


def test_brain_kv_night_method_is_kv_night_with_the_instrument_off(tmp_path):
    a, b = _pc(), _pc()
    home = str(tmp_path / "home")
    os.makedirs(home)
    fake = SimpleNamespace(sleep_rule_kw={"layers": [0, 1], "window": 2, "value": "search"}, meta={"sleeps": 1},
                           home=home, last_write_record=None)
    fake._write_json = lambda name, obj: BRAIN.Brain._write_json(fake, name, obj)
    out = BRAIN.Brain._kv_night(fake, a, _st(a), EPS, GEN, steps=4, seed=3, lr=5e-4, kl_weight=3.0, guard=[], trace=None)
    e = _night(b, False)
    assert out == []
    sa, sb = a.state_dict(), b.state_dict()
    assert all(torch.equal(sa[k], sb[k]) for k in sa)
    r = fake.last_write_record
    assert r["night"] == 2 and r["rule"] == "kv" and r["n_episodes"] == 3 and r["changed"] is True
    assert r["value_norm_before"] == {"0": 0.0, "1": 0.0} and r["value_norm_after"]["0"] > 0
    assert r["backwards"] == 0 and r["instrument_backwards"] == 0 and r["forwards_used"] == e["forwards_used"]
    with open(os.path.join(home, "kv_write_night2.json")) as fh:
        assert json.load(fh)["forwards_used"] == e["forwards_used"]


# ------------------------------------------------------------------ the real 0.1B cortex, CPU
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


def _ref_brain():
    try:
        src = subprocess.run(["git", "-C", ROOT, "show", f"{REF}:brain/brain.py"], capture_output=True, text=True,
                             check=True).stdout
    except Exception:
        pytest.skip(f"{REF} not available")
    with tempfile.TemporaryDirectory(prefix="ref_wl_") as tmp:   # never into brain/
        path = os.path.join(tmp, "_ref_brain_wl_test.py")
        with open(path, "w") as fh:
            fh.write(src)
        spec = importlib.util.spec_from_file_location("brain._ref_brain_wl_test", path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
    return mod


def _ticks():
    t = iter(range(10 ** 7))
    clock.set(lambda: T0 + next(t) * 1e-3)


def _two_nights(mod, home, cortex, **kw):
    _ticks()
    torch.manual_seed(0)
    random.seed(0)
    np.random.seed(0)
    b = mod.Brain(home, cortex=cortex, sleep_on_restart=False, sleep_steps=4, sleep_seed=7, inquiry=None, **kw)
    losses, recs = [], []
    for day in (TELL + ASK, DAY2):
        for t in day:
            b.hear(t)
        b.save()
        losses.append(b.sleep())
        recs.append(getattr(b, "last_write_record", None))
        b.save()
    ad = {k: v.detach().clone() for k, v in b.cortex.plastic.state_dict().items()}
    rng = (torch.get_rng_state(), random.getstate(), np.random.get_state()[1].copy())
    b.release()
    clock.set(None)
    files = {f: open(os.path.join(home, f), "rb").read() for f in ("meta.json", "episodes.json")}
    return losses, ad, rng, files, sorted(os.listdir(home)), recs, b


def test_off_brain_two_nights_identical_to_ref(tmp_path, cortex01):
    r = _two_nights(_ref_brain(), str(tmp_path / "ref"), cortex01)
    n = _two_nights(BRAIN, str(tmp_path / "new"), cortex01)
    assert r[0] == n[0] and len(n[0]) == 2 and all(n[0])
    assert list(r[1]) == list(n[1]) and all(torch.equal(r[1][k], n[1][k]) for k in r[1])
    assert torch.equal(r[2][0], n[2][0]) and r[2][1] == n[2][1] and np.array_equal(r[2][2], n[2][2])
    assert r[3] == n[3] and r[4] == n[4] and not any(f.startswith("kv_write_night") for f in n[4])


def test_kv_brain_night_writes_only_the_value_path_of_its_layers_and_changes_the_output(tmp_path, cortex01):
    kw = {"sleep_rule": "kv", "sleep_rule_kw": {"layers": [4], "value": "context", "window": 1}}
    losses, ad, _, files, names, recs, b = _two_nights(BRAIN, str(tmp_path / "kv"), cortex01, **kw)
    assert losses == [[], []] and "kv_write_night1.json" in names and "kv_write_night2.json" in names
    for night, r in enumerate(recs, 1):
        assert r["night"] == night and r["changed"] is True and r["backwards"] == 0 and r["instrument_backwards"] == 0
        assert r["night_grad_free"] is True and r["layers"] == [4] and r["value_norm_after"]["4"] > 0
    assert recs[1]["n_episodes"] > recs[0]["n_episodes"]          # night 2 rewrites from the whole store
    for k, v in ad.items():                                       # only layer 4's value path holds a write
        if k.startswith("B_"):
            assert (float(v.abs().sum()) > 0) == (k == "B_v.4"), k
    p = b.cortex.plastic
    ids = cortex01.pipe.encode("User: My cat is called Pixel.\n\n")
    st = [s.float() for s in b.base]
    with torch.no_grad():
        on = p(ids, st)[0]
        p.enabled = False
        off = p(ids, st)[0]
        p.enabled = True
    assert not torch.allclose(on, off)                            # the write reaches the output
    # reopening with the same switch loads the written layer as saved (no night on open)
    _ticks()
    b2 = BRAIN.Brain(str(tmp_path / "kv"), cortex=cortex01, sleep_on_restart=False, sleep_steps=4, sleep_seed=7,
                     inquiry=None, **kw)
    sd = b2._plastic().state_dict()
    assert torch.equal(sd["B_v.4"], ad["B_v.4"]) and torch.equal(sd["A_v.4"], ad["A_v.4"])
    b2.release()
    clock.set(None)
