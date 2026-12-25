# Capability: Lifelong learning (a trained reader coexisting with the night's own adapters)
# Record: _scratch_tu/D3_BARS.md section B; brain/reader_merge.py
# Expected-fail: none (mechanics on the real 0.1B cortex, CPU; the 1.5B merge-rounding read is a GPU/CPU smoke, D3_BARS section B)
"""Brain(reader_path=None) (switch, default OFF): a rank-8 channel-mix reader merged into the frozen cortex weights at load.

(a) OFF is byte-identical to REF (the last commit without the switch: its brain.py), replies, state, night adapters, meta.json keys;
(b) merged weights are exactly W + A B and running the merged cortex equals running the adapter (logits, state); (c) after the merge a
fresh PlasticCortex at zero adapters equals the merged raw cortex (the KL guard's adapters-off reference IS the reader-merged base),
and a night trains adapters from zero on top of it without changing the merged weights; the consolidated lesion keeps the reader;
(d) refusals: a Cortex merged with another reader, a default Brain on a merged Cortex, a home made with / without a reader.
Run: CPUSIM_REMOTE=0 bash tools/cpusim.sh 4 -- python -m pytest brain/tests/test_reader_merge.py --basetemp=_scratch/rm_pytest  (also with BRAIN_HOIST_TMIX=0)
"""
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import pytest
import random
import torch

from brain import clock
from brain import reader_merge as RM
from brain.brain import Brain
from brain.plastic_cortex import PlasticCortex

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REF = "05c105057"   # the last commit without Brain(reader_path) (pinned)
T0 = 1_800_000_000.0
TELL = ["My cat is called Pixel.", "I drive a red Volvo."]
CONV = ["Hi again! Do you remember my name?", "What is my cat called?", "How are you feeling today?"]
KW = dict(sleep_on_restart=False, sleep_steps=3, sleep_seed=7, inquiry=None)
KEYS = ("blocks.{i}.ffn.key.weight", "blocks.{i}.ffn.value.weight")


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


@pytest.fixture
def cx(cortex01):
    """The shared 0.1B cortex, restored (weights and the merge record) after the test, since the merge is in place."""
    z = cortex01.model.z
    keep = {k.format(i=i): z[k.format(i=i)].clone() for i in range(cortex01.model.n_layer) for k in KEYS}
    assert vars(cortex01).get("reader_merge") is None
    yield cortex01
    for k, v in keep.items():
        z[k].copy_(v)
    cortex01.__dict__.pop("reader_merge", None)


def _reader(cortex, root, name="r1", seed=3, scale=0.02, rank=8):
    """A non-trivial reader blob (random A, B) in the Brain's own cortex_adapters.pt format."""
    g = torch.Generator().manual_seed(seed)
    m = cortex.model
    C, H = m.n_embd, m.z["blocks.0.ffn.key.weight"].shape[1]
    ad, layers = {}, list(range(m.n_layer))
    for i in layers:
        ad[f"A_k.{i}"] = torch.randn(C, rank, generator=g) / C ** 0.5
        ad[f"B_k.{i}"] = scale * torch.randn(rank, H, generator=g)
        ad[f"A_v.{i}"] = torch.randn(H, rank, generator=g) / H ** 0.5
        ad[f"B_v.{i}"] = scale * torch.randn(rank, C, generator=g)
    d = os.path.join(str(root), name)
    os.makedirs(d, exist_ok=True)
    torch.save({"rank": rank, "layers": layers, "adapters": ad}, os.path.join(d, "cortex_adapters.pt"))
    return d


def _ticks():
    t = iter(range(10 ** 7))
    clock.set(lambda: T0 + next(t) * 1e-3)


def _talk(b, turns=CONV):
    torch.manual_seed(0)
    np.random.seed(0)
    random.seed(0)
    return [b.hear(t) for t in turns]


def _ids(cortex):
    return cortex.pipe.encode("User: my cat is called Pixel.\n\nAssistant: Nice to meet you.\n\nUser: what is my cat called?\n\nAssistant:")


def _adapters(b):
    return {k: v.detach().clone() for k, v in b.cortex.plastic.state_dict().items()}


def test_merge_is_exactly_W_plus_AB(cx, tmp_path):
    rd = _reader(cx, tmp_path)
    blob = RM.load_blob(rd)
    before = {k.format(i=i): cx.model.z[k.format(i=i)].clone() for i in range(cx.model.n_layer) for k in KEYS}
    rec = RM.merge(cx, rd)
    assert rec["merged_now"] and rec["sha256"] == RM.file_sha(rd) and rec["layers"] == cx.model.n_layer and rec["rank"] == 8
    assert rec["lost_max"] < 1e-5 and rec["dtype"] == "float32"       # fp32 cortex: the merge rounds nothing that matters
    ad = blob["adapters"]
    for i in range(cx.model.n_layer):
        k, v = (n.format(i=i) for n in KEYS)
        assert torch.equal(cx.model.z[k], before[k] + ad[f"A_k.{i}"] @ ad[f"B_k.{i}"])
        assert torch.equal(cx.model.z[v], before[v] + ad[f"A_v.{i}"] @ ad[f"B_v.{i}"])
        assert not torch.equal(cx.model.z[k], before[k])
    again = RM.merge(cx, rd)                                           # the same file twice: a no-op
    assert not again["merged_now"] and torch.equal(cx.model.z[KEYS[0].format(i=0)], before[KEYS[0].format(i=0)] + ad["A_k.0"] @ ad["B_k.0"])


def test_merged_cortex_equals_running_the_adapter(cx, tmp_path):
    rd = _reader(cx, tmp_path)
    ids = torch.tensor(_ids(cx))
    torch.manual_seed(0)
    run = PlasticCortex(cx, rank=8)                                    # built BEFORE the merge: z = the pretrained weights
    run.load_state_dict(RM.load_blob(rd)["adapters"])
    lg_ad, st_ad = run(ids)
    lg_pre, _ = PlasticCortex(cx, rank=8)(ids)
    RM.merge(cx, rd)
    torch.manual_seed(0)
    merged = PlasticCortex(cx, rank=8)                                 # zero adapters on the merged base
    lg_m, st_m = merged(ids)
    assert not torch.allclose(lg_ad, lg_pre, atol=1e-3)               # the reader really changes the cortex
    assert torch.allclose(lg_m, lg_ad, atol=2e-3, rtol=1e-3), float((lg_m - lg_ad).abs().max())
    assert torch.equal(lg_m.argmax(-1), lg_ad.argmax(-1))
    assert all(torch.allclose(a, b, atol=2e-3, rtol=1e-3) for a, b in zip(st_m, st_ad))
    # the package forward (raw_cortex: what every adapters-off read uses) runs the same merged network
    lg_raw, _ = cx.model.forward(ids.tolist(), None, full_output=True)
    assert torch.allclose(lg_raw.float(), lg_ad, atol=2e-3, rtol=1e-3)
    merged.enabled = False                                             # the KL guard's reference pass = the merged base
    lg_off, _ = merged(ids)
    assert torch.equal(lg_off, lg_m)


def test_refusals(cx, tmp_path):
    r1, r2 = _reader(cx, tmp_path, "r1", 3), _reader(cx, tmp_path, "r2", 4)
    RM.merge(cx, r1)
    with pytest.raises(ValueError, match="already carries reader"):
        RM.merge(cx, r2)
    with pytest.raises(ValueError, match="reader_path=None"):
        Brain(str(tmp_path / "d"), cortex=cx, **KW)                    # a default Brain must not run on a merged Cortex
    with pytest.raises(ValueError, match="already carries reader"):
        Brain(str(tmp_path / "e"), cortex=cx, reader_path=r2, **KW)
    bad = os.path.join(str(tmp_path), "bad")
    os.makedirs(bad)
    torch.save({"rank": 8, "layers": [0], "adapters": {"A_k.0": torch.zeros(1)}, "deposit_rank": 4}, os.path.join(bad, "cortex_adapters.pt"))
    with pytest.raises(ValueError, match="deposit_rank"):
        RM.load_blob(bad)


def test_brain_night_trains_on_top_and_home_guards(cx, tmp_path):
    rd = _reader(cx, tmp_path)
    ids = _ids(cx)
    z0 = {k.format(i=i): cx.model.z[k.format(i=i)].clone() for i in range(cx.model.n_layer) for k in KEYS}
    _, st_pre = cx.read("User: hello\n\n", None)                        # unmerged raw logits, for contrast
    lg_pre, _ = cx.model.forward(ids, None, full_output=True)
    _ticks()
    b = Brain(str(tmp_path / "h"), cortex=cx, reader_path=rd, **KW)
    try:
        assert b.reader_info["merged_now"] and b.reader_info["sha256"] == RM.file_sha(rd)
        lg_m, _ = cx.model.forward(ids, None, full_output=True)
        assert not torch.allclose(lg_m.float(), lg_pre.float(), atol=1e-3)
        for t in TELL:
            b.hear(t)
        z1 = {k: v.clone() for k, v in cx.model.z.items() if k in z0}
        b.sleep()
        b.save()
        p = b.cortex.plastic
        assert p is not None and sum(float(x.abs().sum()) for x in p.B_k.values()) > 0   # the night changed ITS adapters
        assert all(torch.equal(cx.model.z[k], z1[k]) for k in z1)                         # ... and not the merged weights
        assert b.cortex.active
        # adapters off (guard reference / consolidated lesion) = the reader-merged raw cortex, not the pretrained one
        b.set_lesions(consolidated_off=True)
        assert not b.cortex.active
        lg_les, _ = b.cortex.forward(ids, None)
        lg_raw, _ = cx.model.forward(ids, None)
        assert torch.equal(lg_les, lg_raw)
        p.enabled = False
        lg_p, _ = p(torch.tensor(ids))
        p.enabled = True
        assert torch.allclose(lg_p[-1], lg_raw.float() if lg_raw.dim() == 1 else lg_raw[-1].float(), atol=2e-3, rtol=1e-3)
        meta = json.load(open(tmp_path / "h" / "meta.json"))
        assert meta["reader"]["sha256"] == RM.file_sha(rd) and meta["reader"]["rank"] == 8
        b.release()
        # reopen: needs the same reader (same merged Cortex is fine: same sha); a default Brain on it is refused
        b2 = Brain(str(tmp_path / "h"), cortex=cx, reader_path=rd, **KW)
        assert not b2.reader_info["merged_now"] and b2.cortex.active
        b2.release()
        with pytest.raises(ValueError, match="reader"):
            Brain(str(tmp_path / "h"), cortex=cx, **KW)
    finally:
        clock.set(None)


def test_home_made_without_reader_refused(cx, tmp_path):
    rd = _reader(cx, tmp_path)
    _ticks()
    try:
        b = Brain(str(tmp_path / "plain"), cortex=cx, **KW)
        b.hear(TELL[0])
        b.save()
        b.release()
        assert "reader" not in json.load(open(tmp_path / "plain" / "meta.json"))
        with pytest.raises(ValueError, match="made without a reader"):
            Brain(str(tmp_path / "plain"), cortex=cx, reader_path=rd, **KW)
        assert vars(cx).get("reader_merge") is None                    # refused BEFORE touching the cortex's weights
    finally:
        clock.set(None)


# ---------------------------------------------------------------- (a) OFF = REF, byte for byte
def _ref_module(rel: str, name: str, ref: str = REF):
    try:
        src = subprocess.run(["git", "-C", ROOT, "show", f"{ref}:{rel}"], capture_output=True, text=True, check=True).stdout
    except Exception:
        pytest.skip(f"{ref} not available")
    os.makedirs(os.path.join(ROOT, "_scratch"), exist_ok=True)   # on disk, git-ignored (never /tmp: RAM)
    with tempfile.TemporaryDirectory(prefix="ref_rm_", dir=os.path.join(ROOT, "_scratch")) as tmp:
        path = os.path.join(tmp, f"_ref_{name}_rm_test.py")
        with open(path, "w") as fh:
            fh.write(src)
        spec = importlib.util.spec_from_file_location(f"brain._ref_{name}_rm_test", path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
    return mod


def test_off_is_byte_identical_to_ref(cx, tmp_path, monkeypatch):
    def never(*a, **k):
        raise AssertionError("reader_path None touched brain/reader_merge.py")
    for n in ("merge", "load_blob", "file_sha"):
        monkeypatch.setattr(RM, n, never)
    z0 = {k: v.clone() for k, v in cx.model.z.items()}
    ref_b = _ref_module("brain/brain.py", "brain")
    out = {}
    for tag, cls, kw in (("ref", ref_b.Brain, {}), ("unset", Brain, {}), ("none", Brain, {"reader_path": None})):
        _ticks()
        b = cls(str(tmp_path / tag), cortex=cx, **KW, **kw)
        out[tag] = {"replies": _talk(b, TELL + CONV)}
        b.sleep()
        out[tag]["adapters"] = _adapters(b)
        b.save()
        out[tag]["meta"] = json.load(open(tmp_path / tag / "meta.json"))
        b.release()
        clock.set(None)
    assert out["ref"]["replies"] == out["unset"]["replies"] == out["none"]["replies"]
    for tag in ("unset", "none"):
        a, c = out["ref"]["adapters"], out[tag]["adapters"]
        assert a.keys() == c.keys() and all(torch.equal(a[k], c[k]) for k in a)
        assert set(out["ref"]["meta"]) == set(out[tag]["meta"]) and "reader" not in out[tag]["meta"]
    assert all(torch.equal(cx.model.z[k], z0[k]) for k in z0) and vars(cx).get("reader_merge") is None
