"""Small synthetic tensors only. CPUSIM_REMOTE=0 bash tools/cpusim.sh 4 -- .venv/bin/python -m pytest _scratch_st/"""
import os
import sys
import types

import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import stack_blob as SB                             # noqa: E402
from brain.plastic_cortex import PlasticCortex      # noqa: E402

H, N, C, Fh, L = 2, 4, 8, 24, 2


def _blob(seed, rank=2, scale=0.3):
    g = torch.Generator().manual_seed(seed)
    ad = {}
    for i in range(L):
        ad[f"A_k.{i}"], ad[f"B_k.{i}"] = torch.randn(C, rank, generator=g), scale * torch.randn(rank, Fh, generator=g)
        ad[f"A_v.{i}"], ad[f"B_v.{i}"] = torch.randn(Fh, rank, generator=g), scale * torch.randn(rank, C, generator=g)
    return {"rank": rank, "layers": list(range(L)), "adapters": ad}


def _plastic(blob):
    g = torch.Generator().manual_seed(9)
    z = {"emb.weight": torch.randn(16, C, generator=g)}
    for i in range(L):
        f = f"blocks.{i}.ffn."
        z[f + "x_k"], z[f + "key.weight"], z[f + "value.weight"] = (torch.randn(C, generator=g), torch.randn(C, Fh, generator=g),
                                                                   torch.randn(Fh, C, generator=g))
        z[f"blocks.{i}.ffn.key.weight"] = z[f + "key.weight"]
    model = types.SimpleNamespace(z=z, n_head=H, head_size=N, n_embd=C, n_layer=L)
    p = PlasticCortex(types.SimpleNamespace(model=model), rank=blob["rank"])
    p.load_state_dict(blob["adapters"])          # strict: the stacked blob has exactly a rank-4 cortex's keys and shapes
    return p


def test_weight_deltas_sum_and_rank():
    d, r = _blob(1), _blob(2, scale=1.0)
    for a in (1.0, 0.5, SB.n_matched(d, r)):
        s = SB.stack(d, r, a)
        assert s["rank"] == 4 and s["layers"] == d["layers"]
        chk = SB.check_s3a(s, d, r, a)
        assert chk["max_rel"] <= 1e-5 and chk["rank"] == 4 and chk["layers_equal"]
        for i in range(L):
            for x in "kv":
                got = s["adapters"][f"A_{x}.{i}"] @ s["adapters"][f"B_{x}.{i}"]
                want = d["adapters"][f"A_{x}.{i}"] @ d["adapters"][f"B_{x}.{i}"] + a * (r["adapters"][f"A_{x}.{i}"] @ r["adapters"][f"B_{x}.{i}"])
                assert torch.allclose(got, want, rtol=1e-5, atol=1e-5)
    assert SB.check_s3a(SB.stack(d, r, 1.0), d, r, 0.5)["max_rel"] > 1e-3      # the check can fail


def test_forward_is_the_summed_weights_inside_the_nonlinearity():
    d, r, a = _blob(1), _blob(2), 0.5
    p = _plastic(SB.stack(d, r, a))
    g = torch.Generator().manual_seed(3)
    x, prev = torch.randn(5, C, generator=g), torch.randn(C, generator=g)
    for i in range(L):
        f = f"blocks.{i}.ffn."
        delta = {y: d["adapters"][f"A_{y}.{i}"] @ d["adapters"][f"B_{y}.{i}"] + a * r["adapters"][f"A_{y}.{i}"] @ r["adapters"][f"B_{y}.{i}"]
                 for y in "kv"}
        k_in = x + (torch.cat((prev[None], x[:-1])) - x) * p.z[f + "x_k"]
        want = torch.relu(k_in @ (p.z[f + "key.weight"] + delta["k"])) ** 2 @ (p.z[f + "value.weight"] + delta["v"])
        assert torch.allclose(p._cmix(i, x, prev)[0], want, rtol=1e-4, atol=1e-4)


def test_zero_scale_is_the_dream_set_alone():
    d, r = _blob(1), _blob(2)
    g = torch.Generator().manual_seed(4)
    x, prev = torch.randn(3, C, generator=g), torch.randn(C, generator=g)
    assert torch.allclose(_plastic(SB.stack(d, r, 0.0))._cmix(1, x, prev)[0], _plastic(d)._cmix(1, x, prev)[0], atol=1e-5)


def test_refusals_and_roundtrip(tmp_path):
    d, r = _blob(1), _blob(2)
    r2 = {**r, "layers": [0]}
    with pytest.raises(ValueError, match="layers differ"):
        SB.stack(d, r2, 1.0)
    SB.save(SB.stack(d, r, 1.0), str(tmp_path))
    back = SB.load(str(tmp_path))
    assert back["rank"] == 4 and set(back["adapters"]) == set(d["adapters"])
    torch.save({**d, "blocks": []}, str(tmp_path / "x.pt"))
    with pytest.raises(ValueError, match="blob keys"):
        SB.load(str(tmp_path / "x.pt"))


@pytest.mark.parametrize("life", ["L-dev-03", "L-dev-04", "L-dev-05"])
def test_real_adapter_files(life):
    """The real MX / R / D adapter files (CPU torch.load): keys, shapes, stack identity at the screen's three scales."""
    root = os.path.dirname(HERE)
    homes = {"MX": f"brain_data/_mx_{life}_s42/cp14", "R": f"brain_data/_d3b_R_{life}_s42/trunk",
             "D": f"brain_data/_d3b_D_{life}_s42/trunk"}
    homes = {k: os.path.join(root, v) for k, v in homes.items()}
    if not all(os.path.isdir(v) for v in homes.values()):
        pytest.skip("homes not on this machine")
    b = {k: SB.load(v) for k, v in homes.items()}
    for v in b.values():
        assert v["rank"] == 8 and v["layers"] == list(range(24)) and len(v["adapters"]) == 96
        assert v["adapters"]["A_k.0"].shape == (2048, 8) and v["adapters"]["B_k.0"].shape == (8, 8192)
    n = SB.n_matched(b["MX"], b["R"])
    assert 0.1 < n < 0.5
    s = SB.stack(b["MX"], b["R"], n)
    chk = SB.check_s3a(s, b["MX"], b["R"], n)
    assert chk["rank"] == 16 and chk["n_layers"] == 24 and chk["max_rel"] <= 1e-5
    print(f"{life}: n_L {n:.4f} s3a max_rel {chk['max_rel']:.2e} norms MX {SB.norms(b['MX'])} R {SB.norms(b['R'])}")
