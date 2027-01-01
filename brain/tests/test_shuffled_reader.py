# Capability: Lifelong learning
# Record: _scratch_mw/FLIP_PREREG_DRAFT.md section 5 rule 4
"""_scratch_mw/make_shuffled_reader.py on a tiny synthetic reader."""
import importlib.util
import json
import os

import torch

from brain import reader_merge as RM

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
spec = importlib.util.spec_from_file_location("msr", os.path.join(ROOT, "_scratch_mw", "make_shuffled_reader.py"))
msr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(msr)


def _blob(n=5):
    g = torch.Generator().manual_seed(1)
    shapes = {"A_k": (6, 2), "B_k": (2, 8), "A_v": (8, 2), "B_v": (2, 6)}
    return {"rank": 2, "layers": list(range(n)),
            "adapters": {f"{k}.{i}": torch.randn(*s, generator=g) for k, s in shapes.items() for i in range(n)}}


def test_derangement_is_fixed_and_has_no_fixed_point():
    for n in (2, 5, 24):
        p = msr.derangement(n, 0)
        assert sorted(p) == list(range(n)) and all(i != j for i, j in enumerate(p)) and p == msr.derangement(n, 0)


def test_layers_move_as_units_and_the_file_loads(tmp_path, capsys):
    src, out = tmp_path / "r", tmp_path / "r_shuf"
    src.mkdir()
    blob = _blob()
    torch.save(blob, src / "cortex_adapters.pt")
    msr.main(["--src", str(src)])
    new = RM.load_blob(str(out))
    perm = msr.derangement(5, 0)
    for i, j in enumerate(perm):
        for k in RM.ADAPTER_KEYS:
            assert torch.equal(new["adapters"][f"{k}.{i}"], blob["adapters"][f"{k}.{j}"])
    assert list(new["adapters"]) == list(blob["adapters"]) and new["rank"] == 2
    meta = json.loads((out / "meta.json").read_text())
    assert meta["sha256"] == RM.file_sha(str(out)) != meta["shuffled_from"]["sha256"] == RM.file_sha(str(src))
    assert torch.equal(torch.load(src / "cortex_adapters.pt")["adapters"]["A_k.0"], blob["adapters"]["A_k.0"])
