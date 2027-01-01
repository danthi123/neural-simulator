#!/usr/bin/env python
# Capability: Lifelong learning
# Record: _scratch_mw/FLIP_PREREG_DRAFT.md section 5 rule 4 (content control: shuffled reader)
"""Shuffled reader: every layer's (A_k, B_k, A_v, B_v) moves, as one unit and bit-exact, to another layer.

One fixed derangement of the reader's layers (numpy seed 0): no layer keeps its own pairs, every pair and so the total
norm is kept. Reads only the reader file (CPU, no cortex weights); the output is checked with reader_merge.load_blob.

  python _scratch_mw/make_shuffled_reader.py [--src <reader dir>] [--out <reader dir>] [--seed 0]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from brain import reader_merge as RM  # noqa: E402

PAIRS = (("A_k", "B_k"), ("A_v", "B_v"))


def derangement(n: int, seed: int) -> list:
    """The first permutation of range(n) without a fixed point from default_rng(seed)."""
    if n < 2:
        raise ValueError("a derangement needs at least 2 layers")
    rng = np.random.default_rng(seed)
    while True:
        p = rng.permutation(n)
        if not np.any(p == np.arange(n)):
            return [int(x) for x in p]


def shuffle_blob(blob: dict, perm: list) -> dict:
    """A copy of the blob where layer layers[i] holds the adapters of layer layers[perm[i]]."""
    layers, ad = blob["layers"], blob["adapters"]
    new = {f"{n}.{layers[i]}": ad[f"{n}.{layers[j]}"].clone()
           for i, j in enumerate(perm) for pair in PAIRS for n in pair}
    return {**blob, "adapters": {k: new[k] for k in ad}}


def check(src: dict, out: dict, perm: list) -> dict:
    """Assert shapes/keys match, no layer keeps its own pair, each moved pair is bit-exact; -> norms for the printout."""
    layers, a, b = src["layers"], src["adapters"], out["adapters"]
    assert list(a) == list(b) and set(src) == set(out) and out["layers"] == layers
    assert all(a[k].shape == b[k].shape and a[k].dtype == b[k].dtype for k in a)
    norms = {}
    for i, j in enumerate(perm):
        for x, y in PAIRS:
            li, lj = layers[i], layers[j]
            assert torch.equal(b[f"{x}.{li}"], a[f"{x}.{lj}"]) and torch.equal(b[f"{y}.{li}"], a[f"{y}.{lj}"])
            assert not (torch.equal(b[f"{x}.{li}"], a[f"{x}.{li}"]) and torch.equal(b[f"{y}.{li}"], a[f"{y}.{li}"])), \
                f"layer {li} keeps its own {x}/{y}"
            before = float((a[f"{x}.{lj}"].double() @ a[f"{y}.{lj}"].double()).norm())
            after = float((b[f"{x}.{li}"].double() @ b[f"{y}.{li}"].double()).norm())
            assert before == after, f"pair norm changed at layer {li}"
            norms[(x[-1], li)] = (lj, after)
    total = [sorted(float(t.double().norm()) for t in d.values()) for d in (a, b)]
    assert total[0] == total[1]
    return norms


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="brain_data/_tu_reader2_g1l15_s42")
    ap.add_argument("--out", default=None, help="default: <src>_shuf")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    out = a.out or a.src.rstrip("/") + "_shuf"
    if os.path.realpath(out) == os.path.realpath(a.src):
        raise SystemExit("--out must differ from --src")
    src = RM.load_blob(a.src)
    perm = derangement(len(src["layers"]), a.seed)
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, "cortex_adapters.pt")
    torch.save(shuffle_blob(src, perm), path + ".tmp")
    os.replace(path + ".tmp", path)
    loaded = RM.load_blob(out)
    norms = check(src, loaded, perm)
    sha, src_sha = RM.file_sha(out), RM.file_sha(a.src)
    with open(os.path.join(out, "meta.json"), "w") as fh:
        json.dump({"sha256": sha, "shuffled_from": {"path": a.src, "sha256": src_sha}, "seed": a.seed,
                   "layer_from": perm}, fh, indent=1)
    print(f"layer i takes the pairs of layer: {perm}")
    for (kv, i), (j, n) in sorted(norms.items()):
        print(f"  {kv} layer {i:2d} <- {j:2d}  |AB| {n:.6f} (preserved)")
    total = sum(n * n for _, n in norms.values()) ** 0.5
    print(f"checks OK: keys/shapes equal the source, no layer keeps its own pair, {len(norms)} pair norms preserved, "
          f"total |AB| {total:.6f}, load_blob accepts")
    print(f"source sha256 {src_sha}\nshuffled sha256 {sha}\nwrote {out}")


if __name__ == "__main__":
    main()
