#!/usr/bin/env python3
"""CPU layer-8 residual reader for the HWQ choice: the 1.5B checkpoint truncated to blocks 0..8 (all the read needs),
loaded through the production Cortex / PlasticCortex / read_rows, adapters OFF. Rows cached on disk by text hash."""
import os, sys, hashlib, torch
HERE = os.path.dirname(os.path.abspath(__file__)); WT = os.path.dirname(HERE); sys.path.insert(0, WT)
FULL = "/home/dant123/models/rwkv7/rwkv7-g1l-1.5b-20261031-ctx34304.pth"
TRUNC = os.path.join(HERE, "cache", "trunc9-1.5b.pth")
CACHE = os.path.join(HERE, "cache", "rows")
L8 = 8

def make_trunc():
    if os.path.exists(TRUNC):
        return
    w = torch.load(FULL, map_location="cpu", mmap=True, weights_only=True)
    keep = {k: v.clone() for k, v in w.items() if not k.startswith("blocks.") or int(k.split(".")[1]) <= L8}
    torch.save(keep, TRUNC)

class Read:
    def __init__(self):
        from rwkv.utils import PIPELINE
        self.pipe = PIPELINE(None, "rwkv_vocab_v20230424")
        self.plastic = None
        os.makedirs(CACHE, exist_ok=True)
        self.n_new = self.tok_new = 0

    def encode(self, t):
        return list(self.pipe.encode(t))

    def _load(self):
        if self.plastic is not None:
            return
        make_trunc()
        from brain.cortex import Cortex
        from brain.plastic_cortex import PlasticCortex
        from brain.brain import BIRTH
        cx = Cortex(TRUNC, device="cpu")
        self.plastic = PlasticCortex(cx)
        self.plastic.enabled = False
        _, self.base = cx.read(BIRTH, None)

    def rows(self, ids):
        h = hashlib.sha1(repr(ids).encode()).hexdigest()
        p = os.path.join(CACHE, h + ".pt")
        if os.path.exists(p):
            return torch.load(p).float()
        self._load()
        from brain.recall_choice import read_rows
        r = read_rows(self.plastic, self.base, ids, L8).half().clone()
        torch.save(r, p)
        self.n_new += 1; self.tok_new += len(ids)
        return r.float()
