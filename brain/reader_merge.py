"""Reader merge (TU D3-B, switch Brain(reader_path=None), default OFF): fold a trained reader (rank-r channel-mix LoRA in the Brain's own
cortex_adapters.pt blob format, written by _scratch_tu/train_reader.py) into the FROZEN cortex weights, once, at load.

Why merge and not load it into the nightly adapter slots (the D2 harness did: `run_arms.load_reader`): the nightly sleep trains
PlasticCortex.{A_k,B_k,A_v,B_v} in exactly those slots, starts them from B = 0 and keeps a KL guard whose reference is the adapters-OFF
pass. A reader sitting in the slots would be overwritten by the night's optimiser and its KL guard would pull the reader back to the
pretrained cortex every night (sleep fighting the reader), and the `consolidated_off` lesion would delete it. Merged into the frozen weights
the reader is simply part of the cortex the brain was born with: the night's adapters start at zero ON TOP of it, the guard reference
(adapters off = raw_cortex) is the reader-merged cortex, the birth state `base` is read from it, and every path that reads `raw_cortex`
(the inner recollection / B* / blend passes, the HWQ chooser's adapters-off read, near-miss / guard texts, the owner score) reads the
merged weights with no extra code, because PlasticCortex copies its frozen z from `raw_cortex.model.z` and the raw cortex is merged in place.

Math: the channel mix computes relu(k_in @ K + (k_in @ A_k) @ B_k)^2 @ V + (h @ A_v) @ B_v, so (K, V) <- (K + A_k B_k, V + A_v B_v) is
exact in real arithmetic; in fp32 it differs from running the adapter only by summation order (test_reader_merge.py). In the fp16 CUDA
strategy the merged weight is rounded to fp16: `merge` records `lost` = relative error of the merged delta against the true A B
(computed in fp32, per matrix, worst and mean), so the rounding cost is read, not assumed. Use Cortex(cuda_precision="fp32") for an exact merge.

Refusals (a wrong merge must be loud): the cortex is merged IN PLACE (tensor copy_; also any PlasticCortex already built on an fp32 cortex shares those tensors) and cannot be un-merged, so a cortex object that already carries a
reader refuses a Brain with another reader or none (build the arms in separate processes, or give each its own Cortex); the same merge
twice (same sha256) is a no-op. A home records meta["reader"] = {sha256, rank, layers}; reopening it without the reader (or with another)
is refused, because its episodes (deltas from the birth state) and nightly adapters were made on the reader-merged base.
"""
from __future__ import annotations

import hashlib
import os

import torch

ADAPTER_KEYS = ("A_k", "B_k", "A_v", "B_v")


def blob_path(path: str) -> str:
    return os.path.join(path, "cortex_adapters.pt") if os.path.isdir(path) else path


def file_sha(path: str) -> str:
    h = hashlib.sha256()
    with open(blob_path(path), "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_blob(path: str) -> dict:
    """The validated reader blob: channel-mix adapters only (no deposit factors, synapse blocks or slept gate)."""
    p = blob_path(path)
    if not os.path.exists(p):
        raise ValueError(f"reader_path {path!r}: no cortex_adapters.pt")
    blob = torch.load(p, weights_only=False, map_location="cpu")
    for k in ("deposit_rank", "blocks", "slept_gate"):
        if k in blob:
            raise ValueError(f"reader {path!r} holds {k}: only a plain channel-mix reader can be merged")
    ad = blob["adapters"]
    layers = [int(i) for i in blob["layers"]]
    want = {f"{n}.{i}" for n in ADAPTER_KEYS for i in layers}
    if set(ad) != want:
        raise ValueError(f"reader {path!r}: adapter keys are not exactly A_k/B_k/A_v/B_v for layers {layers[0]}..{layers[-1]} "
                         f"(extra {sorted(set(ad) - want)[:3]}, missing {sorted(want - set(ad))[:3]})")
    blob["layers"] = layers
    return blob


@torch.no_grad()
def merge(cortex, path: str) -> dict:
    """Merge the reader at `path` into cortex.model.z in place (idempotent for the same file) -> the record
    {sha256, path, rank, layers, lost_max, lost_mean, dtype, merged_now}. Sets cortex.reader_merge to it."""
    sha = file_sha(path)
    have = vars(cortex).get("reader_merge")
    if have is not None:
        if have["sha256"] != sha:
            raise ValueError(f"this Cortex already carries reader {have['sha256'][:12]}; it is merged in place and cannot be undone: "
                             f"reader {sha[:12]} needs a fresh Cortex (or a separate process)")
        return {**have, "merged_now": False}
    blob = load_blob(path)
    z = cortex.model.z
    ad, lost = blob["adapters"], []
    for i in blob["layers"]:
        for name, a, b in ((f"blocks.{i}.ffn.key.weight", f"A_k.{i}", f"B_k.{i}"), (f"blocks.{i}.ffn.value.weight", f"A_v.{i}", f"B_v.{i}")):
            w = z[name]
            d = ad[a].to(w.device, torch.float32) @ ad[b].to(w.device, torch.float32)
            if tuple(d.shape) != tuple(w.shape):
                raise ValueError(f"reader {path!r}: {a} @ {b} is {tuple(d.shape)}, the cortex's {name} is {tuple(w.shape)}")
            new = (w.float() + d).to(w.dtype)
            dn = float(d.norm())
            lost.append(float(((new.float() - w.float()) - d).norm()) / dn if dn > 0 else 0.0)
            w.copy_(new)   # in place: ScriptModule.z hands out a fresh dict on every access, only the tensors are shared
    rec = {"sha256": sha, "path": os.path.abspath(blob_path(path)), "rank": int(blob["rank"]), "layers": len(blob["layers"]),
           "lost_max": max(lost), "lost_mean": sum(lost) / len(lost), "dtype": str(z["emb.weight"].dtype).replace("torch.", "")}
    cortex.reader_merge = rec
    return {**rec, "merged_now": True}
