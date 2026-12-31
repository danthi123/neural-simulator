"""ST (STACK_DESIGN.md s2): build a stacked cortex_adapters.pt from two adapter sets. CPU only, adapter files only.

stack(dream, replay, a): per layer and path, A' = cat([A_dream, A_replay], 1), B' = cat([B_dream, a * B_replay], 0),
so A'B' = A_d B_d + a A_r B_r (the weight deltas sum). check_s3a() verifies that identity; norms() / n_matched() give the
per-set Frobenius norms and the norm-matched replay scale n_L."""
import os

import torch

FILE = "cortex_adapters.pt"
PATHS = ("k", "v")


def load(path: str) -> dict:
    """A home directory or a blob file -> {"rank", "layers", "adapters"} on the CPU; refuses anything else in the blob."""
    p = os.path.join(path, FILE) if os.path.isdir(path) else path
    blob = torch.load(p, map_location="cpu", weights_only=False)
    if set(blob) != {"rank", "layers", "adapters"}:
        raise ValueError(f"{p}: blob keys {sorted(blob)}, expected rank / layers / adapters only")
    want = {f"{f}_{x}.{i}" for f in "AB" for x in PATHS for i in blob["layers"]}
    if set(blob["adapters"]) != want:
        raise ValueError(f"{p}: adapter keys are not exactly A_k/B_k/A_v/B_v for its layers")
    for i in blob["layers"]:
        for x in PATHS:
            a, b = blob["adapters"][f"A_{x}.{i}"], blob["adapters"][f"B_{x}.{i}"]
            if a.shape[1] != blob["rank"] or b.shape[0] != blob["rank"]:
                raise ValueError(f"{p}: layer {i} path {x} is not rank {blob['rank']}")
    return blob


def stack(dream: dict, replay: dict, a: float) -> dict:
    if list(dream["layers"]) != list(replay["layers"]):
        raise ValueError(f"layers differ: {dream['layers']} vs {replay['layers']}")
    ad, d, r = {}, dream["adapters"], replay["adapters"]
    for i in dream["layers"]:
        for x in PATHS:
            ka, kb = f"A_{x}.{i}", f"B_{x}.{i}"
            if d[ka].shape[0] != r[ka].shape[0] or d[kb].shape[1] != r[kb].shape[1] or d[ka].dtype != r[ka].dtype:
                raise ValueError(f"layer {i} path {x}: the two sets do not have the same outer shape / dtype")
            ad[ka] = torch.cat([d[ka], r[ka]], dim=1).contiguous()
            ad[kb] = torch.cat([d[kb], r[kb] * float(a)], dim=0).contiguous()
    return {"rank": dream["rank"] + replay["rank"], "layers": list(dream["layers"]), "adapters": ad}


def _delta(blob: dict, i, x: str) -> torch.Tensor:
    return blob["adapters"][f"A_{x}.{i}"].double() @ blob["adapters"][f"B_{x}.{i}"].double()


def norms(blob: dict) -> dict:
    """Frobenius norm of all A@B products of the set: {"dK", "dV", "all"} (root sum of squares over layers)."""
    sq = {x: sum(float(_delta(blob, i, x).norm()) ** 2 for i in blob["layers"]) for x in PATHS}
    return {"dK": sq["k"] ** 0.5, "dV": sq["v"] ** 0.5, "all": (sq["k"] + sq["v"]) ** 0.5}


def n_matched(dream: dict, replay: dict) -> float:
    """n_L = ||Delta_dream|| / ||Delta_replay||."""
    return norms(dream)["all"] / norms(replay)["all"]


def check_s3a(stacked: dict, dream: dict, replay: dict, a: float) -> dict:
    """max over layers and paths of ||A'B' - (A_d B_d + a A_r B_r)||_F / ||A_d B_d + a A_r B_r||_F."""
    worst = 0.0
    for i in dream["layers"]:
        for x in PATHS:
            want = _delta(dream, i, x) + float(a) * _delta(replay, i, x)
            err, ref = float((_delta(stacked, i, x) - want).norm()), float(want.norm())
            worst = max(worst, err / ref if ref > 0 else (0.0 if err == 0 else float("inf")))
    return {"max_rel": worst, "rank": stacked["rank"], "n_layers": len(stacked["layers"]),
            "layers_equal": list(stacked["layers"]) == list(dream["layers"]) == list(replay["layers"])}


def save(blob: dict, home: str):
    tmp = os.path.join(home, FILE + ".tmp")
    torch.save(blob, tmp)
    os.replace(tmp, os.path.join(home, FILE))
