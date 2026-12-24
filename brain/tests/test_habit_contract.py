"""XCR (Brain(sleep_habit_contract=True), default OFF; brain/habit_contract.py). CPU, 0.1B cortex. Run via tools/cpusim.sh."""
import hashlib
import json
import os
import random

import numpy as np
import pytest
import torch

from brain import habit_contract as HC
from brain.tests.test_dream_renorm import GOLD, _adapter_sha, _life, cortex01  # noqa: F401  (GOLD pinned at e5b976f43 == 724d36cd7 on 0.1B CPU)


def test_common_mode_math():
    torch.manual_seed(0)
    common = torch.randn(8, 6)
    same = HC.common_mode([common, common, common])
    assert abs(same["rho"] - 1) < 1e-9 and abs(same["rho_t"] - 1) < 1e-9
    ind = [torch.randn(40, 30) for _ in range(3)]
    r = HC.common_mode(ind)
    assert 0 <= r["rho_t"] < 0.35 and r["vh"].shape[0] == 8
    opp = HC.common_mode([common, -common, torch.zeros_like(common)])
    assert opp["rho_t"] == 0.0


def test_factored_equals_dense():
    torch.manual_seed(1)
    facts = [(torch.randn(50, 8), torch.randn(8, 40)) for _ in range(3)]
    facts = [(u, v + facts[0][1] * 0.8) for u, v in facts]
    a = HC.common_mode([u @ v for u, v in facts])
    b = HC.common_mode_factored(facts)
    assert abs(a["rho"] - b["rho"]) < 1e-9 and abs(a["d_sq"] - b["d_sq"]) < 1e-6 * a["d_sq"]
    Pa, Pb = a["vh"].T @ a["vh"], b["vh"].T @ b["vh"]
    assert float((Pa - Pb).abs().max()) < 1e-6


def test_off_is_byte_identical_to_pre_change(tmp_path, cortex01):
    torch.manual_seed(0); np.random.seed(0); random.seed(0)
    home = str(tmp_path / "h")
    log = []
    b = _life(home, cortex01, log=log, sleep_habit_contract=None)
    assert b.last_habit_contract_record is None
    b.save(); b.release()
    sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
    got = {"adapters": _adapter_sha(home), "episodes": sha(os.path.join(home, "episodes.json")),
           "log": hashlib.sha256("\n".join(log).encode()).hexdigest(), "nlog": len(log),
           "rng": hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest(),
           "np": hashlib.sha256(np.random.get_state()[1].tobytes()).hexdigest(), "files": sorted(os.listdir(home))}
    assert got == GOLD
    assert not [f for f in os.listdir(home) if f.startswith("habit_contract")]


def test_validation(tmp_path, cortex01):
    from brain.brain import Brain
    for kw in ({"sleep_habit_contract": "yes"}, {"sleep_habit_contract": True, "sleep_dream_renorm": 1.0},
               {"sleep_habit_contract": True, "sleep_write_stream": "heard"}):
        with pytest.raises(ValueError):
            Brain(str(tmp_path / "v"), cortex=cortex01, sleep_on_restart=False, inquiry=None, **kw)


def _on(tmp, cortex01, name, patch=None):
    import brain.habit_contract as H
    orig = H.cycle_common_modes
    if patch:
        H.cycle_common_modes = lambda snaps, rank=8: {k: {**m, "rho_t": 0.0} for k, m in orig(snaps, rank).items()}
    try:
        torch.manual_seed(0); np.random.seed(0); random.seed(0)
        b = _life(str(tmp / name), cortex01, nights=1, sleep_habit_contract=True)
    finally:
        H.cycle_common_modes = orig
    return b


def test_on_engages_logs_and_zero_rho_leaves_b(tmp_path, cortex01):
    b = _on(tmp_path, cortex01, "on")
    r = b.last_habit_contract_record
    assert r and r["cycles"] == 3 and r["night"] == 1
    assert sum(r["cycle_sizes"]) == len([e for e in b.hippocampus.episodes if not e.permanent])
    assert r["norm_after"] <= r["norm_before"] + 1e-6
    assert os.path.exists(os.path.join(b.home, "habit_contract_night1.json"))
    assert json.load(open(os.path.join(b.home, "habit_contract_night1.json")))["cycles"] == 3
    b.release()
    z = _on(tmp_path, cortex01, "zero", patch=True)
    rz = z.last_habit_contract_record
    assert rz["norm_after"] == rz["norm_before"] and rz["rho_t_mean"] == 0.0 and not rz["engaged"]
    z.release()
