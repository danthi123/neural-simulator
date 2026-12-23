"""Validate flops.py's analytic per-window FLOPs against torch.utils.flop_counter.FlopCounterMode (CPU, B=8 rows).
Run via: bash tools/cpusim.sh 6 -- /home/dant123/Projects/sim/.venv/bin/python _scratch_gs/flops_validate.py
Counted: (1) tfm_small plain step (plugins/tfm.py); (2) g4c4 full window (own step + 1 replay step + e-prop + gate)."""
import importlib.util, os, sys, types, json
import torch
from torch.utils.flop_counter import FlopCounterMode
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import flops as F
Bv = int(os.environ.get("VB", "8"))
torch.set_num_threads(3)


def ld(name, p):
    sp = importlib.util.spec_from_file_location(name, p); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m


def count(fn):
    with FlopCounterMode(display=False) as fc:
        fn()
    return fc.get_total_flops(), {str(k): v for k, v in fc.get_flop_counts()["Global"].items()}


g = torch.Generator().manual_seed(0)
def win(): return torch.randint(0, F.V, (Bv, F.T + 1), generator=g)


out = {"rows": Bv}
tfm = ld("tfm_v", os.path.join(F.HERE, "plugins", "tfm.py"))
L = tfm.build(F.V, types.SimpleNamespace(kw={"size": "small", "lr": 1e-3}, seed=42), "cpu")
L.step(win()); L.step(win())
tot, br = count(lambda: L.step(win()))
an = F.tfm_step_flops(rows=Bv)
out["tfm_small"] = {"counter": tot, "analytic": an, "ratio_analytic_over_counter": an / tot, "ops": br}
print("tfm_small", an / tot, flush=True)
import brain.experiments.growth_yardstick as gy
gy.B_STREAMS = Bv                                       # e-prop carried state is sized by this global
c4 = ld("c4_v", os.path.join(F.HERE, "g4", "c4.py"))
M = c4.build(F.V, types.SimpleNamespace(kw={"rep": 1.0}, seed=42), "cpu")
for _ in range(2): M.step(win())
tot, br = count(lambda: M.step(win()))                 # window 3: own step + exactly 1 replay step + e-prop + gate
an = F.tfm_step_flops(rows=Bv) * 2 + F.eprop_window_flops(rows=Bv)
out["g4c4"] = {"counter": tot, "analytic": an, "ratio_analytic_over_counter": an / tot, "ops": br}
print("g4c4", an / tot, flush=True)
json.dump(out, open(os.path.join(F.HERE, "flops_validate.json"), "w"), indent=1)
