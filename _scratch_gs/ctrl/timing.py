"""CPU timing + sanity of the control arms through build()/step() on random windows (no eval). One process, one node."""
import argparse, importlib.util, json, sys, time
import torch
sys.path.insert(0, "/home/dant123/Projects/sim/_scratch/wt-mixday")
R = "/home/dant123/Projects/sim/_scratch/wt-mixday/_scratch_gs"
ARMS = [("tfm_small", R + "/plugins/tfm.py", {"size": "small", "lr": 0.001}),
        ("tfm_replay", R + "/ctrl/tfm_replay.py", {"rep": 1.0}),
        ("g3c3", R + "/g3/c3.py", {}),
        ("g4c4_rep0", R + "/g4/c4.py", {"rep": 0.0}),
        ("g4c4_rep1", R + "/g4/c4.py", {"rep": 1.0})]
N, WARM, V = int(sys.argv[1]), 3, 16000
SEL = sys.argv[2].split(",")
ARMS = [a for a in ARMS if a[0] in SEL]
out, losses = {}, {}
for i, (nm, path, kw) in enumerate(ARMS):
    spec = importlib.util.spec_from_file_location("m%d" % i, path); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    torch.set_num_threads(3)
    a = argparse.Namespace(kw=kw, seed=42, K=4, tf32=1)
    import gc; gc.collect()
    L = m.build(V, a, torch.device("cpu"))
    g = torch.Generator().manual_seed(7)
    ls = []
    for s in range(WARM + N):
        x = torch.randint(0, V - 150, (64, 65), generator=g)
        if s == WARM: t0 = time.time()
        ls.append(float(L.step(x)))
    dt = time.time() - t0
    st = L.stats() if hasattr(L, "stats") else {}
    out[nm] = {"s_per_window": dt / N, "s_per_Mtok": dt / N / (64 * 64 / 1e6), "stats": st}
    losses[nm] = ls
    print(nm, json.dumps(out[nm]), flush=True)
if "g3c3" in losses and "g4c4_rep0" in losses:
    out["g3c3_vs_rep0_max_abs_loss_diff"] = max(abs(a - b) for a, b in zip(losses["g3c3"], losses["g4c4_rep0"]))
out["losses_first5"] = {k: v[:5] for k, v in losses.items()}
print(json.dumps(out), flush=True)
json.dump(out, open(R + "/ctrl/timing_%s.json" % sys.argv[2].replace(",", "+"), "w"), indent=1)
