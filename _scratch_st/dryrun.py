"""CPU dry run of stack_screen.py on a SYNTHETIC 2-layer RWKV-7 (random small tensors; no cortex weights are read):
builds two synthetic readers, an MX-like and an R-like home with slept rank-8 adapters, then runs the screen's main()
(parent + both workers, all 6 arms, --no-gate) on the L-dev-03 probe set. Plumbing only: its replies mean nothing.

    CPUSIM_REMOTE=0 bash tools/cpusim.sh 4 -- env OMP_NUM_THREADS=2 .venv/bin/python -u _scratch_st/dryrun.py"""
import json
import os
import shutil
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "_scratch_st"))
DRY = os.path.join(ROOT, "_scratch_st", "dry")
V, C, D, H, N, Fh, L = 65536, 64, 16, 2, 32, 96, 2


def tiny_model(path):
    g = torch.Generator().manual_seed(0)
    r = lambda *s, k=0.1: k * torch.randn(*s, generator=g)   # noqa: E731
    z = {"emb.weight": r(V, C, k=1.0), "ln_out.weight": torch.ones(C), "ln_out.bias": torch.zeros(C), "head.weight": r(V, C)}
    z["blocks.0.ln0.weight"], z["blocks.0.ln0.bias"] = torch.ones(C), torch.zeros(C)
    for i in range(L):
        a, f, b = f"blocks.{i}.att.", f"blocks.{i}.ffn.", f"blocks.{i}."
        for k in ("x_r", "x_w", "x_k", "x_v", "x_a", "x_g", "a0", "w0", "v0", "k_k", "k_a", "ln_x.bias"):
            z[a + k] = r(1, 1, C)
        z[a + "r_k"] = r(H, N)
        z[a + "ln_x.weight"] = torch.ones(1, C)
        for k in ("receptance.weight", "key.weight", "value.weight", "output.weight"):
            z[a + k] = r(C, C)
        for k in ("w", "a", "g", "v"):
            z[a + f"{k}1"], z[a + f"{k}2"] = r(C, D), r(D, C)
        z[f + "x_k"] = r(1, 1, C)
        z[f + "key.weight"], z[f + "value.weight"] = r(Fh, C), r(C, Fh)   # file layout: transposed at load
        for n in ("ln1", "ln2"):
            z[b + n + ".weight"], z[b + n + ".bias"] = torch.ones(C), torch.zeros(C)
    torch.save(z, path)


def reader(name, seed):
    g = torch.Generator().manual_seed(seed)
    ad = {}
    for i in range(L):
        ad[f"A_k.{i}"], ad[f"B_k.{i}"] = torch.randn(C, 8, generator=g) / 8, 0.02 * torch.randn(8, Fh, generator=g)
        ad[f"A_v.{i}"], ad[f"B_v.{i}"] = torch.randn(Fh, 8, generator=g) / 10, 0.02 * torch.randn(8, C, generator=g)
    d = os.path.join(DRY, name)
    os.makedirs(d, exist_ok=True)
    torch.save({"rank": 8, "layers": list(range(L)), "adapters": ad}, os.path.join(d, "cortex_adapters.pt"))
    return d


def home(model, name, rd, seed, turns):
    """A slept home on its own Cortex (the reader merges in place)."""
    from brain import clock
    from brain.brain import Brain
    from brain.cortex import Cortex
    from brain.eval import life
    sim = life.SimClock()                      # lived on the life clock, as the real homes (probes run at day 15)
    sim.to(life.day_start(1))
    clock.set(sim.now)
    cortex = Cortex(model_path=model, device="cpu")
    h = os.path.join(DRY, name)
    kw = {"sleep_seed": seed, "reader_path": rd}
    b = Brain(h, cortex=cortex, lock=True, sleep_on_restart=False, sleep_steps=2, inquiry=None, **kw)
    torch.manual_seed(seed)
    for t in turns:
        b.hear(t)
    b.sleep()
    b.save()
    b.release()
    clock.set(None)
    assert os.path.exists(os.path.join(h, "cortex_adapters.pt"))
    return {"home": h, "kw": kw}


def main():
    shutil.rmtree(DRY, ignore_errors=True)
    os.makedirs(DRY)
    model = os.path.join(DRY, "rwkv7-g1d-0.1b-synthetic.pth")
    tiny_model(model)
    turns = ["My cat is called Pixel.", "I drive a red Volvo."]
    src = {"MX": home(model, "mx_home", reader("reader2", 2), 42, turns),
           "R": home(model, "r_home", reader("reader1", 1), 43, turns)}
    sj = os.path.join(DRY, "sources.json")
    with open(sj, "w") as fh:
        json.dump(src, fh)
    import stack_screen as SS
    rc = SS.main(["--life", "L-dev-03", "--device", "cpu", "--model", model, "--data-root", DRY, "--out-dir",
                  os.path.join(DRY, "res"), "--sources", sj, "--no-gate", "--deadline-s", "3000"])
    with open(os.path.join(DRY, "res", "STACK_L-dev-03_s42.json")) as fh:
        d = json.load(fh)
    print("rc", rc, "exit", d["exit"], "arms", list(d["arms"]), "not run", d["not_run"])
    for k, v in d["arms"].items():
        e = v["engage"]
        print(k, v["a"], v["headline"]["LL_R"], "rank", e["live_rank"], e["blob_rank"], "diff", e["live_max_abs_diff"],
              "active", e["active"], "s3a", e.get("s3a"), "n_L", e.get("n_L"), "s", v["timing"]["total_s"])
    print("s3c", d["s3c"])
    import stack_bars as SB_
    SB_.evaluate({"L-dev-03": d}, "R")   # only one life: must say VOID, not crash


if __name__ == "__main__":
    main()
