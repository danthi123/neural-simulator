# Capability: Lifelong learning
# Record: brain/research/2026-12-09-silent-synapse-refill-step0-prereg.md (Result 12-10, exploratory addendum)
# Expected-fail: exploratory read-only probe; no verdict
"""EXPLORATORY (12-10, after the SSR Step-0 read; not registered): does forcing the released night-1 block's gains to a
fixed value after night 5 restore A1? Read-only on disk copies. lo per set (A1, A2, D) at g = as-is / 0.5 / 1.0 on
T, N, F; X as-is (block removed) as the reference. Same foils and log-odds as the registered reader."""
import json, os, random, shutil, sys, time
sys.path.insert(0, os.getcwd())
from brain.experiments import silent_blocks_step0 as M
from brain.experiments import silent_step0 as S
from brain.cortex import Cortex, resolve_model

D = "_scratch/silentblocks0"
cortex = Cortex(model_path=resolve_model("1.5b"), device="cuda")
bank = S._bank()
pool = {}
for it in bank.ALL.values():
    if it.telling and it.cls in M.CLASSES:
        pool.setdefault(it.slot, []).append(it)
out = {}
for seed in (7, 8):
    plan = M._plan(D, seed)
    split = M._load(M._p(D, f"split_{seed}.json"))
    sets = {"A1": split["A1"], "A2": split["A2"], "D": plan["D"]}
    def lo(b):
        r = {}
        for s, ids in sets.items():
            v = []
            for iid in ids:
                it = bank.ALL[iid]
                same = sorted((x for x in pool.get(it.slot, []) if x.id != iid), key=lambda x: x.id)
                foils = random.Random(f"{seed}:{iid}").sample(same, min(S.N_FOILS, len(same)))
                x = S._logodds(b, it, foils)
                if x is not None:
                    v.append(x)
            r[s] = round(sum(v) / len(v), 4)
        return r
    for arm in ("X", "X0", "T", "N", "F"):
        src = M._home(D, arm, seed)
        cp = src + ".gsweep"
        shutil.rmtree(cp, ignore_errors=True)
        shutil.copytree(src, cp)
        b = M._brain(cp, cortex, seed)
        try:
            b.set_lesions(hippocampus_off=True)
            p = b.cortex.plastic
            labels = [blk.label for blk in p.blocks]
            res = {"labels": labels, "asis": lo(b)}
            if arm not in ("X", "X0"):
                k = labels.index("donor" if arm == "F" else "night1")
                res["g_asis_mean"] = [x for x in M._block_brief(p.blocks_report())][k].get("gain_mean")
                for g in (0.5, 1.0):
                    p.fix_block(k, g)
                    b.cortex.refresh()
                    res[f"g{g}"] = lo(b)
            out[f"{arm}_{seed}"] = res
            print(arm, seed, json.dumps(res), flush=True)
        finally:
            b.release()
            shutil.rmtree(cp, ignore_errors=True)
json.dump(out, open(f"{D}/gainsweep.json", "w"), indent=1)
print("done", flush=True)
