# Capability: Lifelong learning
# Record: brain/research/2026-12-09-silent-synapse-refill-step0-prereg.md (Result 12-10, exploratory addendum)
# Expected-fail: exploratory read-only probe; no verdict
"""EXPLORATORY (12-10, not registered): does a held (silent) night-1 block RECOGNISE what it stored? On the trunk home
after night 4 (block 1 held at gain 0), per item: Δ = mean-token log p(text as a user turn | block-1 gains 1) minus the
same at gains 0, for the telling and for the direct question. Sets: A′ (stored in block 1, forgotten), B′ (in every
block), C (told day 4: block 4 only), D and E (never told by night 4). Selective recognition = A′ Δ >> D/E Δ."""
import json, os, shutil, sys
import torch
sys.path.insert(0, os.getcwd())
from brain.experiments import silent_blocks_step0 as M
from brain.experiments import silent_step0 as S
from brain.eval import life as L
from brain.cortex import Cortex, resolve_model

D = "_scratch/silentblocks0"
cortex = Cortex(model_path=resolve_model("1.5b"), device="cuda")
bank = S._bank()


def user_lp(b, text):
    b.state = [x.clone() for x in b.base]
    logits, st = b.cortex.read("User:", b.state)
    ids = b.cortex.pipe.encode(" " + text.strip())
    lps = [float(torch.log_softmax(logits.float(), -1)[ids[0]])]
    if len(ids) > 1:
        full = torch.log_softmax(L._full_logits(b.cortex, ids[:-1], st).float(), -1)
        lps += [float(full[t, ids[t + 1]]) for t in range(len(ids) - 1)]
    return sum(lps) / len(lps)


def auc(pos, neg):
    w = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return round(w / (len(pos) * len(neg)), 3)


out = {}
for seed in (7, 8):
    plan = M._plan(D, seed)
    src = M._home(D, "trunk", seed)
    cp = src + ".recog"
    shutil.rmtree(cp, ignore_errors=True)
    shutil.copytree(src, cp)
    b = M._brain(cp, cortex, seed)
    try:
        b.set_lesions(hippocampus_off=True)
        p = b.cortex.plastic
        k = [blk.label for blk in p.blocks].index("night1")
        per = {}
        for g in (0.0, 1.0):
            p.fix_block(k, g)
            b.cortex.refresh()
            for s in ("Ap", "Bp", "C", "D", "E"):
                for iid in plan[s]:
                    it = bank.ALL[iid]
                    r = per.setdefault((s, iid), {})
                    r[f"tell_{g}"] = user_lp(b, it.telling)
                    r[f"q_{g}"] = user_lp(b, it.direct)
        res = {}
        for s in ("Ap", "Bp", "C", "D", "E"):
            dt = [v["tell_1.0"] - v["tell_0.0"] for (ss, _), v in per.items() if ss == s]
            dq = [v["q_1.0"] - v["q_0.0"] for (ss, _), v in per.items() if ss == s]
            res[s] = {"d_tell": round(sum(dt) / len(dt), 4), "d_q": round(sum(dq) / len(dq), 4), "n": len(dt),
                      "d_tell_items": [round(x, 3) for x in dt]}
        neg_t = res["D"]["d_tell_items"] + res["E"]["d_tell_items"]
        res["auc_tell_Ap_vs_DE"] = auc(res["Ap"]["d_tell_items"], neg_t)
        res["auc_tell_Ap_vs_C"] = auc(res["Ap"]["d_tell_items"], res["C"]["d_tell_items"])
        out[seed] = res
        print(seed, json.dumps({s: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items() if kk != "d_tell_items"}) for s, v in res.items()}), flush=True)
    finally:
        b.release()
        shutil.rmtree(cp, ignore_errors=True)
json.dump(out, open(f"{D}/recog.json", "w"), indent=1)
