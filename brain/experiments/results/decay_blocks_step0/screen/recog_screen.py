# Capability: Lifelong learning
# Record: brain/research/2026-12-11-uge-cr-step0-prereg.md (Result + exploratory addendum)
# Expected-fail: exploratory screen, no bar; reports separability only
"""EXPLORATORY screen (12-10, after the UGE-CR seed-11 STOP; not a registered test, never a verdict).

Question: is the block recognition score content-selective? The registered rule scores u = mean-token
[lp(block k at gain 1) - lp(block k at gain 0)] of a telling. On seed 11 block 1 (A', B') scored the NEW U telling
"Damson is my favourite jam." at 2.07 (frame shared with the A' item "Leek and potato is my favourite soup.").
Candidates, all from the brain's own read (no host keys): S0 mean lift (current); S1 base-surprisal-weighted lift
(sum s_t L_t / sum s_t, s_t = -log p_base); S2 mean lift on the 3 most base-surprising tokens; S3 mean lift on tokens
with base surprisal >= 6 nats (top-1 if none). Own = block 1's tellings (A', B'); other = every telling never in block 1.
Homes are COPIED (never touched). Usage: python _scratch/recog_screen.py <out.json>
"""
import json
import os
import shutil
import sys
import tempfile

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from brain.experiments import silent_blocks_step0 as M   # noqa: E402
from brain.experiments import silent_step0 as S   # noqa: E402

MIX = "/home/dant123/Projects/sim/_scratch/wt-mixday"
DEC = "/home/dant123/Projects/sim/_scratch/wt-decay"
HOMES = [  # (label, home, plan, seed, Brain kwargs)
    ("uge_s11", f"{DEC}/_scratch/decay0full/homes/full_11", f"{DEC}/_scratch/decay0full/plan_11.json", 11,
     {"block_recog": "onset", "block_decay": "use"}),
    ("rgr_s9", f"{MIX}/_scratch/recog0full/homes/trunk_9", f"{MIX}/brain/experiments/results/recog_blocks_step0/plan_9.json",
     9, {}),
    ("rgr_s10", f"{MIX}/_scratch/recog0full/homes/trunk_10",
     f"{MIX}/brain/experiments/results/recog_blocks_step0/plan_10.json", 10, {}),
]


def scorers(L, s):
    out = {"S0_mean": float(L.mean())}
    out["S1_surpw"] = float((s * L).sum() / s.sum().clamp_min(1e-6))
    k = min(3, len(s))
    top = torch.topk(s, k).indices
    out["S2_top3"] = float(L[top].mean())
    m = s >= 6.0
    out["S3_s6"] = float(L[m].mean()) if bool(m.any()) else float(L[int(torch.argmax(s))])
    return out


def auc(own, oth):
    n = sum((a > b) + 0.5 * (a == b) for a in own for b in oth)
    return n / (len(own) * len(oth))


def main(out_path):
    from brain.cortex import Cortex, resolve_model
    cortex = Cortex(model_path=resolve_model("1.5b"), device="cuda" if torch.cuda.is_available() else "cpu")
    bank = S._bank()
    res = {}
    for label, home, plan_p, seed, kw in HOMES:
        plan = json.load(open(plan_p))
        own_ids = list(plan["Ap"]) + list(plan["Bp"])
        oth_ids = []
        for st in ("U", "C", "D", "E", "donor", "floor"):
            oth_ids += list(plan.get(st) or [])
        for v in (plan.get("fill") or {}).values():
            oth_ids += list(v)
        oth_ids = [i for i in dict.fromkeys(oth_ids) if i not in set(own_ids)]
        tmp = tempfile.mkdtemp(prefix="recogscreen_", dir=f"{DEC}/_scratch")
        work = os.path.join(tmp, "home")
        shutil.copytree(home, work)
        b = M._brain(work, cortex, seed, **kw)
        try:
            p = b._plastic()
            texts = {i: f"User: {bank.ALL[i].telling}\n\n" for i in own_ids + oth_ids}
            tl = list(texts.values())
            base = b._base_token_lps(p, tl)
            res[label] = {"n_own": len(own_ids), "n_other": len(oth_ids), "contexts": {}}
            # context "alone": every other block at gain 0 (= the night-2 onset: block 1 is frozen after night 1);
            # context "current": the other blocks at their saved gains (held blocks stay out)
            for ctx in ("alone", "current"):
                saved_all = [[g.detach().clone() for g in bl.gains()] for bl in p.blocks]
                held = [bl.held for bl in p.blocks]
                p.blocks[0].held = False   # score block 1 even where the runner held it (copy of the home)
                was = p.enabled
                p.enabled = True
                if ctx == "alone":
                    with torch.no_grad():
                        for bl in p.blocks[1:]:
                            for g in bl.gains():
                                g.fill_(0.0)
                gs = p.blocks[0].gains()
                with torch.no_grad():
                    for g in gs:
                        g.fill_(1.0)
                one = b._token_lps(p, tl)
                with torch.no_grad():
                    for g in gs:
                        g.fill_(0.0)
                zero = b._token_lps(p, tl)
                with torch.no_grad():
                    for bl, sv in zip(p.blocks, saved_all):
                        for g, v in zip(bl.gains(), sv):
                            g.copy_(v)
                for bl, h in zip(p.blocks, held):
                    bl.held = h
                p.enabled = was
                rows = {}
                for (i, t), a, z, bs in zip(texts.items(), one, zero, base):
                    L = (a - z).float().cpu()
                    sv_ = (-bs).float().cpu()
                    rows[i] = {"set": "own" if i in own_ids else "other", "text": t.strip(), **scorers(L, sv_)}
                summ = {}
                for k in ("S0_mean", "S1_surpw", "S2_top3", "S3_s6"):
                    own = sorted(r[k] for r in rows.values() if r["set"] == "own")
                    oth = sorted(r[k] for r in rows.values() if r["set"] == "other")
                    top_oth = sorted(((r[k], r["text"]) for r in rows.values() if r["set"] == "other"),
                                     reverse=True)[:3]
                    low_own = sorted(((r[k], r["text"]) for r in rows.values() if r["set"] == "own"))[:3]
                    summ[k] = {"own_min": round(own[0], 3), "own_median": round(own[len(own) // 2], 3),
                               "other_max": round(oth[-1], 3), "other_p95": round(oth[int(0.95 * (len(oth) - 1))], 3),
                               "separable": own[0] > oth[-1], "margin": round(own[0] - oth[-1], 3),
                               "auc": round(auc(own, oth), 4), "top_other": top_oth, "low_own": low_own}
                res[label]["contexts"][ctx] = {"summary": summ, "rows": rows}
                print(label, ctx, json.dumps({k: {x: v[x] for x in ("own_min", "other_max", "margin", "auc")}
                                              for k, v in summ.items()}), flush=True)
                print("   S0 top other:", summ["S0_mean"]["top_other"], flush=True)
        finally:
            b.release()
            shutil.rmtree(tmp, ignore_errors=True)
    json.dump(res, open(out_path, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
