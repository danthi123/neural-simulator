# Capability: Lifelong learning
# Record: brain/research/2026-12-11-uge-cr-step0-prereg.md (Result + exploratory addendum: block-1 screen)
# Expected-fail: exploratory screen, no bar; reports separability only
"""EXPLORATORY (12-10, after the UGE-CR STOP): every block scored ALONE (all other blocks at gain 0) against the birth
base, own tellings (what that block's night replayed) vs every other telling of the plan. Scores: S0 mean-token lift,
S1 base-surprisal-weighted lift. Question: does one S1 bar separate own from other for EVERY block (blocks 1-4 of the
UGE s11 FULL home, the s11 donor block), as it did for block 1 on 3 homes? Homes are copied, never touched.
Usage: python _scratch/recog_screen_all.py <out.json>"""
import json
import os
import shutil
import sys
import tempfile

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from brain.experiments import silent_blocks_step0 as M   # noqa: E402
from brain.experiments import silent_step0 as S   # noqa: E402

DEC = "/home/dant123/Projects/sim/_scratch/wt-decay/_scratch/decay0full"


def score_alone(b, p, k, texts):
    saved = [[g.detach().clone() for g in bl.gains()] for bl in p.blocks]
    held = [bl.held for bl in p.blocks]
    was = p.enabled
    p.enabled = True
    try:
        with torch.no_grad():
            for j, bl in enumerate(p.blocks):
                bl.held = False
                for g in bl.gains():
                    g.fill_(1.0 if j == k else 0.0)
        one = b._token_lps(p, texts)
        with torch.no_grad():
            for g in p.blocks[k].gains():
                g.fill_(0.0)
        zero = b._token_lps(p, texts)
    finally:
        with torch.no_grad():
            for bl, sv, h in zip(p.blocks, saved, held):
                for g, v in zip(bl.gains(), sv):
                    g.copy_(v)
                bl.held = h
        p.enabled = was
    base = b._base_token_lps(p, texts)
    out = []
    for a, z, bs in zip(one, zero, base):
        L, s = (a - z).float().cpu(), (-bs).float().cpu()
        out.append({"S0": float(L.mean()), "S1": float((s * L).sum() / s.sum().clamp_min(1e-6))})
    return out


def main(out_path):
    from brain.cortex import Cortex, resolve_model
    cortex = Cortex(model_path=resolve_model("1.5b"), device="cuda" if torch.cuda.is_available() else "cpu")
    bank = S._bank()
    plan = json.load(open(f"{DEC}/plan_11.json"))
    every = list(dict.fromkeys(plan["Ap"] + plan["Bp"] + plan["U"] + plan["C"] + plan["D"] + plan["E"] + plan["donor"]
                               + plan["floor"] + [i for v in plan["fill"].values() for i in v]))
    tel = {i: f"User: {bank.ALL[i].telling}\n\n" for i in every}
    jobs = [("full_11", {"block_recog": "onset", "block_decay": "use"},
             {0: plan["Ap"] + plan["Bp"], 1: plan["U"] + plan["fill"]["2"], 2: plan["fill"]["3"],
              3: plan["U"] + plan["C"] + plan["fill"]["4"]}),
            ("donor_11", {}, {0: plan["donor"]})]
    res = {}
    for home, kw, owns in jobs:
        tmp = tempfile.mkdtemp(prefix="screenall_", dir=os.path.dirname(DEC))
        work = os.path.join(tmp, "home")
        shutil.copytree(f"{DEC}/homes/{home}", work)
        b = M._brain(work, cortex, 11, **kw)
        try:
            p = b._plastic()
            ids = list(tel)
            for k, own in owns.items():
                sc = score_alone(b, p, k, [tel[i] for i in ids])
                rows = {i: {"own": i in own, "text": tel[i].strip(), **s} for i, s in zip(ids, sc)}
                summ = {}
                for m in ("S0", "S1"):
                    o = sorted(r[m] for r in rows.values() if r["own"])
                    x = sorted(r[m] for r in rows.values() if not r["own"])
                    summ[m] = {"own_min": round(o[0], 3), "own_med": round(o[len(o) // 2], 3),
                               "other_max": round(x[-1], 3), "margin": round(o[0] - x[-1], 3),
                               "top_other": sorted(((r[m], r["text"]) for r in rows.values() if not r["own"]),
                                                   reverse=True)[:3],
                               "low_own": sorted(((r[m], r["text"]) for r in rows.values() if r["own"]))[:2]}
                lab = f"{home}:block{k + 1}:{p.blocks[k].label}"
                res[lab] = {"summary": summ, "rows": rows}
                print(lab, json.dumps({m: {q: summ[m][q] for q in ("own_min", "other_max", "margin")} for m in summ}),
                      "| S1 top other", summ["S1"]["top_other"][:2], flush=True)
        finally:
            b.release()
            shutil.rmtree(tmp, ignore_errors=True)
    json.dump(res, open(out_path, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
