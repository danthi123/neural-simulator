import sys, os, json, shutil, argparse, re
import torch
from brain.brain import Brain, _is_telling, _rng_get, _rng_set
from brain import recall_choice as RC
from brain import hippocampus as HP

ap = argparse.ArgumentParser()
ap.add_argument("--variant", required=True)   # main | hipoff | iroff | cortex
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--force", action="store_true")
ap.add_argument("--replies", default="brain_data/_rp_script/replies.txt")
ap.add_argument("--upto", type=int, default=999)
ap.add_argument("--tag", default="")
ap.add_argument("--brain-kw", default="{}")
ap.add_argument("--birth-name", action="store_true")
ap.add_argument("--model", default="1.5b")
ap.add_argument("--lines", default="brain_data/_rp_script/lines.txt")
a = ap.parse_args()
name = f"sc_m{a.model}_{a.variant}{'_tf' if a.force else ''}{a.tag}_s{a.seed}"
home = f"brain_data/_rp_owner_replay_{name}"
if os.path.isdir(home):
    shutil.rmtree(home)
import random, numpy as np
random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)

CAP = {}
_ps = RC.pool_scores
def ps(*x, **k):
    out = _ps(*x, **k); CAP["s"] = [float(v) for v in out[0]]; return out
RC.pool_scores = ps
_dec = RC.decide
def dec(stats, ep_rows, created, cand, *x, **k):
    CAP["cand"] = list(cand); return _dec(stats, ep_rows, created, cand, *x, **k)
RC.decide = dec
_cmp = HP.Hippocampus._compete
def cmp_(self, score, question, now, sims=None):
    CAP["hip_score"] = [float(v) for v in score]; CAP["hip_question"] = bool(question)
    out = _cmp(self, score, question, now, sims)
    CAP["hip_out"] = [None if out[0] is None else self.episodes.index(out[0]), float(out[1])]
    return out
HP.Hippocampus._compete = cmp_

kw = json.loads(a.brain_kw)
if a.birth_name:
    import brain.brain as _bb
    _bb.BIRTH = "System: A friendly conversation between a young digital brain named Nova and a person.\n\n"
if a.variant in ("iroff", "cortex"):
    kw["inner_recollection"] = False
b = Brain(home, name="Nova", friend="Dan", device="cuda", cortex_model=a.model, sleep_on_restart=False, lock=True, **kw)
if a.variant in ("hipoff", "cortex"):
    b.hippocampus.enabled = False

import copy as _copy
from brain import cortex as _CX
DIAG = {"calls": [], "cf": None}
_spk = b.cortex.speak
def _spk2(logits, st, **k):
    p = torch.softmax(logits.float(), -1)
    top = torch.topk(p, 6)
    DIAG["calls"].append({"top": [(int(i), b.cortex.pipe.decode([int(i)]), round(float(v), 4)) for v, i in zip(top.values, top.indices)],
                          "p_eot": round(float(p[_CX.END_OF_TEXT]), 4), "H": round(float(-(p * torch.log(p + 1e-12)).sum()), 3)})
    return _spk(logits, st, **k)
b.cortex.speak = _spk2
_say0 = b._say
def _say2(text, info, active, on, erm=None):
    out = _say0(text, info, active, on, erm)
    if not DIAG.get("in_cf"):
        DIAG["last"] = (text, active, on, erm)
    return out
b._say = _say2
def counterfactuals(info):
    text, active, on, erm = DIAG["last"]
    res = {}
    DIAG["in_cf"] = True
    rng = _rng_get(); occ = _copy.deepcopy(b._occ); ml = len(b.monitor_log)
    try:
        for nm, kw in (("adapters_off", dict(active=active, on=False, erm=None)),
                       ("no_reinstate", dict(active=b.state, on=on, erm=erm)),
                       ("no_reinstate_adapters_off", dict(active=b.state, on=False, erm=None)),
                       ("same_again", dict(active=active, on=on, erm=erm))):
            outs = []
            for _ in range(5):
                n0 = len(DIAG["calls"])
                r = _say0(text, dict(info), kw["active"], kw["on"], kw["erm"])
                outs.append(r)
            res[nm] = {"empty": sum(1 for o in outs if not o.strip()), "n": len(outs), "ex": outs[0][:60]}
    finally:
        _rng_set(rng); b._occ.clear(); b._occ.update(occ); del b.monitor_log[ml:]; DIAG["in_cf"] = False
    return res

stack = {"default_stack": getattr(b, "default_stack", None), "ir": b.inner_recollection, "rc": b.recall_choice, "kw": kw, "birth_name": a.birth_name,
         "led_gain": b.recall_led_gain, "n_eps0": len(b.hippocampus.episodes)}
print("STACK", json.dumps(stack, default=str)[:600], flush=True)
FORCED = open(a.replies).read().splitlines() if a.force else []
CUR = {"n": 0}
if a.force:
    _ce = b.commit_exchange
    b.commit_exchange = lambda text, reply, state: _ce(text, FORCED[CUR["n"] - 1] if CUR["n"] <= a.upto else reply, state)
    if b._rc is not None:
        _ob = b._rc.observe
        b._rc.observe = lambda base, heard, said: _ob(base, heard, FORCED[CUR["n"] - 1] if CUR["n"] <= a.upto else said)
idx = lambda t: next((i for i, e in enumerate(b.hippocampus.episodes) if e.text == t), None)
rows = []
for n, line in enumerate(open(a.lines).read().splitlines(), 1):
    CAP.clear()
    h = b.hippocampus
    diag = None
    if h.enabled and h.episodes:
        rng = _rng_get()
        sims = h.similarities(b.cortex, b.base, line)
        diag = {"sims": [round(float(v), 4) for v in sims], "eff_strength": [round(h.effective_strength(e), 3) for e in h.episodes],
                "perm": [bool(e.permanent) for e in h.episodes], "uses": [e.uses for e in h.episodes]}
        _rng_set(rng)
    n_before = len(h.episodes)
    CUR["n"] = n
    DIAG["calls"].clear()
    reply, info = b.hear(line)
    dcalls = list(DIAG["calls"])
    cf = counterfactuals(info) if (not reply.strip() and DIAG.get('last')) else None
    if a.force and n <= a.upto:
        b._recent_replies[-1] = FORCED[n - 1]
    rec = {"turn": n, "user": line, "telling": _is_telling(line), "reply": reply, "forced": (FORCED[n - 1] if a.force else None), "stored": info.get("stored"),
           "stored_idx": (n_before if len(h.episodes) > n_before else None), "n_eps": len(h.episodes),
           "recalled_idx": idx(info["recalled"]) if info.get("recalled") else None,
           "recalled_text": info.get("recalled"), "similarity": info.get("similarity"), "fetch": info.get("fetch"),
           "rc": info.get("recall_choice"), "ir": info.get("inner_recollection"), "idh": info.get("self_homeostat"), "hwq": {k: CAP.get(k) for k in ("cand", "s")},
           "hip": {k: CAP.get(k) for k in ("hip_score", "hip_question", "hip_out")}, "diag": diag, "calls": dcalls, "cf": cf, "adapters_on": DIAG["last"][2] if DIAG.get("last") else None}
    rows.append(rec)
    print(f"{n:2d} tell={int(rec['telling'])} rec={rec['recalled_idx']} | {line[:50]} => {reply[:90]}", flush=True)
eps = [{"i": i, "text": e.text, "perm": e.permanent, "uses": e.uses, "strength": round(e.strength, 3)} for i, e in enumerate(b.hippocampus.episodes)]
json.dump({"variant": name, "stack": stack, "turns": rows, "episodes": eps}, open(f"_scratch_sc/diag/{name}.json", "w"), default=str, indent=1)
b.release()
print("DONE", name)
