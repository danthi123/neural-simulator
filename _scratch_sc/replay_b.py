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
ap.add_argument("--label", required=True)
ap.add_argument("--gain-row", type=float, default=None)
ap.add_argument("--lines", default="brain_data/_rp_script/lines.txt")
a = ap.parse_args()
name = f"sc_{a.label}_{a.variant}{'_tf' if a.force else ''}{a.tag}_s{a.seed}"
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
from brain.cortex import model_size as _ms
if a.gain_row is not None:
    import brain.brain as _b2
    _b2.Brain.GAIN_BY_SIZE = dict(_b2.Brain.GAIN_BY_SIZE); _b2.Brain.GAIN_BY_SIZE[_ms(a.model)] = a.gain_row
if a.birth_name:
    import brain.brain as _bb
    _bb.BIRTH = "System: A friendly conversation between a young digital brain named Nova and a person.\n\n"
if a.variant in ("iroff", "cortex"):
    kw["inner_recollection"] = False
b = Brain(home, name="Nova", friend="Dan", device="cuda", cortex_model=a.model, sleep_on_restart=False, lock=True, **kw)
if a.variant in ("hipoff", "cortex"):
    b.hippocampus.enabled = False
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
    reply, info = b.hear(line)
    if a.force and n <= a.upto:
        b._recent_replies[-1] = FORCED[n - 1]
    rec = {"turn": n, "user": line, "telling": _is_telling(line), "reply": reply, "forced": (FORCED[n - 1] if a.force else None), "stored": info.get("stored"),
           "stored_idx": (n_before if len(h.episodes) > n_before else None), "n_eps": len(h.episodes),
           "recalled_idx": idx(info["recalled"]) if info.get("recalled") else None,
           "recalled_text": info.get("recalled"), "similarity": info.get("similarity"), "fetch": info.get("fetch"),
           "rc": info.get("recall_choice"), "ir": info.get("inner_recollection"), "idh": info.get("self_homeostat"), "hwq": {k: CAP.get(k) for k in ("cand", "s")},
           "hip": {k: CAP.get(k) for k in ("hip_score", "hip_question", "hip_out")}, "diag": diag}
    rows.append(rec)
    print(f"{n:2d} tell={int(rec['telling'])} rec={rec['recalled_idx']} | {line[:50]} => {reply[:90]}", flush=True)
eps = [{"i": i, "text": e.text, "perm": e.permanent, "uses": e.uses, "strength": round(e.strength, 3)} for i, e in enumerate(b.hippocampus.episodes)]
json.dump({"variant": name, "stack": stack, "turns": rows, "episodes": eps}, open(f"brain_data/_rp_out/{name}.json", "w"), default=str, indent=1)
b.release()
print("DONE", name)
