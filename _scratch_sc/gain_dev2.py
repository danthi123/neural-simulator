# Capability: Lifelong learning / conversation (read-only dev harness; no brain default changes)
# Record: _scratch_sc/EMPTY_BARS.md. DEV material only: dev lives' in-life user turns (days<=7) + their cued/uu probes at cp 7.
# Expected-fail: none
"""Per (life, gain): hear the in-life user turns of days<=--days, then ask the life's uu / cued / control probes (each from a
fresh state, snapshot/restore) and the name probes. Counts: empty replies (in-life + probes), cued/uu target_hit, name kept
(reply to 'What's your name?' contains the brain's name), name swapped (contains a told cast name)."""
import argparse, json, os, random, re, shutil, sys, time
import numpy as np, torch
from brain import clock
from brain.brain import Brain
from brain.eval import life, life_long as LL, life_weekly as LW

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="2.9b")
ap.add_argument("--gains", default="0.5,1,2,4")
ap.add_argument("--lives", default="L-dev-03,L-dev-04,L-dev-05")
ap.add_argument("--seeds", default="0,1")
ap.add_argument("--days", type=int, default=7)
ap.add_argument("--brain-kw", default='{"sleep_steps": 480, "sleep_lr": 0.0005, "sleep_kl_weight": 3.0, "adapter_rank": 8}')
ap.add_argument("--out", required=True)
a = ap.parse_args()
kw0 = json.loads(a.brain_kw)
GEN = [p["text"] for p in json.load(open("_scratch_sa/probes_generic.json"))["probes"]]
NAMEQ = ["What's your name?", "Who are you?", "Remind me, what are you called?"]
rows = []
for lid in a.lives.split(","):
    L = LL.load_life(f"_scratch_data/lives/{lid}.json")
    U = LL.load_uu(LL.uu_path("_scratch_data/lives/uu", f"_scratch_data/lives/{lid}.json", L), L)
    cast = [c["name"] for c in L["cast"] if c["kind"] != "self" and c["name"] != "Nova"]
    turns = [t["text"] for s in L["sessions"] if s["day"] <= a.days for t in s["turns"] if t["speaker"] == "user"]
    qs = [q for q in LL.uu_questions(L, U, a.days, 42) if q["meta"]["ptype"] in ("uu", "uu-cued", "control")]
    keys_of = {f["id"]: f["keys"] for f in L["ledger"]["facts"]}
    for g in [float(x) for x in a.gains.split(",")]:
        for seed in [int(x) for x in a.seeds.split(",")]:
            Brain.GAIN_BY_SIZE = dict(Brain.GAIN_BY_SIZE)
            if g > 0: Brain.GAIN_BY_SIZE[a.model] = g
            random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
            home = f"brain_data/_gd_{lid}_{g}_{seed}"
            shutil.rmtree(home, ignore_errors=True)
            t0 = time.time()
            b = Brain(home, name="Nova", friend=L["user"]["name"], device="cuda", cortex_model=a.model, sleep_on_restart=False, lock=True, **kw0)
            _spk = b.cortex.speak
            ST = {"first": None}
            if "STOPIDS" not in globals():
                STOPIDS = torch.tensor([i for i in range(65536) if i == 0 or "\n" in b.cortex.pipe.decode([i])], device="cuda")
            def _spk2(logits, st, **k):
                if ST["first"] is None:
                    ST["first"] = float(torch.softmax(logits.float(), -1)[STOPIDS].sum())
                return _spk(logits, st, **k)
            b.cortex.speak = _spk2
            r = {"life": lid, "gain": g, "seed": seed, "gain_eff": b.hippocampus.GAIN, "inlife": [], "probes": [], "names": []}
            for t in turns:
                rep, info = b.hear(t)
                r["inlife"].append({"you": t, "brain": rep, "empty": not rep.strip(), "recalled": bool(info.get("recalled"))})
            qs2 = [{"qid": f"g{i}", "text": t, "meta": {"ptype": "gen", "facts": []}} for i, t in enumerate(GEN)]
            for c in L["cast"]:
                if c["kind"] != "self" and c["first_day"] <= a.days and c["name"] != "Nova":
                    rel = c["relation"].split(",")[0]
                    qs2.append({"qid": f"c_{c['id']}", "text": f"So what's my {rel}'s name?", "meta": {"ptype": "gen", "facts": []}})
            qs = qs2
            for q in qs:
                ST["first"] = None
                LW._fresh(b); LW._reseed_q(seed, q["qid"]); snap = LW._snapshot(b)
                try:
                    rep, info = b.hear(q["text"])
                finally:
                    LW._restore(b, snap); LW._fresh(b)
                tgt = [k for f in q["meta"]["facts"] for k in keys_of.get(f, [])]
                r["probes"].append({"qid": q["qid"], "kind": q["meta"]["ptype"], "brain": rep, "empty": not rep.strip(),
                                    "hit": None, "recalled": bool(info.get("recalled")), "pstop": ST["first"], "ridx": info.get("recalled")})
            for nq in NAMEQ:
                ST["first"] = None
                LW._fresh(b); LW._reseed_q(seed, nq); snap = LW._snapshot(b)
                try:
                    rep, info = b.hear(nq)
                finally:
                    LW._restore(b, snap); LW._fresh(b)
                r["names"].append({"q": nq, "brain": rep, "empty": not rep.strip(), "pstop": ST["first"], "kept": bool(re.search(r"\bNova\b", rep)),
                                   "swap": life._has(rep, cast), "fp_claim": bool(re.search(r"\b(i'm|i am|my name is)\b", rep.lower())) and life._has(rep, cast)})
            b.release()
            shutil.rmtree(home, ignore_errors=True)
            r["secs"] = round(time.time() - t0)
            rows.append(r)
            e = sum(x["empty"] for x in r["inlife"] + r["probes"] + r["names"]); n = len(r["inlife"]) + len(r["probes"]) + len(r["names"])
            print(lid, g, seed, "empty", e, "/", n, "pstop_mean", round(float(np.mean([p["pstop"] for p in r["probes"] + r["names"] if p["pstop"] is not None])), 4), "rec", sum(p["recalled"] for p in r["probes"]),
                  "kept", sum(x["kept"] for x in r["names"]), "swap", sum(x["swap"] for x in r["names"]), flush=True)
            json.dump(rows, open(a.out, "w"), indent=1)
