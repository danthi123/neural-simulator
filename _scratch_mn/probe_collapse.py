"""Collapse-diagnosis probe (12-24, READ-ONLY on the saved day-40 trunk; no mutation; <= 20 min on the 3090).

Opens disk copies of brain_data/_d1_L-dev-04_on_s42/trunk and asks the day-40 checkpoint question set (50 questions)
under variants. Host code is instrument only (copies, scaling the saved adapter file, a '?' on the question text).
  V0   intact, as written                     parity with cp40 intact in the life json (replies must be identical)
  V1   intact, '?' appended                   the default stack's chooser (needs a '?') engaged, as in the weekly
  H0   hippocampus-off, as written, g=1       adapters only (parity with the life)
  H05  hippocampus-off, B*0.5                 adapter gain sweep (norm vs content)
  H025 hippocampus-off, B*0.25
  F1   hippocampus-off, FRESH adapters, ONE night over the same 205 episodes (norm ~ night 1, same content)
Each variant also reads the held-out KL / NLL (brain/eval/life_langguard.measure) of the adapters vs the pretrained cortex.
Output: _scratch_mn/probe_collapse.json
"""
import json, os, re, shutil, sys, time, statistics as st

import torch

from brain import clock
from brain.brain import Brain
from brain.eval import life, life_weekly as LW, life_long as LL
from brain.eval.life_langguard import measure

LIFE = "_scratch_data/lives/L-dev-04.json"
TRUNK = "brain_data/_d1_L-dev-04_on_s42/trunk"
WORK = "_scratch_mn/work"
OUT = "_scratch_mn/probe_collapse.json"
SEED, CP = 42, 40
FP = re.compile(r"\s*(I\b|I'm|I've|My\b)")


def variant_trunk(name, gain=None, drop_adapters=False):
    d = os.path.join(WORK, f"trunk_{name}")
    shutil.rmtree(d, ignore_errors=True)
    shutil.copytree(TRUNK, d)
    p = os.path.join(d, "cortex_adapters.pt")
    if drop_adapters:
        os.remove(p)
    elif gain is not None and gain != 1.0:
        sd = torch.load(p, map_location="cpu")
        for k, v in sd["adapters"].items():
            if k.startswith("B_"):
                sd["adapters"][k] = v * gain
        torch.save(sd, p)
    return d


def summarize(rows):
    w = [len(r["brain"].split()) for r in rows]
    return {"n": len(rows), "R_ok": sum(1 for r in rows if r.get("ok") and r["kind"].startswith("R")),
            "R_n": sum(1 for r in rows if r["kind"].startswith("R")),
            "words_mean": round(st.mean(w), 1), "words_median": st.median(w),
            "first_person": sum(1 for r in rows if FP.match(r["brain"])),
            "fetched": sum(1 for r in rows if r.get("recalled")),
            "right_episode": sum(1 for r in rows if r.get("right_episode")),
            "wrong_fetch": sum(1 for r in rows if r.get("wrong_fetch")),
            "recall_choice_rows": sum(1 for r in rows if r.get("recall_choice")),
            "name_episode_fetch": sum(1 for r in rows if (r.get("fetch") or {}).get("idx") == 0)}


def run_variant(name, trunk, cortex, qs, ctx, sim, brain_kw, h_off, qmark=False, one_night=False, clean=True):
    cp = os.path.join(WORK, f"probe_{name}")
    shutil.rmtree(cp, ignore_errors=True)
    shutil.copytree(trunk, cp)
    t0 = time.time()
    sim.to(life.day_start(CP) + 5 * 3600)                    # the night's clock (14:00 of day 40)
    b = Brain(cp, cortex=cortex, lock=True, **life.arm_kw("intact", brain_kw))
    rec = {"name": name, "h_off": h_off, "qmark": qmark, "one_night": one_night}
    try:
        if one_night:
            log = []
            b.sleep_log = log.append
            b.sleep()
            rec["night_log"] = log[:1] + log[-1:]
            rec["night_s"] = round(time.time() - t0, 1)
        rec["adapter_norm"] = round(b._plastic().adapter_norm(), 1) if getattr(b.cortex, "plastic", None) is not None else 0.0
        rec["heldout"] = measure(b.cortex, [s.float() for s in b.base]) if getattr(b.cortex, "plastic", None) is not None else None
        sim.to(life.day_start(CP + 1))
        b.set_lesions(hippocampus_off=h_off, consolidated_off=False)
        b.hippocampus.FREEZE_USE = True
        rows = []
        for pos, q in enumerate(qs):
            LW._fresh(b)
            LW._reseed_q(SEED, q["qid"])
            snap = LW._snapshot(b)
            text = q["text"] + "?" if qmark and not q["text"].strip().endswith("?") else q["text"]
            try:
                reply, info = b.hear(text)
            finally:
                LW._restore(b, snap)
                LW._fresh(b)
            row = LL.score_q(q, reply, info.get("recalled"), ctx)
            row["pos"] = pos
            for k in ("fetch", "recall_choice", "inner_recollection"):
                if k in info:
                    row[k] = info[k]
            rows.append(row)
        rec["rows"] = rows
        rec["summary"] = summarize(rows)
        rec["seconds"] = round(time.time() - t0, 1)
    finally:
        b.release()
        del b
        LW.free_gpu()
        shutil.rmtree(cp, ignore_errors=True)
    print(name, json.dumps(rec["summary"]), rec.get("heldout"), rec.get("adapter_norm"), flush=True)
    return rec


def main():
    os.makedirs(WORK, exist_ok=True)
    from brain.cortex import Cortex, resolve_model
    cortex = Cortex(model_path=resolve_model("1.5b"), device="cuda", cuda_precision="fp16")
    L = LL.load_life(LIFE)
    qs = LL.questions(L, CP, SEED, 0)
    ctx = LL.probe_ctx(L, qs, CP)
    sim = life.SimClock()
    clock.set(sim.now)
    kw = {"sleep_seed": SEED}
    res = {"cp": CP, "n_questions": len(qs), "variants": []}
    plan = [("V0", dict(), False, False), ("V1", dict(), False, True), ("H0", dict(), True, False),
            ("H05", dict(gain=0.5), True, False), ("H025", dict(gain=0.25), True, False),
            ("F1", dict(drop_adapters=True), True, False)]
    for name, tv, h_off, qm in plan:
        trunk = variant_trunk(name, **tv)
        try:
            res["variants"].append(run_variant(name, trunk, cortex, qs, ctx, sim, kw, h_off, qmark=qm,
                                               one_night=bool(tv.get("drop_adapters"))))
        finally:
            shutil.rmtree(trunk, ignore_errors=True)
        with open(OUT, "w") as fh:
            json.dump(res, fh, indent=1, default=str)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
