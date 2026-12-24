"""ADDRESSING read, GPU half (12-24/25). READ-ONLY on a disk copy of the saved day-40 L-dev-04 s42 trunk. Spec: brain/research/2026-12-24-addressing-research-gate.md
and its section 6 (definitions fixed before the read). Dumps layer-8 adapters-off birth-base rows only; all scoring is CPU (_scratch_ad/score.py).
Rows: ep_alone (205, as R2), ep_ctx2 / ep_ctx1 (episode read after its 2 / 1 preceding same-session user turns; own rows kept),
cue ('User: <q>?' x50, read alone), draft ('User: <H0 brain draft>' x50), hist (every lived '?' cue text of the trunk's RecallStats)."""
import json, os, shutil, socket, subprocess
import torch
from brain import clock
from brain.brain import Brain
from brain.eval import life, life_long as LL
from brain.recall_choice import read_rows

LIFE = "_scratch_data/lives/L-dev-04.json"
TRUNK = "brain_data/_d1_L-dev-04_on_s42/trunk"
WORK = "_scratch_ad/work/trunk"
OUT = "_scratch_ad/rows.pt"
SEED, CP = 42, 40


def main():
    os.makedirs(os.path.dirname(WORK), exist_ok=True)
    shutil.rmtree(WORK, ignore_errors=True)
    shutil.copytree(TRUNK, WORK)
    from brain.cortex import Cortex, resolve_model
    cortex = Cortex(model_path=resolve_model("1.5b"), device="cuda", cuda_precision="fp16")
    L = LL.load_life(LIFE)
    qs = LL.questions(L, CP, SEED, 0)
    sim = life.SimClock(); clock.set(sim.now); sim.to(life.day_start(CP) + 5 * 3600)
    b = Brain(WORK, cortex=cortex, lock=True, **life.arm_kw("intact", {"sleep_seed": SEED}))
    hip = b.hippocampus; ch = hip.choice
    eps = list(hip.episodes)
    enc, plastic, layer = ch.encode, ch.plastic_of(), ch.layer
    rd = lambda ids: read_rows(plastic, b.base, ids, layer).half()
    texts = [e.text for e in eps]
    raw = L if isinstance(L, dict) else None
    # user-turn index of every lived episode (unique match, checked in the dev read: 202 of 205)
    turns = {}
    for si, s in enumerate(L["sessions"]):
        us = [t["text"] for t in s["turns"] if t["speaker"] == "user"]
        for i, u in enumerate(us): turns["User: " + u] = (si, i, us)
    ep_alone, ep_c2, ep_c1, ctx_n = [], [], [], []
    for t in texts:
        ids = list(enc(f"{t}\n\n"))
        ep_alone.append(rd(ids))
        m = turns.get(t.strip())
        for k, store in ((2, ep_c2), (1, ep_c1)):
            if m is None:
                store.append(ep_alone[-1]); continue
            si, i, us = m
            pre = us[max(0, i - k):i]
            cids = []
            for p in pre: cids += list(enc(f"User: {p}\n\n"))
            if not cids:
                store.append(ep_alone[-1]); continue
            store.append(rd(cids + ids)[len(cids):])
        ctx_n.append(0 if m is None else min(2, m[1]))
    cue_t = [q["text"] if q["text"].strip().endswith("?") else q["text"] + "?" for q in qs]
    cue_t = cue_t + ["What's your name?"]   # identity probe (not among the 50 questions): row 50
    cue = [rd(list(enc(f"User: {c}\n\n"))) for c in cue_t]
    pc = json.load(open("_scratch_mn/probe_collapse.json"))["variants"]
    H0 = [v for v in pc if v["name"] == "H0"][0]["rows"]
    dr = {r["qid"]: r["brain"] for r in H0}
    draft_t = [dr.get(q["qid"]) for q in qs] + [None]
    draft = [rd(list(enc(f"User: {d}\n\n"))) if d else None for d in draft_t]
    hist_t = list(ch.stats.cue.keys())
    hist = [rd(list(enc(f"User: {h}\n\n"))) for h in hist_t]
    torch.save({"host": socket.gethostname(), "gpu": torch.cuda.get_device_name(0), "git": subprocess.getoutput("git rev-parse HEAD"),
                "ep_text": texts, "ep_perm": [bool(e.permanent) for e in eps], "ep_created": [float(e.created) for e in eps],
                "ep_alone": ep_alone, "ep_ctx2": ep_c2, "ep_ctx1": ep_c1, "ctx_n": ctx_n,
                "qid": [q["qid"] for q in qs] + ["IDENT"], "cue_text": cue_t, "cue": cue, "draft_text": draft_t, "draft": draft,
                "hist_text": hist_t, "hist": hist}, OUT)
    b.release(); shutil.rmtree(WORK, ignore_errors=True)
    print("wrote", OUT, len(texts), len(cue), len(hist))


if __name__ == "__main__":
    main()
