# Capability: Lifelong learning / conversation (read-only battery harness; no brain default changes)
# Record: _scratch_sc/BATTERY_PLAN.md
# Expected-fail: none
"""The 43 generic probes (_scratch_sa/probes_generic.json, no owner content), each in a fresh session on a fresh home
(no lived memory beyond birth): saves every reply for a blind read. No sleep."""
import argparse, json, random, shutil
import numpy as np, torch
from brain.brain import Brain
from brain.eval import life_weekly as LW
ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--label", required=True)
ap.add_argument("--seeds", default="0,1,2"); ap.add_argument("--gain-row", type=float, default=None)
ap.add_argument("--brain-kw", default='{"sleep_steps": 480, "sleep_lr": 0.0005, "sleep_kl_weight": 3.0, "adapter_rank": 8}')
a = ap.parse_args()
from brain.cortex import model_size
if a.gain_row is not None:
    Brain.GAIN_BY_SIZE = dict(Brain.GAIN_BY_SIZE); Brain.GAIN_BY_SIZE[model_size(a.model)] = a.gain_row
P = json.load(open("_scratch_sa/probes_generic.json"))["probes"]
out = {"label": a.label, "model": a.model, "gain_row": a.gain_row, "runs": {}}
for seed in [int(x) for x in a.seeds.split(",")]:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    home = f"brain_data/_sc_probes_{a.label}_{seed}"
    shutil.rmtree(home, ignore_errors=True)
    b = Brain(home, name="Nova", friend="Dan", device="cuda", cortex_model=a.model, sleep_on_restart=False, lock=True, **json.loads(a.brain_kw))
    rows = []
    for p in P:
        LW._fresh(b); LW._reseed_q(seed, p["id"]); snap = LW._snapshot(b)
        try:
            rep, info = b.hear(p["text"])
        finally:
            LW._restore(b, snap); LW._fresh(b)
        rows.append({"id": p["id"], "text": p["text"], "label": p["label"], "reply": rep, "recalled": bool(info.get("recalled"))})
        print(p["id"], "=>", rep[:80].replace("\n", " "), flush=True)
    out["runs"][str(seed)] = rows
    b.release()
    json.dump(out, open(f"_scratch_sc/probes_{a.label}_s{seed}.json", "w"), indent=1)
print("DONE", a.label)
