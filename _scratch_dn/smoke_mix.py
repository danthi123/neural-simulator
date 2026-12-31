"""0.1B CPU smoke of dream_nights='rebuild_dedup' / 'rebuild_mix' / 'rebuild_mix_mask' (mechanics, not a result): three days
(three nights) each, same seed. Run: PYTHONPATH=. CPUSIM_REMOTE=0 bash tools/cpusim.sh 6 -- .venv/bin/python -u _scratch_dn/smoke_mix.py"""
import json, shutil, time
from brain import clock
from brain.brain import Brain
from brain.cortex import Cortex, resolve_model
import brain.dream_nights as DN
DN.G1_PER_TELLING, DN.G2_PER_NIGHT, DN.REPLY_TOKENS = 4, 8, 8
cx = Cortex(model_path=resolve_model("0.1b"), device="cpu")
out = {}
for mode in ("rebuild_dedup", "rebuild_mix", "rebuild_mix_mask"):
    home = f"_scratch/dr_smoke_{mode}"
    shutil.rmtree(home, ignore_errors=True)
    t = iter(range(10 ** 7)); clock.set(lambda: 1_800_000_000.0 + next(t) * 1e-3)
    b = Brain(home, cortex=cx, sleep_on_restart=False, sleep_steps=24, sleep_seed=7, inquiry=None, dream_nights=mode)
    recs = []
    for day in (["My cat is called Pixel.", "I drive a red Volvo.", "My sister Marguerite lives in Bergen."],
                ["My brother Tomas works at the harbour.", "I started learning the cello last month."],
                ["My cat Pixel hates the rain.", "I sold the red Volvo and bought a bike."]):
        for x in day:
            b.hear(x)
        t0 = time.time(); b.sleep()
        r = b.last_dream_record
        recs.append({"night": r["night"], "mode": r["mode"], "s": round(time.time() - t0, 1), "steps": r["train"]["steps"],
                     "bank_after": r["bank_after"], "mix": r.get("mix"), "bank_reads_awake": DN.READS["awake"],
                     "item_kl_last": round(r["train"]["item_kl_last"], 4), "norm": round(r["norm"], 4)})
        print(mode, json.dumps(recs[-1]), flush=True)
    b.save(); b.release()
    out[mode] = recs
json.dump(out, open("_scratch_dn/res_dr/smoke_mix_0.1b.json", "w"), indent=1)
