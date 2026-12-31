"""0.1B CPU smoke of dream_nights='rebuild' / 'rebuild_dedup' / 'rebuild_contrast' (mechanics, not a result): three days
(three nights) each, same seed. Run: PYTHONPATH=. CPUSIM_REMOTE=0 bash tools/cpusim.sh 6 -- .venv/bin/python -u _scratch_dn/smoke_dedup.py"""
import json, shutil, sys, time
from brain import clock
from brain.brain import Brain
from brain.cortex import Cortex, resolve_model
import brain.dream_nights as DN
DN.G1_PER_TELLING, DN.G2_PER_NIGHT, DN.REPLY_TOKENS = 4, 8, 8
cx = Cortex(model_path=resolve_model("0.1b"), device="cpu")
out = {}
for mode in ("rebuild", "rebuild_dedup", "rebuild_contrast"):
    home = f"_scratch/dd_smoke_{mode}"
    shutil.rmtree(home, ignore_errors=True)
    t = iter(range(10 ** 7)); clock.set(lambda: 1_800_000_000.0 + next(t) * 1e-3)
    b = Brain(home, cortex=cx, sleep_on_restart=False, sleep_steps=8, sleep_seed=7, inquiry=None, dream_nights=mode)
    recs = []
    for day in (["My cat is called Pixel.", "I drive a red Volvo.", "My sister Marguerite lives in Bergen."],
                ["My brother Tomas works at the harbour.", "I started learning the cello last month."],
                ["My cat Pixel hates the rain.", "I sold the red Volvo and bought a bike."]):
        for x in day:
            b.hear(x)
        t0 = time.time(); b.sleep()
        r = b.last_dream_record
        with DN.sleeping():
            bank = DN.Bank(home).load()
        recs.append({"night": r["night"], "s": round(time.time() - t0, 1), "added": r["added"],
                     "teacher_identical_share": r["teacher_identical_share"], "bank_after": r["bank_after"],
                     "dedup": r.get("dedup"), "contrast": r.get("contrast"), "bank_unique_ids": len({tuple(i["reply_ids"]) for i in bank}),
                     "norm": round(r["norm"], 4), "item_kl_last": round(r["train"]["item_kl_last"], 4)})
        print(mode, json.dumps(recs[-1]), flush=True)
    print(mode, "reply after:", b.hear("Any idea for my weekend?")[0][:80])
    b.save(); b.release()
    out[mode] = recs
json.dump(out, open("_scratch_dn/res/smoke_dedup_0.1b.json", "w"), indent=1)
