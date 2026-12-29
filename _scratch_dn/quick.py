import time, json, os, shutil, sys
from brain import clock
from brain.brain import Brain
from brain.cortex import Cortex, resolve_model
import brain.dream_nights as DN
DN.G1_PER_TELLING, DN.G2_PER_NIGHT, DN.REPLY_TOKENS = 2, 4, 8
cx = Cortex(model_path=resolve_model("0.1b"), device="cpu")
home = "_scratch/dn_quick"
shutil.rmtree(home, ignore_errors=True)
t = iter(range(10**7)); clock.set(lambda: 1_800_000_000.0 + next(t) * 1e-3)
b = Brain(home, cortex=cx, sleep_on_restart=False, sleep_steps=4, sleep_seed=7, inquiry=None, dream_nights="rebuild", sleep_log=print)
for x in ["My cat is called Pixel.", "I drive a red Volvo.", "My sister Marguerite lives in Bergen."]:
    print(b.hear(x)[0][:60])
t0=time.time(); L=b.sleep(); print("night s", round(time.time()-t0,1), L[:2])
r=b.last_dream_record
print(json.dumps({k:v for k,v in r.items() if k not in ("dreams",)}, indent=0, default=str)[:3000])
for d in r["dreams"][:6]: print(d)
b.save(); b.release()
