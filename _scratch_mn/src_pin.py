"""SRC off-identity pin (12-24). 0.1B CPU, default stack (recall_choice hwq_led, led gain 0.5): 5 tellings, one night,
save, REOPEN (restart), one more telling + a restart night, then 6 '?' turns. Prints PIN {sha of recall_stats.pt,
episodes.json, cortex_adapters.pt, replies}. Run on the pinned tree (e5b976f43 brain code) and on the branch with the
switch absent/None; compare."""
import hashlib, json, os, random, shutil, sys
import numpy as np, torch
from brain import clock
from brain.brain import Brain
from brain.cortex import Cortex, resolve_model
T0 = 1_800_000_000.0
TELL = ["My cat is called Pixel.", "I drive a red Volvo.", "My sister's name is Marguerite.", "I work at a bakery.",
        "My cat Pixel is a tabby.", "My sister Marguerite lives in Lyon."]
CONV = ["What is my cat called?", "What car do I drive?", "What is my sister's name?", "Where do I work?",
        "Where does my sister live?", "What is your name?"]
home = sys.argv[1]
extra = json.loads(sys.argv[2]) if len(sys.argv) > 2 else {}
shutil.rmtree(home, ignore_errors=True)
def _hear(b, c):
    torch.manual_seed(0); np.random.seed(0); random.seed(0)
    return b.hear(c)
cortex = Cortex(model_path=resolve_model("0.1b"), device="cpu")
t = iter(range(10 ** 7)); clock.set(lambda: T0 + next(t) * 1e-3)
kw = dict(sleep_on_restart=False, sleep_steps=6, sleep_seed=7, inquiry=None, recall_choice="hwq_led", recall_led_gain=0.5, **extra)
b = Brain(home, cortex=cortex, **kw)
for x in TELL[:5]:
    _hear(b, x)
b.sleep(); b.save(); b.release()
b = Brain(home, cortex=cortex, **kw)
_hear(b, TELL[5]); b.sleep(); b.save()
reps = []
for c in CONV:
    reps.append(_hear(b, c))
b.save(); b.release()
sha = lambda f: hashlib.sha256(open(os.path.join(home, f), "rb").read()).hexdigest()
print("PIN", json.dumps({"stats": sha("recall_stats.pt"), "episodes": sha("episodes.json"), "adapters": sha("cortex_adapters.pt"), "replies": reps,
                         "files": sorted(os.listdir(home))}))
