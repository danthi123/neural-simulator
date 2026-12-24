"""HSW byte-identity pin: one night + 10 replies on a fixed 0.1B CPU home. Prints a JSON {sha, replies, kw}.
Run on the pinned HEAD tree (no sleep_write_stream kwarg) and on the branch with sleep_write_stream=None; compare."""
import hashlib, json, os, random, shutil, sys
import numpy as np, torch
from brain import clock
from brain.brain import Brain
from brain.cortex import Cortex, resolve_model

T0 = 1_800_000_000.0
TELL = ["My cat is called Pixel.", "I drive a red Volvo.", "My sister's name is Marguerite.", "I work at a bakery."]
CONV = ["What is my cat called?", "Tell me a short story about a fox.", "What car do I drive?", "How are you today?",
        "What is my sister's name?", "Where do I work?", "Tell me about your day.", "Do you like music?",
        "What is my cat called?", "Who is Marguerite?"]
extra = json.loads(sys.argv[2]) if len(sys.argv) > 2 else {}
home = sys.argv[1]
shutil.rmtree(home, ignore_errors=True)
cortex = Cortex(model_path=resolve_model("0.1b"), device="cpu")
t = iter(range(10 ** 7))
clock.set(lambda: T0 + next(t) * 1e-3)
b = Brain(home, cortex=cortex, sleep_on_restart=False, sleep_steps=6, sleep_seed=7, inquiry=None, **extra)
for x in TELL:
    b.hear(x)
b.sleep()
b.save()
def _hear(c):
    torch.manual_seed(0); np.random.seed(0); random.seed(0)
    return b.hear(c)
reps = [_hear(c) for c in CONV]
b.save()
sha = hashlib.sha256(open(os.path.join(home, "cortex_adapters.pt"), "rb").read()).hexdigest()
print("PIN", json.dumps({"sha": sha, "replies": reps}))
