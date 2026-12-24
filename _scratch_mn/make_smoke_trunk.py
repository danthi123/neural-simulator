import sys, shutil
sys.path.insert(0, "brain/tests")
import torch
from brain import clock
from brain.brain import Brain
from brain.cortex import Cortex, resolve_model
from brain.eval import life
T0 = life.day_start(39)
t = iter(range(10 ** 7)); clock.set(lambda: T0 + next(t) * 1e-3)
home = "_scratch_mn/work/smoke_trunk"; shutil.rmtree(home, ignore_errors=True)
c = Cortex(model_path=resolve_model("0.1b"), device="cpu")
b = Brain(home, cortex=c, sleep_on_restart=False, sleep_steps=6, sleep_seed=42, inquiry=None)
for n in range(2):
    for s in ["My cat is called Pixel.", "I drive a red Volvo.", "My sister's name is Marguerite."]:
        b.hear(s)
    b.sleep()
b.save(); b.release(); print("ok")
