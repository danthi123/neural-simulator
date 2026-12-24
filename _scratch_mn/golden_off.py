"""Golden OFF run (CPU, 0.1B): 2 nights, prints sha of adapters, episodes.json, sleep_log, RNG state. Run on any tree."""
import hashlib, json, os, shutil, sys, random
import numpy as np, torch
from brain import clock
from brain.brain import Brain
from brain.cortex import Cortex, resolve_model
T0 = 1_800_000_000.0
def main(extra):
    t = iter(range(10 ** 7)); clock.set(lambda: T0 + next(t) * 1e-3)
    home = "_scratch_mn/work/golden_home"; shutil.rmtree(home, ignore_errors=True)
    c = Cortex(model_path=resolve_model("0.1b"), device="cpu")
    log = []
    b = Brain(home, cortex=c, sleep_on_restart=False, sleep_steps=3, sleep_seed=7, inquiry=None, sleep_log=log.append, **extra)
    for night in range(2):
        for s in ["My cat is called Pixel.", "I drive a red Volvo.", "My sister's name is Marguerite."][night:]:
            b.hear(s)
        b.sleep()
    b.save(); b.release()
    sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
    ad = torch.load(os.path.join(home, "cortex_adapters.pt"), map_location="cpu")
    h = hashlib.sha256()
    for k in sorted(ad["adapters"]): h.update(ad["adapters"][k].numpy().tobytes())
    out = {"adapters": h.hexdigest(), "episodes": sha(os.path.join(home, "episodes.json")) if os.path.exists(os.path.join(home, "episodes.json")) else None,
           "log": hashlib.sha256("\n".join(log).encode()).hexdigest(), "nlog": len(log),
           "rng": hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest(),
           "np": hashlib.sha256(np.random.get_state()[1].tobytes()).hexdigest(),
           "files": sorted(os.listdir(home))}
    print(json.dumps(out))
if __name__ == "__main__":
    torch.manual_seed(0); np.random.seed(0); random.seed(0)
    main(json.loads(sys.argv[1]) if len(sys.argv) > 1 else {})
