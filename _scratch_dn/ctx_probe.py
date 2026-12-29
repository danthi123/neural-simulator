"""Engineering read of the night context's interim replies (not a bank dream, not a target): greedy vs sampled, on a COPY of a
lived home. usage: ctx_probe.py <home copy> <model> <reader or ''> greedy|sampled [n_tellings]"""
import sys
from brain.brain import Brain
from brain.cortex import Cortex, resolve_model
import brain.dream_nights as DN
home, model, reader, mode = sys.argv[1:5]
n = int(sys.argv[5]) if len(sys.argv) > 5 else 12
if mode == "sampled":
    DN.INTERIM_SAMPLER = dict(DN.TEACH_SAMPLER)
cx = Cortex(model_path=resolve_model(model), device="cpu")
b = Brain(home, cortex=cx, sleep_on_restart=False, sleep_seed=42, inquiry=None, dream_nights="rebuild",
          reader_path=reader or None)
p = b._plastic()
base = [s.float() for s in b.base]
b.meta["last_sleep"] = 0.0   # the first n non-permanent episodes count as new (probe only; nothing saved)
tells = DN.new_tellings(b)[:n]
ctx = DN.night_context(b, p, base, tells)
for k, v in ctx["exchange"].items():
    print(repr(v.split("\n\n")[-2][:150]))
print(mode, ctx["record"]["tokens"], ctx["record"]["n_neighbours_in"])
b.release()
