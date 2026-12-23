import sys, types, numpy as np, torch
sys.path.insert(0, '_scratch_bh'); sys.path.insert(0, '_scratch_bh/plugins')
import test_bh as tb
import hctx
cfg = eval(sys.argv[1]) if len(sys.argv) > 1 else {}
B = cfg.pop("rows", 4); nw = cfg.pop("nw", 2500); tb.NOISE = cfg.pop("noise", 200); tb.GAP = cfg.pop("gap", 5)
torch.manual_seed(0)
NK = cfg.pop("keys", 64); keys = list(range(300, 300 + NK)); vals = list(range(400, 408))
kw = dict(size="tiny", L=4, H=2, d=48, N_exp=128, k=8, qd=32, m=4, M=512, l_w=1, l_r=2, B=B, lr=3e-3, warmup=20); kw.update(cfg)
OI = kw.pop('or_init', 0.0); EV = kw.pop('every', 500)
h = tb.build(kw, seed=3)
if OI: torch.nn.init.normal_(h.model.Or.weight, 0, OI)
rng = np.random.default_rng(0); pending = {}
def toy_eval(l):
    f = l.fork(copy_store=False); f.new_life(4); r = np.random.default_rng(1); pend = {}; hit = tot = 0; nul = []; hh = []
    for w in range(60):
        x, q = tb.toy_batch(r, 4, w, pend, keys, vals)
        slots = [hctx.slot_of(w - tb.GAP, c, f.store.cap) for (_, c, _) in q] if q else None
        lp = f.observe(x, [[a, b] for a, b, _ in q], tell_slot=slots)
        if w >= 7 and q:
            for j, (a, b, vv) in enumerate(q):
                hit += int(lp[j][torch.as_tensor(vals)].argmax()) == vv; tot += 1
            nul.append(float(f.last_diag["w_null"].mean())); hh.append(float(f.last_diag["w_hit"].float().mean()))
    return hit / max(tot, 1), np.mean(nul), np.mean(hh)
for w in range(nw):
    x, _ = tb.toy_batch(rng, B, w, pending, keys, vals)
    h.step(x)
    if (w + 1) % EV == 0:
        print(w + 1, "acc %.2f null %.2f hit@m %.2f" % toy_eval(h), h.stats(), flush=True)
