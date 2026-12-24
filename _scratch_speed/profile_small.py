"""Read-only profiler for the small-model harness (tfm_small). Imports the tree's plugin, edits nothing.
Measures: (1) bf16 matmul roofline, (2) tfm_small train ms/step and achieved TFLOP/s, (3) top CUDA kernels,
(4) eval_mat s per 1M tokens vs a sync-free variant (bit-compare), (5) torch.compile step time.
Run ONLY via the GPU queue (tools/memcap.sh 8 -- python _scratch_speed/profile_small.py). ~3 min on an idle 3090."""
import json, sys, time, os, argparse
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import torch, torch.nn.functional as F, importlib.util


def load(path):
    spec = importlib.util.spec_from_file_location("tfm_plugin", path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


def timeit(fn, n=30, warm=5):
    for _ in range(warm): fn()
    torch.cuda.synchronize(); t = time.time()
    for _ in range(n): fn()
    torch.cuda.synchronize(); return (time.time() - t) / n


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default=os.path.join(ROOT, "_scratch_speed", "profile_small.json"))
    ap.add_argument("--device", default="cuda"); ap.add_argument("--size", default="small"); a = ap.parse_args()
    dev = torch.device(a.device); res = {"gpu": torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu"}
    if dev.type == "cuda":
        for dt in (torch.bfloat16, torch.float16):
            x = torch.randn(8192, 8192, device=dev, dtype=dt)
            t = timeit(lambda: x @ x, 20); res["matmul_8192_%s_TFLOPs" % str(dt)[6:]] = 2 * 8192 ** 3 / t / 1e12
    tfm = load(os.path.join(ROOT, "_scratch_gs", "plugins", "tfm.py"))
    V, B, T = 16000, 64, 64
    lrn = tfm.TfmLearner(V, {"size": a.size, "lr": 1e-3}, 42, dev)
    g = torch.Generator(device="cpu").manual_seed(0)
    x = torch.randint(0, V, (B, T + 1), generator=g).to(dev)
    lrn.step(x); lrn.step(x)                                     # prefix now exists: steady-state shapes
    t = timeit(lambda: lrn.step(x), 40); res["step_ms"] = t * 1e3
    res["step_TFLOPs_at_1489.8GF"] = 1489.8e9 / t / 1e12
    res["train_s_per_Mtok"] = t * 244.14
    if dev.type == "cuda":
        from torch.profiler import profile, ProfilerActivity
        with profile(activities=[ProfilerActivity.CUDA, ProfilerActivity.CPU]) as p:
            for _ in range(10): lrn.step(x)
            torch.cuda.synchronize()
        rows = sorted(p.key_averages(), key=lambda r: -r.device_time_total)[:15]
        res["top_kernels_us_per_step"] = [(r.key[:70], round(r.device_time_total / 10, 1), r.count // 10) for r in rows]
        cpu = sum(r.self_cpu_time_total for r in p.key_averages()) / 10
        res["cpu_us_per_step"] = cpu
    # eval: current vs sync-free accumulation (same math; compare numerically)
    M = torch.randint(0, V, (B, 8192), generator=g).numpy()      # 0.5M tokens
    tc = time.time(); e1 = lrn.eval_mat(M, 16); torch.cuda.synchronize(); res["eval_s_per_Mtok_current"] = (time.time() - tc) / (B * 8192 / 1e6)

    @torch.no_grad()
    def eval_fast(self, M, skip):
        S = torch.as_tensor(M, device=self.dev); Bb, L = S.shape; C = self.P
        tot = torch.zeros((), device=self.dev, dtype=torch.float64); cnt = 0
        for t0 in range(0, L - 1, C):
            t1, p0 = min(t0 + C, L - 1), max(0, t0 - self.P)
            lg = self._logits(S[:, p0:t1], t0 - p0)
            nl = F.cross_entropy(lg.float().reshape(-1, self.V), S[:, t0 + 1:t1 + 1].reshape(-1), reduction="none").view(Bb, -1)
            a0 = max(0, skip - (t0 + 1))                        # kept columns are a suffix: a slice, no sync
            tot += nl[:, a0:].double().sum(); cnt += (nl.shape[1] - a0) * Bb
        return tot.item() / cnt
    tc = time.time(); e2 = eval_fast(lrn, M, 16); torch.cuda.synchronize(); res["eval_s_per_Mtok_syncfree"] = (time.time() - tc) / (B * 8192 / 1e6)
    res["eval_current"], res["eval_syncfree"], res["eval_absdiff"] = e1, e2, abs(e1 - e2)
    # compile (train step only), NUMERIC class
    try:
        lrn2 = tfm.TfmLearner(V, {"size": a.size, "lr": 1e-3}, 42, dev)
        lrn2.model = torch.compile(lrn2.model)
        t0 = time.time(); lrn2.step(x); lrn2.step(x); torch.cuda.synchronize(); res["compile_warm_s"] = time.time() - t0
        t = timeit(lambda: lrn2.step(x), 40); res["compiled_step_ms"] = t * 1e3
    except Exception as e:
        res["compile_error"] = repr(e)[:300]
    json.dump(res, open(a.out, "w"), indent=1); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
