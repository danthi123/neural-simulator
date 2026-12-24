"""GPU profile of one brain life slice on the 3090: 1 session day (day 1) + its night + 10 probe questions (intact arm), 1.5B.
No brain code is modified: wrappers/monkeypatches live in this process only. QUEUE (end of queue, memcap 16):
  bash /home/dant123/Projects/sim/tools/gpu_queue.sh add 'cd /home/dant123/Projects/sim/_scratch/wt-mixday && bash tools/memcap.sh 16 -- /home/dant123/Projects/sim/.venv/bin/python -u _scratch_speed/profile_life.py > _scratch_speed/profile_life.out 2>&1'
Profiler: a full night (480 steps x ~2e5 kernels) is far too many events, so torch.profiler uses a schedule (wait 40, warmup 3, active 3
steps) advanced by a patched torch.optim.Adam.step (one call per sleep step); probes: profiled on questions 3..5 via a patched
Brain.hear; day turns: profiled on turns 2..4. Per-step / per-question wall times are recorded for ALL steps (profiled ones flagged).
nvidia-smi sampled every 1 s with a phase label; host RSS sampled every 0.5 s; output: _scratch_speed/profile_life.json"""
import sys, os, time, json, threading, subprocess, shutil, statistics, resource
sys.path.insert(0, os.getcwd())
import torch
from torch.profiler import profile, ProfilerActivity, schedule
from brain import clock
from brain.brain import Brain
from brain.eval import life, life_long as LL, life_weekly as LW

SEED, NQ = 42, 10
OUT = "_scratch_speed"
HOME = os.path.join(OUT, "home")
PHASE = {"p": "load"}
T0 = time.time()

# ---- samplers
smi_rows, rss_rows = [], []
def smi_loop():
    p = subprocess.Popen(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,power.draw", "--format=csv,noheader,nounits", "-l", "1"],
                         stdout=subprocess.PIPE, text=True)
    for line in p.stdout:
        try:
            u, m, w = [float(x) for x in line.split(",")]
        except ValueError:
            continue
        smi_rows.append((time.time() - T0, PHASE["p"], u, m, w))
def rss_loop():
    while True:
        for l in open("/proc/self/status"):
            if l.startswith("VmRSS"):
                rss_rows.append((time.time() - T0, PHASE["p"], int(l.split()[1]) / 1048576)); break
        time.sleep(0.5)
for f in (smi_loop, rss_loop):
    threading.Thread(target=f, daemon=True).start()

def set_phase(p):
    PHASE["p"] = p
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()

# ---- profiler plumbing
def mkprof(wait, warm, active):
    return profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=False,
                   schedule=schedule(wait=wait, warmup=warm, active=active, repeat=1))
def top(prof, n=25):
    ev = prof.key_averages()
    key = lambda e: getattr(e, "self_device_time_total", None) or getattr(e, "self_cuda_time_total", 0)
    rows = [e for e in ev if key(e) > 0]
    rows.sort(key=key, reverse=True)
    tot = sum(key(e) for e in rows) or 1
    return [{"name": e.key[:90], "count": e.count, "device_us_total": key(e), "share": round(key(e) / tot, 4),
             "avg_us": round(key(e) / max(e.count, 1), 2)} for e in rows[:n]], tot
def top_cpu_ops(prof, n=12):
    ev = [e for e in prof.key_averages() if e.device_type.name == "CPU" and e.self_cpu_time_total > 0]
    ev.sort(key=lambda e: e.self_cpu_time_total, reverse=True)
    return [{"name": e.key[:70], "count": e.count, "self_cpu_us": e.self_cpu_time_total} for e in ev[:n]]

res = {"phases": {}, "phase_marks": {}}
night_prof = {"o": None}; night_steps = []; probe_q = []; day_t = []
hear_ctx = {"mode": None, "prof": None, "n": 0}

orig_adam = torch.optim.Adam.step
def adam_step(self, *a, **k):
    r = orig_adam(self, *a, **k)
    if PHASE["p"] == "night":
        torch.cuda.synchronize()          # sync so per-step times are real (costs <2%: the loop syncs on float() anyway)
        night_steps.append((time.time(), len(night_steps)))
        night_prof["o"].step()
    return r
torch.optim.Adam.step = adam_step

orig_hear = Brain.hear
def hear(self, text, *a, **k):
    m = hear_ctx["mode"]
    if m is None:
        return orig_hear(self, text, *a, **k)
    t = time.time()
    r = orig_hear(self, text, *a, **k)
    torch.cuda.synchronize()
    (probe_q if m == "probe" else day_t).append(time.time() - t)
    hear_ctx["prof"].step()
    return r
Brain.hear = hear

# ---- setup
t = time.time()
from brain.cortex import Cortex, resolve_model
cortex = Cortex(model_path=resolve_model("1.5b"), device="cuda", cuda_precision="fp16")
res["model_load_s"] = round(time.time() - t, 1)
L = LL.load_life("_scratch_data/lives/pilot1.json")
sched = LL.schedule(L, 1); day = sched[0]; assert day["day"] == 1
ledger = LL.ledger_for_sleep(L)
brain_kw = {"sleep_seed": SEED}
shutil.rmtree(HOME, ignore_errors=True); os.makedirs(HOME)
trunk, work = os.path.join(HOME, "trunk"), os.path.join(HOME, "probes")
sim = life.SimClock(); clock.set(sim.now)
set_phase("idle"); PHASE["p"] = "post_load"

# ---- DAY (profiled on turns 2..4 of 8)
set_phase("day")
life._reseed(SEED, 1)
sim.to(life.day_start(1))
t0 = time.time()
b = Brain(trunk, cortex=cortex, sleep_log=lambda s: None, **brain_kw)
res["brain_init_s"] = round(time.time() - t0, 2)
dprof = mkprof(2, 1, 3); hear_ctx.update(mode="day", prof=dprof)
td = time.time()
with dprof:
    for tn in day["turns"]:
        b.hear(tn["text"])
hear_ctx["mode"] = None
b.save()
res["phases"]["day"] = {"seconds": round(time.time() - td, 2), "turns": len(day["turns"]), "turn_s": [round(x, 2) for x in day_t]}
kd, tot = top(dprof); res["day_top_kernels"] = kd; res["day_top_cpu_ops"] = top_cpu_ops(dprof)
res["day_peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)

# ---- NIGHT
sim.to(life.day_start(1) + life.STEP_HOURS * 3600)
npend = len(b.pending())
set_phase("night")
night_prof["o"] = nprof = mkprof(40, 3, 3)
tn0 = time.time()
with nprof:
    b.close()
torch.cuda.synchronize()
night_s = time.time() - tn0
PHASE["p"] = "post_night"
res["phases"]["night"] = {"seconds": round(night_s, 1), "pending": npend, "adam_steps_seen": len(night_steps)}
ts = [night_steps[i][0] - night_steps[i - 1][0] for i in range(1, len(night_steps))]
if ts:
    res["night_step_s"] = {"median": round(statistics.median(ts), 4), "mean": round(sum(ts) / len(ts), 4), "max": round(max(ts), 3),
                           "first10": [round(x, 3) for x in ts[:10]], "profiled_window": [round(x, 3) for x in ts[43:46]],
                           "n": len(ts), "note": "steps 41-46 are inside the profiler window (wait 40, warmup 3, active 3)"}
res["night_peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
res["night_peak_reserved_gb"] = round(torch.cuda.max_memory_reserved() / 2**30, 2)
kn, tot = top(nprof, 30); res["night_top_kernels"] = kn; res["night_kernel_device_us_in_window"] = tot
res["night_top_cpu_ops"] = top_cpu_ops(nprof, 15)
try:
    ev = [e for e in nprof.key_averages() if e.key == "cudaLaunchKernel"]
    res["night_cudaLaunchKernel"] = [{"count": e.count, "cpu_us_total": e.cpu_time_total} for e in ev]
except Exception as ex:
    res["night_cudaLaunchKernel"] = str(ex)
res["night_n_kernel_events_in_window"] = sum(e.count for e in nprof.key_averages() if (getattr(e, "self_device_time_total", 0) or 0) > 0)
del b; LW.free_gpu()

# ---- PROBES (intact arm, 10 questions; profiled on questions 3..5)
qs = LL.questions(L, 1, SEED, NQ)
seen = {q["qid"] for q in qs}
for p in L["ledger"]["probes"]:
    if "checkpoints" in p["placement"] and p["id"] not in seen and not p.get("same_session") and p["earliest_day"] <= 1 \
            and (p.get("latest_day") is None or 1 <= p["latest_day"]):
        qs.append(LL.build_q(L, p, 1, 1))
qs = qs[:NQ]
ctx = LL.probe_ctx(L, qs, 1)
set_phase("probes")
pprof = mkprof(3, 1, 3); hear_ctx.update(mode="probe", prof=pprof)
tp0 = time.time()
with pprof:
    v = LW.probe_arm(trunk, cortex, "intact", qs, ctx, LL._CpSim(sim, 1), SEED, brain_kw, work)
hear_ctx["mode"] = None
PHASE["p"] = "done"
res["phases"]["probes"] = {"seconds": round(time.time() - tp0, 1), "arm_seconds_reported": v["seconds"], "questions": len(qs),
                           "question_s": [round(x, 2) for x in probe_q], "per_question_mean_s": round(sum(probe_q) / max(len(probe_q), 1), 2),
                           "n_read": sum(1 for r in v["rows"] if r.get("read")) if v["rows"] else None}
kp, tot = top(pprof, 30); res["probe_top_kernels"] = kp; res["probe_top_cpu_ops"] = top_cpu_ops(pprof, 15)
res["probe_peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
res["probe_n_kernel_events_in_window"] = sum(e.count for e in pprof.key_averages() if (getattr(e, "self_device_time_total", 0) or 0) > 0)

# ---- samplers summary
def summ(rows, idx):
    out = {}
    for ph in sorted({r[1] for r in rows}):
        xs = [r[idx] for r in rows if r[1] == ph]
        out[ph] = {"n": len(xs), "mean": round(sum(xs) / len(xs), 1), "max": round(max(xs), 1), "min": round(min(xs), 1)}
    return out
res["smi_util_pct"], res["smi_mem_mib"], res["smi_power_w"] = summ(smi_rows, 2), summ(smi_rows, 3), summ(smi_rows, 4)
res["rss_gb_by_phase"] = summ(rss_rows, 2)
res["rss_peak_gb_sampled"] = round(max(r[2] for r in rss_rows), 2)
for l in open("/proc/self/status"):
    if l.startswith("VmHWM"):
        res["rss_peak_gb_VmHWM"] = round(int(l.split()[1]) / 1048576, 2)
res["rss_peak_gb_ru_maxrss"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1048576, 2)
res["smi_series"] = [[round(a, 1), p, u, m, w] for a, p, u, m, w in smi_rows]
res["rss_series"] = [[round(a, 1), p, round(r, 2)] for a, p, r in rss_rows[::4]]
res["total_s"] = round(time.time() - T0, 1)
json.dump(res, open(os.path.join(OUT, "profile_life.json"), "w"), indent=1)
print(json.dumps({k: v for k, v in res.items() if not k.endswith("series")}, indent=1))
