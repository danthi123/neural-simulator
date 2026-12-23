#!/usr/bin/env python3
"""Logic for tools/growth_fullstream_mirror.sh: mirror every NEW growth-search candidate (_scratch_gs/g<N>/c<k>.py) onto
AWS as a full-stream seed-42 job (the g4c4_full_s42 recipe: --fork 1, no --max-tokens, no shift), via the existing
tools/aws_growth_batch.sh (budget gate, <=4 instances, dead-man, pull). No Claude in the loop. Writes
_scratch_gs/fill/<g>c<k>_full_s42.{json,json.log,json.partial,done} and reruns _scratch_gs/fullstream.py.

Eligible candidate: g<N> with N >= MIN_GEN, run_c<k>.sh exists, plugin c<k>.py exists, and EITHER its 16M result
g<N>c<k>.json exists OR its smoke ran clean (newest smokeB/c<k>*.done is rc=0, not older than the plugin file; the
smoke is the same plugin on the same kw). Skipped when anything full-stream already exists/was started (fill/<cand>_full_s42.*,
run_<cand>_full_s42.sh, or the mirror state), or when its own GPU smoke failed (g<N>c<k>.done rc=gpu_smoke_fail*).
"""
from __future__ import annotations
import argparse, glob, json, os, re, shlex, subprocess, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GS = os.path.join(ROOT, "_scratch_gs")
FILL = os.path.join(GS, "fill")
QD = os.path.join(ROOT, "research", "queue")
PY = os.environ.get("PYTHON", "/home/dant123/Projects/sim/.venv/bin/python")
LOG = os.environ.get("MIRROR_LOG", os.path.join(QD, "growth_mirror.log"))
STATE = os.environ.get("MIRROR_STATE", os.path.join(QD, "growth_mirror_state.json"))
STOP = os.environ.get("MIRROR_STOP", os.path.join(QD, "growth_mirror.STOP"))
BATCH_SH = os.path.join(ROOT, "tools", "aws_growth_batch.sh")
BUDGET_SH = os.path.join(ROOT, "tools", "aws_budget.sh")
TYPE = os.environ.get("AWS_GROWTH_TYPE", "g5.2xlarge")   # count tables (~>16 GB host RAM) do not fit a g5.xlarge (g5c4/c6 notes)
MIN_GEN = int(os.environ.get("MIRROR_MIN_GEN", "6"))       # g1-g5 were handled by hand; do not backfill them
DAILY_JOBS = int(os.environ.get("MIRROR_DAILY_JOBS", "24"))
GROUP_MAX = int(os.environ.get("MIRROR_GROUP_MAX", "6"))
GROUP_WAIT_S = int(os.environ.get("MIRROR_GROUP_WAIT_MIN", "15")) * 60
MAX_ATTEMPTS = 2
BATCH_TTL_S = 10 * 3600
SEED = 42


def log(msg):
    line = f"{time.strftime('%F %T')} {msg}"
    print(line, flush=True)
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def load_state():
    try:
        return json.load(open(STATE))
    except Exception:
        return {"cands": {}, "batches": {}, "day": "", "jobs_today": 0, "subnet_i": 0}


def save_state(st):
    tmp = STATE + ".tmp"
    json.dump(st, open(tmp, "w"), indent=1)
    os.replace(tmp, STATE)


def sh(cmd, env=None, timeout=3600):
    e = dict(os.environ, PYTHON=PY, **(env or {}))
    try:
        p = subprocess.run(cmd, cwd=ROOT, env=e, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired as ex:   # never let a hung launch/pull abort the cycle before its state is saved
        return 124, "TIMEOUT after %ss: %s" % (timeout, " ".join(map(str, cmd))[:120]) + "\n" + str(ex.stdout or "")[-500:]
    return p.returncode, (p.stdout or "") + (p.stderr or "")


def read(p):
    try:
        return open(p).read()
    except Exception:
        return ""


def rc_of(p):
    m = re.search(r"rc=(\S+)", read(p))
    return m.group(1) if m else None


def name_of(g, k):
    return f"g{g}c{k}"


def kw_from_run_script(path):
    """plugin-kw JSON of the 16M line of run_c<k>.sh (the last growth_yardstick line with --max-tokens 16000000)."""
    G = None
    lines = []
    for ln in read(path).splitlines():
        m = re.match(r"\s*G=(\S+)", ln)
        if m:
            G = m.group(1)
        if "growth_yardstick" in ln and "--max-tokens 16000000" in ln:
            lines.append(ln)
    if not lines:
        return None
    ln = lines[-1].replace("$G", G or "").replace("${G}", G or "")
    try:
        toks = shlex.split(ln)
        kw = toks[toks.index("--plugin-kw") + 1] if "--plugin-kw" in toks else "{}"
        return json.dumps(json.loads(kw), separators=(",", ":"))
    except Exception:
        return None


def smoke_ok(gd, k, plug):
    ds = glob.glob(os.path.join(gd, "smokeB", f"c{k}*.done"))
    if not ds:
        return False
    newest = max(ds, key=os.path.getmtime)
    return bool(re.search(r"\brc=0\b", read(newest))) and os.path.getmtime(newest) >= os.path.getmtime(plug) - 5


def handled(cand, st):
    if cand in st["cands"]:
        return True
    if glob.glob(os.path.join(FILL, f"{cand}_full_s{SEED}*")) or os.path.exists(os.path.join(FILL, f"run_{cand}_full_s{SEED}.sh")):
        return True
    return False


def discover(st):
    out = []
    for gd in sorted(glob.glob(os.path.join(GS, "g[0-9]*"))):
        m = re.fullmatch(r"g(\d+)", os.path.basename(gd))
        if not m or int(m.group(1)) < MIN_GEN:
            continue
        g = int(m.group(1))
        for plug in sorted(glob.glob(os.path.join(gd, "c[0-9].py"))):
            k = re.search(r"c(\d)\.py$", plug).group(1)
            cand = name_of(g, k)
            run = os.path.join(gd, f"run_c{k}.sh")
            if not os.path.exists(run) or handled(cand, st):
                continue
            d16 = rc_of(os.path.join(gd, f"{cand}.done"))
            if d16 and d16.startswith("gpu_smoke_fail"):
                continue
            if not (os.path.exists(os.path.join(gd, f"{cand}.json")) or smoke_ok(gd, k, plug)):
                continue
            kw = kw_from_run_script(run)
            if kw is None:
                continue
            out.append({"cand": cand, "plugin": plug, "kw": kw})
    return out


def job_line(c):
    out = os.path.join(FILL, f"{c['cand']}_full_s{SEED}.json")
    return (f"{out} {c['plugin']} net --arm plugin --plugin-kw {shlex.quote(c['kw'])} "
            f"--data _scratch_gy/data.npz --seed {SEED} --fork 1")


def free_slots():
    rc, o = sh(["aws", "ec2", "describe-instances", "--region", "us-east-1", "--filters",
                "Name=instance-state-name,Values=pending,running", "--output", "json"], timeout=120)
    if rc != 0:
        return None
    p = subprocess.run([PY, os.path.join(ROOT, "tools", "aws_cost_lib.py"), "project-ids"], input=o,
                       capture_output=True, text=True, cwd=ROOT)
    return 4 - len([x for x in p.stdout.splitlines() if x.strip()])


def subnets():
    rc, o = sh(["aws", "ec2", "describe-subnets", "--region", "us-east-1", "--filters", "Name=default-for-az,Values=true",
                "--query", "Subnets[].[AvailabilityZone,SubnetId]", "--output", "text"], timeout=60)
    s = [l.split()[1] for l in sorted(o.splitlines()) if len(l.split()) == 2] if rc == 0 else []
    bad = os.environ.get("AWS_BRAIN_SUBNET", "subnet-0928cbecfe33fcbc1")   # us-east-1d: known capacity trouble, tried last
    return [x for x in s if x != bad] + ([bad] if bad else [])


def run_fullstream():
    p = subprocess.run([PY, "fullstream.py"], cwd=GS, capture_output=True, text=True, timeout=300)
    log(f"fullstream.py rc={p.returncode}" + ("" if p.returncode == 0 else " " + (p.stderr or "")[-300:]))


def poll_batches(st, dry):
    changed = False
    for bn, b in list(st["batches"].items()):
        if b.get("closed"):
            continue
        rc, o = sh(["bash", BATCH_SH, "pull", bn], timeout=1800)
        log(f"pull {bn} rc={rc}: " + " | ".join(l.strip() for l in o.splitlines()[-3:])[:300])
        left = []
        for cand in b["jobs"]:
            dp = os.path.join(FILL, f"{cand}_full_s{SEED}.done")
            r = rc_of(dp) if os.path.exists(dp) else None
            ent = st["cands"][cand]
            if r is None:
                left.append(cand)
            elif r == "0":
                ent["status"] = "done"; changed = True; log(f"DONE {cand} -> {os.path.relpath(dp[:-5] + '.json', ROOT)}")
            elif r == "aws_lost" and ent["attempts"] < MAX_ATTEMPTS:
                os.replace(dp, dp + f".lost{ent['attempts']}")
                ent["status"] = "retry"; st["subnet_i"] += 1; changed = True; log(f"LOST {cand} (attempt {ent['attempts']}); requeued, next subnet")
            else:
                ent["status"] = f"failed rc={r}"; changed = True; log(f"FAILED {cand} rc={r} (kept partial/log in fill/)")
        age = time.time() - b["t"]
        if not left or age > BATCH_TTL_S:
            for cand in left:
                st["cands"][cand]["status"] = "abandoned"; log(f"ABANDON {cand}: batch {bn} older than {BATCH_TTL_S//3600}h")
            b["closed"] = True; changed = True
            if age > BATCH_TTL_S:
                sh(["bash", BATCH_SH, "terminate", bn], timeout=600)
    if changed:
        run_fullstream()
    return changed


def try_launch(st, dry):
    now = time.time()
    day = time.strftime("%F")
    if st.get("day") != day:
        st["day"], st["jobs_today"] = day, 0
    pend = [c for c in discover(st)]
    retry = [c for c, e in st["cands"].items() if e.get("status") == "retry"]
    for c in pend:
        st["cands"].setdefault(c["cand"], {"cand": c["cand"], "status": "pending", "first_seen": now, "attempts": 0, "plugin": c["plugin"], "kw": c["kw"]})
    queue = [c for c, e in st["cands"].items() if e["status"] in ("pending", "retry")]
    if not queue:
        return
    queue.sort(key=lambda c: st["cands"][c]["first_seen"])
    oldest = min(st["cands"][c]["first_seen"] for c in queue)
    if retry:
        oldest = min(oldest, now - GROUP_WAIT_S)   # a retry need not wait for a group
    if not dry and len(queue) < GROUP_MAX and now - oldest < GROUP_WAIT_S:
        log(f"waiting to group: {len(queue)} pending ({', '.join(queue)}), launch in {int((GROUP_WAIT_S-(now-oldest))/60)} min or at {GROUP_MAX}")
        return
    room = DAILY_JOBS - st["jobs_today"]
    if room <= 0:
        log(f"daily job cap {DAILY_JOBS} reached; {len(queue)} pending held until tomorrow"); return
    take = queue[:min(GROUP_MAX, room)]
    if not dry:
        rc, o = sh(["bash", BUDGET_SH, "check", TYPE], timeout=300)
        if rc != 0:
            log("aws_budget.sh check refused: " + o.strip().splitlines()[-1][:200] if o.strip() else "aws_budget.sh refused"); return
        fs = free_slots()
        if fs is None or fs < 1:
            log(f"no free instance slots (free={fs}); holding {len(take)} jobs"); return
        take = take[:2 * fs]   # K = ceil(N/2) instances: never squeeze many serial jobs onto fewer instances
    bn = "mirror-" + time.strftime("%Y%m%d-%H%M%S")
    jf = os.path.join(QD, f"{bn}.jobs.txt")
    open(jf, "w").write("\n".join(job_line(st["cands"][c]) for c in take) + "\n")
    if dry:
        rc, o = sh(["bash", BATCH_SH, "plan", jf], env={"AWS_GROWTH_TYPE": TYPE}, timeout=300)
        log(f"DRY-RUN would launch {len(take)} job(s) as {bn} on {TYPE}: {', '.join(take)}  (plan rc={rc})")
        print(o[-2500:])
        os.remove(jf)
        return
    sn = subnets()
    env = {"AWS_GROWTH_TYPE": TYPE}
    if sn:
        env["AWS_BRAIN_SUBNET"] = sn[st["subnet_i"] % len(sn)]
    for c in take:
        e = st["cands"][c]; e["attempts"] += 1
        if e.get("status") == "retry":
            e["status"] = "pending"
    log(f"LAUNCH {bn}: {len(take)} job(s) on {TYPE}: {', '.join(take)} (subnet {env.get('AWS_BRAIN_SUBNET')}, jobs today {st['jobs_today']}+{len(take)}/{DAILY_JOBS})")
    rc, o = sh(["bash", BATCH_SH, "launch", jf, bn], env=env, timeout=3600)
    log(f"launch rc={rc}: " + " | ".join(l.strip() for l in o.splitlines()[-6:])[:600])
    if "launch failed" in o:
        st["subnet_i"] += 1
    if rc != 0 and "refused" in o and "launch failed" not in o and not os.path.exists(os.path.join(ROOT, "_scratch", "aws_growth", bn, "manifest.json")):
        for c in take:   # refused before anything started: give the attempts back, try next cycle
            st["cands"][c]["attempts"] -= 1
        log("launch refused before start; will retry next cycle")
        return
    if not os.path.exists(os.path.join(ROOT, "_scratch", "aws_growth", bn, "manifest.json")):
        for c in take:
            st["cands"][c]["attempts"] -= 1
        log("no manifest after launch; will retry next cycle"); return
    st["jobs_today"] += len(take)
    for c in take:
        st["cands"][c]["status"] = "running"
    st["batches"][bn] = {"jobs": take, "t": now}
    save_state(st)   # persist at once: a later exception in this cycle must not forget a live batch (it would be relaunched)


def cycle(dry):
    st = load_state()
    if os.path.exists(STOP):
        log(f"STOP file present ({STOP}); idle"); return False
    if not dry:
        poll_batches(st, dry)
    try_launch(st, dry)
    if not dry:
        save_state(st)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["once", "dry-run", "loop", "status"])
    ap.add_argument("--interval-min", type=float, default=10)
    a = ap.parse_args()
    if a.mode == "status":
        print(json.dumps(load_state(), indent=1)); return
    if a.mode == "dry-run":
        st = load_state(); print("eligible now:", [c["cand"] for c in discover(st)])
        cycle(True); return
    if a.mode == "once":
        cycle(False); return
    log(f"mirror loop start pid={os.getpid()} type={TYPE} min_gen={MIN_GEN} daily_jobs={DAILY_JOBS} group={GROUP_MAX}/{GROUP_WAIT_S//60}min")
    while True:
        try:
            cycle(False)
        except Exception as e:
            log(f"cycle error: {e!r}")
        time.sleep(a.interval_min * 60)


if __name__ == "__main__":
    main()
