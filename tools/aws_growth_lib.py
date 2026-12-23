#!/usr/bin/env python3
"""Pure logic for tools/aws_growth_batch.sh: parse a growth-yardstick jobs file, split it over K instances, write the
per-instance tools/brain_batch_run.sh job lists + upload specs, and map pulled results back to the exact local --out
paths (json, .json.log, .json.partial, .done with rc=, plus a WHERE-RAN record). No AWS calls live here (the bash
wrapper makes them through tools/aws_brain_batch.sh), so tests/test_aws_growth_batch.py can drive all of it.

Jobs file, one job per line (# comments, blank lines skipped; shell quoting as in the fill scripts):
    <out_json_abs_path> <plugin_py_abs_path or -> <growth_yardstick args...>
e.g.
    /abs/_scratch_gs/fill/g4c4_full_s42.json /abs/_scratch_gs/g4/c4.py net --arm plugin --plugin-kw '{"rep": 1.0}' \
        --data _scratch_gy/data.npz --seed 42 --fork 1
Paths in args are relative to the local root (the worktree; the fill scripts cd there) or absolute under it. On the
instance the same relative tree sits under ~/brainv2/code (tools/brain_batch_run.sh's cwd), so relative paths and
plugin sibling imports (os.path.join(HERE, "..", "g3", "mixcore.py")) resolve unchanged.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
import shlex
import shutil
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
try:
    from aws_cost_lib import PRICES as _PRICES   # one price table for the whole repo
except Exception:   # pragma: no cover
    _PRICES = {"g5.xlarge": 1.006}

MODULE = "brain.experiments.growth_yardstick"
PATH_OPTS = ("--data", "--ts")
FULL_TOKENS_SPLIT = 32_000_000          # --max-tokens above this (or absent) = a full-stream job for the estimate
NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")
MAX_STAGE_BYTES = 50 * 1024 * 1024
DEADMAN_CAP_MIN = 720


class JobError(ValueError):
    pass


def _rel_under(root, p, what):
    """Map a local path to the relative path the instance uses (relative to root locally, to ~/brainv2/code there)."""
    ap = os.path.normpath(p if os.path.isabs(p) else os.path.join(root, p))
    rel = os.path.relpath(ap, root)
    if rel == "." or rel.startswith(".."):
        raise JobError("%s %s is not under the local root %s" % (what, p, root))
    return rel


def _opt(args, name):
    """Value of --name in an argv list (either '--name v' or '--name=v'), or None."""
    for i, a in enumerate(args):
        if a == name and i + 1 < len(args):
            return args[i + 1]
        if a.startswith(name + "="):
            return a[len(name) + 1:]
    return None


def _drop(args, names):
    out, i = [], 0
    while i < len(args):
        a = args[i]
        if a in names:
            i += 2; continue
        if any(a.startswith(n + "=") for n in names):
            i += 1; continue
        out.append(a); i += 1
    return out


def est_minutes(job, full_min, screen_min):
    mt = _opt(job["args"], "--max-tokens")
    return float(full_min) if (mt is None or float(mt) > FULL_TOKENS_SPLIT) else float(screen_min)


def parse_jobs(path, root, full_min=90, screen_min=30, allow_existing=False):
    root = os.path.abspath(root)
    jobs, seen = [], set()
    for ln, line in enumerate(open(path), 1):
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        try:
            tok = shlex.split(s)
        except ValueError as e:
            raise JobError("line %d: %s" % (ln, e))
        if len(tok) < 3:
            raise JobError("line %d: need '<out_json> <plugin.py or -> <growth_yardstick args...>'" % ln)
        out, plugin, args = tok[0], tok[1], tok[2:]
        if not os.path.isabs(out) or not out.endswith(".json"):
            raise JobError("line %d: out %s must be an absolute path ending in .json" % (ln, out))
        out = os.path.normpath(out)
        out_rel = _rel_under(root, out, "line %d: out" % ln)
        if out in seen:
            raise JobError("line %d: out %s appears twice" % (ln, out))
        seen.add(out)
        done = out[:-len(".json")] + ".done"
        if not allow_existing and (os.path.exists(out) or os.path.exists(done)):
            raise JobError("line %d: %s or its .done already exists locally (AWS_GROWTH_OVERWRITE=1 to allow)" % (ln, out))
        if args[0].startswith("-"):
            args = ["net"] + args
        cmd, args = args[0], args[1:]
        if cmd not in ("net", "kn"):
            raise JobError("line %d: growth_yardstick command must be net or kn, got %s" % (ln, cmd))
        for bad in ("--out", "--plugin"):
            if _opt(args, bad) is not None or bad in args:
                raise JobError("line %d: %s belongs in the job columns, not in the args" % (ln, bad))
        plugin_rel = None
        if plugin != "-":
            if not os.path.isabs(plugin) or not plugin.endswith(".py") or not os.path.isfile(plugin):
                raise JobError("line %d: plugin %s must be an existing absolute .py path (or -)" % (ln, plugin))
            plugin_rel = _rel_under(root, plugin, "line %d: plugin" % ln)
            if _opt(args, "--arm") is None:
                args = ["--arm", "plugin"] + args
        new, i = [], 0
        while i < len(args):
            a = args[i]
            key, val, eq = a, None, False
            if "=" in a and a.startswith("--"):
                key, val = a.split("=", 1); eq = True
            elif a.startswith("--") and i + 1 < len(args):
                val = args[i + 1]
            if key in PATH_OPTS and val is not None:
                rel = _rel_under(root, val, "line %d: %s" % (ln, key))
                if not os.path.isfile(os.path.join(root, rel)):
                    raise JobError("line %d: %s %s does not exist" % (ln, key, val))
                new += [key, rel]; i += 1 if eq else 2; continue
            if key == "--plugin-kw" and val is not None:
                try:
                    kw = json.loads(val)
                except ValueError as e:
                    raise JobError("line %d: --plugin-kw is not JSON: %s" % (ln, e))
                new += [key, json.dumps(kw, separators=(",", ":"))]; i += 1 if eq else 2; continue
            new.append(a); i += 1
        args = new
        if plugin_rel:
            args = args + ["--plugin", plugin_rel]
        data = _opt(args, "--data")
        if data is None:
            raise JobError("line %d: --data is required" % ln)
        shift = int(float(_opt(args, "--shift-tokens") or 0))
        ts = _opt(args, "--ts")
        if shift and ts is None:
            ts = os.path.join(os.path.dirname(data), "ts.npz")   # growth_yardstick's own default: next to --data
            if not os.path.isfile(os.path.join(root, ts)):
                raise JobError("line %d: --shift-tokens needs %s" % (ln, ts))
        # tools/brain_batch_run.sh expands the args UNQUOTED: word splitting and globbing, nothing else.
        for a in args:
            if re.search(r"\s", a) or "*" in a or "?" in a:
                raise JobError("line %d: arg %r has whitespace or a glob character (the node runner splits args "
                               "on whitespace)" % (ln, a))
        idx = len(jobs)
        stem = NAME_RE.sub("_", os.path.basename(out)[:-len(".json")])[:60]
        job = {"idx": idx, "name": "j%03d_%s" % (idx, stem), "out": out, "out_rel": out_rel, "done": done,
               "plugin": None if plugin == "-" else os.path.normpath(plugin), "plugin_rel": plugin_rel,
               "cmd": cmd, "args": args, "data_rel": data, "ts_rel": ts if shift else None, "line": ln}
        job["est_min"] = est_minutes(job, full_min, screen_min)
        jobs.append(job)
    if not jobs:
        raise JobError("no jobs in %s" % path)
    return jobs


def default_k(n, max_instances=4):
    return max(1, min(max_instances, math.ceil(n / 2)))


def split(jobs, k):
    """Longest-processing-time greedy over the estimates (deterministic); each instance runs its share in input order."""
    k = max(1, min(k, len(jobs)))
    load, share = [0.0] * k, [[] for _ in range(k)]
    for j in sorted(jobs, key=lambda j: (-j["est_min"], j["idx"])):
        b = min(range(k), key=lambda b: (load[b], b))
        share[b].append(j["idx"]); load[b] += j["est_min"]
    return [sorted(s) for s in share], load


def job_line(job, preflight=False, k=0):
    args = list(job["args"])
    name = job["name"]
    if preflight:
        shift = int(float(_opt(args, "--shift-tokens") or 0))
        args = _drop(args, ("--max-tokens", "--shift-tokens")) + ["--max-tokens", "100000"]
        if shift:
            args += ["--shift-tokens", "50000"]
        name = "k%d_preflight" % k
    return " ".join([name, MODULE, job["cmd"]] + args)


def stage_files(jobs, root, stage):
    """Copy every *.py under each plugin's top-level directory (plugins import siblings: ../g3/mixcore.py,
    ../plugins/tfm.py) into stage/, mirroring the relative layout. Returns the list of staged relative paths."""
    tops, staged, total = set(), [], 0
    for j in jobs:
        if j["plugin_rel"]:
            parts = j["plugin_rel"].split(os.sep)
            tops.add(parts[0] if len(parts) > 1 else j["plugin_rel"])
    for top in sorted(tops):
        src = os.path.join(root, top)
        files = [src] if os.path.isfile(src) else [
            p for p in glob.glob(os.path.join(src, "**", "*.py"), recursive=True) if "__pycache__" not in p]
        for p in sorted(files):
            rel = os.path.relpath(p, root)
            dst = os.path.join(stage, rel)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy2(p, dst)
            total += os.path.getsize(p); staged.append(rel)
            if total > MAX_STAGE_BYTES:
                raise JobError("plugin directories hold > %d MB of .py; ship a narrower tree" % (MAX_STAGE_BYTES >> 20))
    return staged


def plan(jobs_file, root, bdir, batch, k=None, max_instances=4, itype="g5.xlarge", full_min=90, screen_min=30,
         preflight=True, max_min=None, grace_min=20, spend_today=0.0, cap=50.0, state_dir=None,
         allow_existing=False, git_head="", ami="", region="us-east-1"):
    jobs = parse_jobs(jobs_file, root, full_min, screen_min, allow_existing)
    if max_instances < 1:
        raise JobError("no instance slots free (max_instances < 1)")
    k = min(int(k) if k else default_k(len(jobs), max_instances), max_instances, len(jobs))
    shares, loads = split(jobs, k)
    os.makedirs(bdir, exist_ok=True)
    stage = os.path.join(bdir, "stage")
    shutil.rmtree(stage, ignore_errors=True)
    os.makedirs(stage)
    staged = stage_files(jobs, root, stage)
    price = _PRICES.get(itype, max(_PRICES.values()))
    insts, worst = [], 0.0
    for b, share in enumerate(shares):
        mine = [jobs[i] for i in share]
        lines = ([job_line(mine[0], preflight=True, k=b)] if preflight else []) + [job_line(j) for j in mine]
        jf = os.path.join(bdir, "jobs_k%d.txt" % b)
        with open(jf, "w") as f:
            f.write("# aws_growth_batch %s instance k%d: %d job(s), est %.0f min\n" % (batch, b, len(mine), loads[b]))
            f.write("\n".join(lines) + "\n")
        mm = int(max_min) if max_min else min(DEADMAN_CAP_MIN, math.ceil(20 + (5 if preflight else 0) + 1.25 * loads[b]))
        worst += (mm + grace_min) / 60.0 * price
        up = ["%s/=>code/" % stage]
        for rel in sorted({r for j in mine for r in (j["data_rel"], j["ts_rel"]) if r}):
            for p in (rel, rel + ".json"):
                if os.path.isfile(os.path.join(root, p)):
                    up.append("%s=>code/%s" % (os.path.join(root, p), p))
        for u in up:
            if ";" in u or u.count("=>") != 1:
                raise JobError("upload path %r has ';' or '=>' (AWS_BRAIN_UPLOAD separators)" % u)
        insts.append({"k": b, "jobs": share, "jobs_file": jf, "est_min": loads[b], "max_min": mm,
                      "upload": ";".join(up),
                      "state_file": os.path.join(state_dir or bdir, ".aws_brain_growth-%s-k%d" % (batch, b)),
                      "brain_batch": None, "instance": None, "ami": None})
    if spend_today + worst > cap:
        raise JobError("worst case (every dead-man fires) $%.2f + spend today $%.2f > cap $%.2f; lower "
                       "AWS_GROWTH_MAX_MIN / the job estimates, or split the batch" % (worst, spend_today, cap))
    man = {"batch": batch, "root": os.path.abspath(root), "created": time.strftime("%F %T %Z"), "type": itype,
           "region": region, "ami": ami, "git_head": git_head, "price_per_h": price, "grace_min": grace_min,
           "preflight": preflight, "worst_case_usd": round(worst, 2), "staged": staged, "jobs": jobs,
           "instances": insts}
    save(bdir, man)
    return man


def save(bdir, man):
    p = os.path.join(bdir, "manifest.json")
    json.dump(man, open(p + ".tmp", "w"), indent=1)
    os.replace(p + ".tmp", p)


def load(bdir):
    return json.load(open(os.path.join(bdir, "manifest.json")))


def _kv(path):
    d = {}
    for line in open(path):
        if "=" in line and not line.startswith("#"):
            k, v = line.rstrip("\n").split("=", 1); d[k] = v
    return d


def state_info(inst):
    """(live, kv) for an instance: its aws_brain_batch.sh state file, or the .done-<ts> copy left by terminate."""
    sf = inst["state_file"]
    if os.path.isfile(sf):
        return True, _kv(sf)
    old = sorted(glob.glob(sf + ".done-*"))
    return False, (_kv(old[-1]) if old else {})


def record(bdir):
    """Copy instance id / brain batch id / ami from the state files into the manifest (after launch, idempotent)."""
    man = load(bdir)
    for inst in man["instances"]:
        live, kv = state_info(inst)
        for a, b in (("instance", "instance"), ("brain_batch", "batch"), ("ami", "ami")):
            if kv.get(b) and not inst.get(a):
                inst[a] = kv[b]
    save(bdir, man)
    return man


ENDRE = re.compile(r"end (\S+) rc (\S+)")


def ended(run_log):
    rc = {}
    if os.path.isfile(run_log):
        for line in open(run_log):
            m = ENDRE.search(line)
            if m:
                rc[m.group(1)] = m.group(2)
    return rc


def _copy_atomic(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copy2(src, dst + ".aws_tmp")
    os.replace(dst + ".aws_tmp", dst)


def collect(bdir, results_root, now=None):
    """Map pulled results to the local --out paths. Idempotent: a job in pulled.json is never touched again; a
    local .done that this batch did not write is never overwritten. A job whose instance is gone (terminated) with
    no 'end' line gets rc=aws_lost so watchers of the .done do not wait forever."""
    man = record(bdir)
    led_p = os.path.join(bdir, "pulled.json")
    led = json.load(open(led_p)) if os.path.isfile(led_p) else {}
    out = {"new": [], "lost": [], "skipped_foreign": [], "pending": []}
    for inst in man["instances"]:
        live, _ = state_info(inst)
        bb = inst.get("brain_batch")
        rdir = os.path.join(results_root, bb) if bb else None
        rcs = ended(os.path.join(rdir, "run.log")) if rdir else {}
        for i in inst["jobs"]:
            j = man["jobs"][i]
            if j["name"] in led:
                continue
            rc = rcs.get(j["name"])
            if rc is None and (live or not bb):
                out["pending"].append(j["name"]); continue          # still running/stopped, or never launched
            if os.path.exists(j["done"]):
                out["skipped_foreign"].append(j["done"]); led[j["name"]] = {"skipped_foreign": True}; continue
            where = {"aws": True, "instance_id": inst.get("instance"), "instance_type": man["type"],
                     "ami": inst.get("ami") or man.get("ami"), "region": man["region"], "brain_batch": bb,
                     "growth_batch": man["batch"], "instance_k": inst["k"], "code_commit": man.get("git_head"),
                     "pulled_at": now or time.strftime("%F %T %Z")}
            if rc is None:
                rc = "aws_lost"; out["lost"].append(j["name"])
            else:
                src = os.path.join(rdir, j["name"])
                if os.path.isfile(src + ".json"):
                    d = json.load(open(src + ".json"))
                    tgt = d["meta"] if isinstance(d.get("meta"), dict) else d
                    where["remote_host"] = tgt.get("host")
                    tgt["where_ran"] = where
                    os.makedirs(os.path.dirname(j["out"]), exist_ok=True)
                    json.dump(d, open(j["out"] + ".aws_tmp", "w"), indent=1)
                    os.replace(j["out"] + ".aws_tmp", j["out"])
                if os.path.isfile(src + ".json.partial"):
                    _copy_atomic(src + ".json.partial", j["out"] + ".partial")
                out["new"].append(j["name"])
            if rdir and os.path.isfile(os.path.join(rdir, j["name"] + ".log")):
                _copy_atomic(os.path.join(rdir, j["name"] + ".log"), j["out"] + ".log")
            with open(j["out"] + ".log", "a") as f:
                f.write("# WHERE-RAN %s\n" % json.dumps(where, sort_keys=True))
            with open(j["done"] + ".aws_tmp", "w") as f:
                f.write("rc=%s\n" % rc)
            os.replace(j["done"] + ".aws_tmp", j["done"])           # .done last: watchers key on it
            led[j["name"]] = {"rc": rc, "out": j["out"], "instance": inst.get("instance")}
    json.dump(led, open(led_p + ".tmp", "w"), indent=1)
    os.replace(led_p + ".tmp", led_p)
    out["complete"] = len(led) == len(man["jobs"])
    out["live"] = sum(state_info(inst)[0] for inst in man["instances"])
    out["pulled"] = len(led)
    out["total"] = len(man["jobs"])
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("jobs"); p.add_argument("--root", required=True); p.add_argument("--bdir", required=True)
    p.add_argument("--batch", required=True); p.add_argument("--k", type=int); p.add_argument("--max-instances", type=int, default=4)
    p.add_argument("--type", default="g5.xlarge"); p.add_argument("--full-min", type=float, default=90)
    p.add_argument("--screen-min", type=float, default=30); p.add_argument("--preflight", type=int, default=1)
    p.add_argument("--max-min", type=int); p.add_argument("--grace-min", type=int, default=20)
    p.add_argument("--spend-today", type=float, default=0.0); p.add_argument("--cap", type=float, default=50.0)
    p.add_argument("--state-dir"); p.add_argument("--allow-existing", type=int, default=0)
    p.add_argument("--git-head", default=""); p.add_argument("--ami", default=""); p.add_argument("--region", default="us-east-1")
    for name in ("record", "instances", "summary"):
        q = sub.add_parser(name); q.add_argument("--bdir", required=True)
    q = sub.add_parser("collect"); q.add_argument("--bdir", required=True); q.add_argument("--results-root", required=True)
    a = ap.parse_args(argv)
    try:
        if a.cmd == "plan":
            man = plan(a.jobs, a.root, a.bdir, a.batch, a.k, a.max_instances, a.type, a.full_min, a.screen_min,
                       bool(a.preflight), a.max_min, a.grace_min, a.spend_today, a.cap, a.state_dir,
                       bool(a.allow_existing), a.git_head, a.ami, a.region)
            for inst in man["instances"]:
                print("k%d: %d job(s), est %.0f min, dead-man %d min" % (inst["k"], len(inst["jobs"]), inst["est_min"], inst["max_min"]))
            print("worst case (every dead-man fires): $%.2f" % man["worst_case_usd"])
        elif a.cmd == "record":
            record(a.bdir)
        elif a.cmd == "instances":      # k<TAB>state_file<TAB>jobs_file<TAB>max_min<TAB>upload, one line each
            for inst in load(a.bdir)["instances"]:
                print("\t".join(str(inst[x]) for x in ("k", "state_file", "jobs_file", "max_min", "upload")))
        elif a.cmd == "summary":
            man = load(a.bdir)
            led_p = os.path.join(a.bdir, "pulled.json")
            led = json.load(open(led_p)) if os.path.isfile(led_p) else {}
            for inst in man["instances"]:
                live, kv = state_info(inst)
                names = [man["jobs"][i]["name"] for i in inst["jobs"]]
                print("k%d %s %s: %d/%d pulled" % (inst["k"], kv.get("instance", "-"), "live" if live else "gone",
                                                   sum(n in led for n in names), len(names)))
            print("batch %s: %d/%d jobs pulled" % (man["batch"], len(led), len(man["jobs"])))
        elif a.cmd == "collect":
            r = collect(a.bdir, a.results_root)
            for n in r["new"]:
                print("pulled", n)
            for n in r["lost"]:
                print("LOST (instance gone, job never ended) ", n)
            for n in r["skipped_foreign"]:
                print("skipped: local .done exists and is not ours:", n)
            print("%d/%d jobs pulled, %d instance(s) live%s" % (r["pulled"], r["total"], r["live"],
                                                               " -- COMPLETE" if r["complete"] else ""))
    except JobError as e:
        print("⛔ aws_growth: %s" % e, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
