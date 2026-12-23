"""tools/aws_growth_batch.sh + tools/aws_growth_lib.py with every AWS call stubbed: a fake `aws` on PATH, a fake
tools/aws_budget.sh and a fake tools/aws_brain_batch.sh (AWS_GROWTH_BUDGET_TOOL / AWS_GROWTH_BRAIN_TOOL). Checks job
splitting, path mapping (local abs/rel -> the instance's relative tree, plugin siblings staged), the always-on refusals
(budget, 4-instance cap, worst-case cap), and that pull maps results to the exact local --out paths (json with
where_ran, .json.log, .done rc=) idempotently. No network, no real instances."""
from __future__ import annotations

import json
import math
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / "tools" / "aws_growth_batch.sh"
sys.path.insert(0, str(ROOT / "tools"))
import aws_growth_lib as lib  # noqa: E402


def _exe(p: Path, body: str):
    p.write_text(body)
    p.chmod(p.stat().st_mode | stat.S_IEXEC)


@pytest.fixture
def world(tmp_path):
    r = tmp_path / "wt"
    (r / "_scratch_gs" / "g3").mkdir(parents=True)
    (r / "_scratch_gs" / "g4").mkdir(parents=True)
    (r / "_scratch_gs" / "g4" / "__pycache__").mkdir()
    (r / "_scratch_gs" / "g3" / "mixcore.py").write_text("X = 1\n")
    (r / "_scratch_gs" / "g4" / "c4.py").write_text("# loads ../g3/mixcore.py\n")
    (r / "_scratch_gs" / "g4" / "__pycache__" / "c4.cpython-311.pyc").write_text("junk")
    (r / "_scratch_gs" / "g4" / "g4c4.json").write_text("{}")          # not a .py: never staged
    gy = r / "_scratch_gy"; gy.mkdir()
    for f in ("data.npz", "data.npz.json", "ts.npz", "ts.npz.json"):
        (gy / f).write_text(f)
    fill = r / "_scratch_gs" / "fill"
    c4 = r / "_scratch_gs" / "g4" / "c4.py"
    lines = [
        "# comment",
        f"{fill}/a_full_s42.json {c4} net --arm plugin --plugin-kw '{{\"rep\": 1.0}}' --data _scratch_gy/data.npz --seed 42",
        f"{fill}/b_full_s43.json {c4} --plugin-kw '{{\"rep\": 1.0}}' --data {gy}/data.npz --seed 43",
        f"{fill}/c_16m.json {c4} net --arm plugin --data=_scratch_gy/data.npz --max-tokens 16000000 --shift-tokens 2000000",
        f"{fill}/d_kpE.json - net --arm eprop_kp_E --n 1024 --data _scratch_gy/data.npz",
        f"{fill}/e_16m.json - net --arm bptt --data _scratch_gy/data.npz --max-tokens 16000000",
    ]
    jobs = tmp_path / "jobs.txt"; jobs.write_text("\n".join(lines) + "\n")
    return {"root": r, "jobs": jobs, "fill": fill, "tmp": tmp_path}


# ------------------------------------------------------------------ pure logic
def test_parse_and_path_mapping(world):
    jobs = lib.parse_jobs(world["jobs"], world["root"])
    assert [j["name"] for j in jobs] == ["j000_a_full_s42", "j001_b_full_s43", "j002_c_16m", "j003_d_kpE", "j004_e_16m"]
    a, b, c, d, _ = jobs
    assert a["out"] == str(world["fill"] / "a_full_s42.json") and a["done"] == str(world["fill"] / "a_full_s42.done")
    assert a["args"] == ["--arm", "plugin", "--plugin-kw", '{"rep":1.0}', "--data", "_scratch_gy/data.npz",
                         "--seed", "42", "--plugin", "_scratch_gs/g4/c4.py"]
    assert b["cmd"] == "net" and b["args"][:2] == ["--arm", "plugin"]          # net + --arm plugin filled in
    assert "_scratch_gy/data.npz" in b["args"] and str(world["root"]) not in " ".join(b["args"])   # abs -> rel
    assert c["data_rel"] == "_scratch_gy/data.npz" and c["ts_rel"] == "_scratch_gy/ts.npz"
    assert d["plugin"] is None and "--plugin" not in d["args"]
    assert [j["est_min"] for j in jobs] == [90, 90, 30, 90, 30]


@pytest.mark.parametrize("line,msg", [
    ("/elsewhere/x.json - net --data _scratch_gy/data.npz", "not under the local root"),
    ("{R}/x.json {R}/_scratch_gs/g4/nope.py net --data _scratch_gy/data.npz", "must be an existing"),
    ("{R}/x.json - net --data _scratch_gy/missing.npz", "does not exist"),
    ("{R}/x.json - net --data _scratch_gy/data.npz --out /a.json", "belongs in the job columns"),
    ("{R}/x.json - net --data _scratch_gy/data.npz --plugin-kw '{{\"s\": \"a b\"}}'", "whitespace"),
    ("{R}/x.json - net --arm bptt", "--data is required"),
])
def test_parse_refusals(world, line, msg):
    world["jobs"].write_text(line.format(R=world["root"]) + "\n")
    with pytest.raises(lib.JobError, match=msg):
        lib.parse_jobs(world["jobs"], world["root"])


def test_existing_out_refused(world):
    world["fill"].mkdir(parents=True)
    (world["fill"] / "a_full_s42.done").write_text("rc=0\n")
    with pytest.raises(lib.JobError, match="already exists"):
        lib.parse_jobs(world["jobs"], world["root"])
    assert len(lib.parse_jobs(world["jobs"], world["root"], allow_existing=True)) == 5


def test_split_balanced_and_complete(world):
    jobs = lib.parse_jobs(world["jobs"], world["root"])
    assert lib.default_k(5) == 3 and lib.default_k(1) == 1 and lib.default_k(20) == 4
    shares, loads = lib.split(jobs, 3)
    assert sorted(i for s in shares for i in s) == list(range(5))             # every job exactly once
    assert all(s == sorted(s) for s in shares)                                 # input order within an instance
    assert sorted(loads) == [90, 120, 120]                                     # LPT over 90,90,90,30,30
    assert len(lib.split(jobs, 9)[0]) == 5                                     # never more instances than jobs


def test_plan_files(world):
    bd = world["tmp"] / "b"
    man = lib.plan(world["jobs"], world["root"], bd, "t1", max_instances=4, spend_today=1.0)
    assert len(man["instances"]) == 3
    staged = sorted(man["staged"])
    assert staged == ["_scratch_gs/g3/mixcore.py", "_scratch_gs/g4/c4.py"]     # siblings in, pyc/json out
    assert (bd / "stage" / "_scratch_gs" / "g3" / "mixcore.py").is_file()
    allines = []
    for inst in man["instances"]:
        lines = [l for l in Path(inst["jobs_file"]).read_text().splitlines() if not l.startswith("#")]
        assert lines[0].startswith("k%d_preflight brain.experiments.growth_yardstick " % inst["k"])
        assert "--max-tokens 100000" in lines[0]
        allines += lines[1:]
        up = inst["upload"].split(";")
        assert up[0] == "%s/=>code/" % (bd / "stage")
        assert "%s=>code/_scratch_gy/data.npz" % (world["root"] / "_scratch_gy" / "data.npz") in up
        needs_ts = any(man["jobs"][i]["ts_rel"] for i in inst["jobs"])
        assert any(u.endswith("=>code/_scratch_gy/ts.npz") for u in up) == needs_ts
        assert inst["max_min"] == min(720, math.ceil(20 + 5 + 1.25 * inst["est_min"]))
    assert sorted(l.split()[0] for l in allines) == [j["name"] for j in man["jobs"]]
    line_a = [l for l in allines if l.startswith("j000_")][0]
    assert line_a.split()[1:3] == ["brain.experiments.growth_yardstick", "net"] and '{"rep":1.0}' in line_a.split()
    with pytest.raises(lib.JobError, match="worst case"):
        lib.plan(world["jobs"], world["root"], world["tmp"] / "b2", "t2", spend_today=45.0)


# ------------------------------------------------------------------ the bash wrapper, stubbed
def _stubs(world, running=0, budget_rc=0):
    t = world["tmp"]; bin_ = t / "bin"; bin_.mkdir(exist_ok=True)
    calls = t / "calls.log"
    inst = [{"InstanceId": "i-run%d" % i, "InstanceType": "g5.xlarge", "State": {"Name": "running"},
             "LaunchTime": "2026-12-23T00:00:00+00:00", "Tags": [{"Key": "Project", "Value": "neural-sim"}]}
            for i in range(running)]
    (t / "di.json").write_text(json.dumps({"Reservations": [{"Instances": inst}]}))
    _exe(bin_ / "aws", f"""#!/bin/bash
echo "aws $*" >> {calls}
case "$*" in
  *describe-instances*) cat {t}/di.json ;;
  *describe-images*) echo ami-0test ;;
  *) echo "unexpected aws call: $*" >&2; exit 9 ;;
esac
""")
    _exe(t / "budget.sh", f"""#!/bin/bash
echo "budget $*" >> {calls}
[ {budget_rc} -eq 0 ] && echo '✓ aws_budget: spend_today≈$2.50 (+$1.01 if launched) <= cap $50.00' && exit 0
echo "⛔ aws_budget: refusing" >&2; exit 1
""")
    _exe(t / "brain.sh", f"""#!/bin/bash
echo "brain $1 state=$AWS_BRAIN_STATE max=${{AWS_BRAIN_MAX_MIN:-}} grace=${{AWS_BRAIN_GRACE_MIN:-}} ami=${{AWS_BRAIN_AMI:-}} spec=${{AWS_BRAIN_CODE_PATHSPEC:-}} up=${{AWS_BRAIN_UPLOAD:-}} args=$*" >> {calls}
k=$(basename "$AWS_BRAIN_STATE" | sed 's/.*-k//')
case "$1" in
  launch) printf 'instance=i-0k%s\\nsg=sg-1\\nbatch=bb-k%s\\njobs=%s\\nami=%s\\n' "$k" "$k" "$2" "$AWS_BRAIN_AMI" > "$AWS_BRAIN_STATE"
          echo "[aws-brain] running 2 job(s) on i-0k$k; it stops itself" ;;
  pull) echo "[aws-brain] pulled" ;;
  status) echo "i-0k$k running (batch bb-k$k)" ;;
  terminate) mv "$AWS_BRAIN_STATE" "$AWS_BRAIN_STATE.done-1"; echo "[aws-brain] terminated" ;;
esac
""")
    env = dict(os.environ, PATH=f"{bin_}:{os.environ['PATH']}", AWS_GROWTH_ROOT=str(world["root"]),
               AWS_GROWTH_DIR=str(t / "gdir"), AWS_GROWTH_RESULTS_ROOT=str(t / "res"),
               AWS_GROWTH_STATE_DIR=str(t / "state"), AWS_GROWTH_BRAIN_TOOL=str(t / "brain.sh"),
               AWS_GROWTH_BUDGET_TOOL=str(t / "budget.sh"), AWS_GROWTH_ALLOW_DIRTY="1",
               AWS_SPEND_LEDGER=str(t / "ledger.json"), AWS_BUDGET_LOG=str(t / "budget.log"))
    (t / "state").mkdir(exist_ok=True)
    return env, calls


def _run(env, *args):
    return subprocess.run(["bash", str(TOOL), *map(str, args)], env=env, capture_output=True, text=True, timeout=120)


def test_launch_refused_by_budget(world):
    env, calls = _stubs(world, budget_rc=1)
    r = _run(env, "launch", world["jobs"], "tb")
    assert r.returncode != 0 and "refused by tools/aws_budget.sh" in r.stdout
    assert "brain launch" not in calls.read_text() and "describe-instances" not in calls.read_text()


def test_launch_refused_when_four_running(world):
    env, calls = _stubs(world, running=4)
    r = _run(env, "launch", world["jobs"], "tb")
    assert r.returncode != 0 and "max 4" in r.stdout
    assert "brain launch" not in calls.read_text()


def test_launch_pull_roundtrip(world):
    env, calls = _stubs(world, running=2)                       # 2 slots free: K shrinks from 3 to 2
    r = _run(env, "launch", world["jobs"], "tb")
    assert r.returncode == 0, r.stdout + r.stderr
    launches = [l for l in calls.read_text().splitlines() if l.startswith("brain launch")]
    assert len(launches) == 2
    assert all("ami=ami-0test" in l and "spec=:(glob)brain/**/*.py" in l and "grace=20" in l for l in launches)
    bd = world["tmp"] / "gdir" / "tb"
    man = json.loads((bd / "manifest.json").read_text())
    assert [i["instance"] for i in man["instances"]] == ["i-0k0", "i-0k1"]
    assert [i["brain_batch"] for i in man["instances"]] == ["bb-k0", "bb-k1"]
    # Fake what aws_brain_batch.sh pull leaves locally: results/<name>.json/.log and run.log; k1 never ends job 2.
    for inst in man["instances"]:
        rd = world["tmp"] / "res" / inst["brain_batch"]; rd.mkdir(parents=True)
        log = []
        for n, i in enumerate(inst["jobs"]):
            name = man["jobs"][i]["name"]
            if inst["k"] == 1 and n == len(inst["jobs"]) - 1:
                log.append("2026-12-23 10:00:00 start %s" % name); continue
            (rd / (name + ".json")).write_text(json.dumps({"secs": 1, "meta": {"host": "ip-172-31-0-%d" % inst["k"]}}))
            (rd / (name + ".log")).write_text("DONE\n")
            log.append("2026-12-23 10:00:00 end %s rc %d" % (name, 0 if n == 0 else 3))
        (rd / "run.log").write_text("\n".join(log) + "\n")
    r = _run(env, "pull", "tb")
    assert r.returncode == 0, r.stderr
    lost_name = man["jobs"][man["instances"][1]["jobs"][-1]]["name"]
    pulled = [j for j in man["jobs"] if j["name"] != lost_name]
    for j in pulled:
        d = json.loads(Path(j["out"]).read_text())
        w = d["meta"]["where_ran"]
        assert w["instance_id"].startswith("i-0k") and w["remote_host"].startswith("ip-172-31") and w["ami"] == "ami-0test"
        assert Path(j["out"] + ".log").read_text().startswith("DONE")
        assert "WHERE-RAN" in Path(j["out"] + ".log").read_text()
        assert Path(j["done"]).read_text() in ("rc=0\n", "rc=3\n")
    lost = [j for j in man["jobs"] if j["name"] == lost_name][0]
    assert not Path(lost["done"]).exists()                          # instance still live: wait, do not guess
    # The instance goes away (terminated after its pull): the unfinished job is marked lost, the rest untouched.
    sf = man["instances"][1]["state_file"]; os.rename(sf, sf + ".done-9")
    mt = {j["out"]: os.stat(j["out"]).st_mtime_ns for j in pulled}
    r = _run(env, "pull", "tb")
    assert Path(lost["done"]).read_text() == "rc=aws_lost\n" and not Path(lost["out"]).exists()
    os.rename(man["instances"][0]["state_file"], man["instances"][0]["state_file"] + ".done-9")
    r = _run(env, "pull", "tb")                                      # idempotent: nothing rewritten
    assert "COMPLETE" in r.stdout and "0 instance(s) live" in r.stdout
    assert {j["out"]: os.stat(j["out"]).st_mtime_ns for j in pulled} == mt
    assert "unexpected aws call" not in r.stderr
    r = _run(env, "status", "tb")
    assert "gone" in r.stdout and "5/5 jobs pulled" in r.stdout
