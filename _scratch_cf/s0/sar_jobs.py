"""Writes the SAR EXPLORE job list (Brain(sleep_assembly_replay=K), the night-side follow-up of the asm test3u FAIL,
brain/research/2026-12-20-asm-test3u-prereg.md RESULT) and checks every --brain-kw with json.loads.
CPU, no model:  python _scratch_cf/s0/sar_jobs.py [--check-only]

  _scratch_cf/s0/sar_jobs.txt   gpu_queue add lines: test3u, seeds 42 and 102 x sleep seeds {s, 1}, the default stack
                                + sleep_assembly_replay K (= 2: the oracle REPLAY dosage x3). Baselines are BANKED
                                (_scratch_cf/test3u/lives/_lw6_t3base_ss{ss}_s{s}.json); compare with sar_compare.py.
"""
import json
import os
import shlex
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
WT = "/home/dant123/Projects/sim/_scratch/wt-mixday"
PY = "/home/dant123/Projects/sim/.venv/bin/python"
Q = "bash /home/dant123/Projects/sim/tools/gpu_queue.sh add"
MEM = "bash /home/dant123/Projects/sim/tools/memcap.sh 16 --"
SEEDS = (42, 102)
K = 2            # extra replay passes for each newer member: weight x (1 + K) = x3, the oracle REPLAY_BOOST
OUT = "_scratch_cf/test3u_sar/lives"
NAME = "_lw7_t3sar_ss{ss}_s{s}"


def kw_of(ss):
    return {"sleep_seed": ss, "sleep_assembly_replay": K}


def q_line(cmd: str) -> str:
    return f"{Q} {shlex.quote(f'cd {WT} && {MEM} {PY} -u {cmd}')}"


def life(seed, ss):
    name = NAME.format(s=seed, ss=ss)
    return q_line(f"-m brain.eval.life_weekly --device cuda --seed {seed} --model 1.5b --split test3u "
                  f"--homes brain_data/{name} --out {OUT}/{name} --brain-kw {shlex.quote(json.dumps(kw_of(ss)))}")


def lines():
    L = ["# SAR EXPLORE (Brain(sleep_assembly_replay=2), test3u, no prereg): gpu_queue add lines, in order.",
         "# Queue only after the commit that added the switch (test3u lives refuse a dirty brain/ tree). Run:",
         "#   grep -v '^#' _scratch_cf/s0/sar_jobs.txt | bash        (each line is one tools/gpu_queue.sh add)",
         "# 4 lives = seeds 42, 102 x sleep seeds {s, 1}; baselines banked in _scratch_cf/test3u/lives/_lw6_t3base_*.",
         "# ETA on the 3090: ~11-12 min a life, ~47 min. Then:  python _scratch_cf/s0/sar_compare.py"]
    for s in SEEDS:
        for ss in (s, 1):
            L.append(life(s, ss))
    return L


def check(L) -> int:
    n = 0
    for ln in L:
        if ln.startswith("#") or not ln.strip():
            continue
        outer = shlex.split(ln)
        assert outer[:3] == ["bash", "/home/dant123/Projects/sim/tools/gpu_queue.sh", "add"] and len(outer) == 4, ln
        inner = shlex.split(outer[3])
        assert "--split" in inner and inner[inner.index("--split") + 1] == "test3u", ln
        kw = json.loads(inner[inner.index("--brain-kw") + 1])
        name = inner[inner.index("--out") + 1].rsplit("/", 1)[1]
        assert isinstance(kw, dict) and set(kw) == {"sleep_seed", "sleep_assembly_replay"}, ln
        assert kw["sleep_assembly_replay"] == K and "t3sar" in name, ln
        assert f"_ss{kw['sleep_seed']}_s{inner[inner.index('--seed') + 1]}" in name, ln
        assert inner[inner.index("--homes") + 1] == f"brain_data/{name}", ln
        n += 1
    return n


def main():
    L = lines()
    n = check(L)
    print("jobs", n)
    if "--check-only" not in sys.argv:
        with open(os.path.join(HERE, "sar_jobs.txt"), "w") as fh:
            fh.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
