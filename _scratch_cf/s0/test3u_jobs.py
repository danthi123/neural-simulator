"""Writes the asm TEST3U job list (brain/research/2026-12-20-asm-test3u-prereg.md section 6) and checks every
--brain-kw parses with json.loads. CPU, no model:  python _scratch_cf/s0/test3u_jobs.py [--check-only]

  _scratch_cf/s0/test3u_jobs.txt   gpu_queue add lines: 6 seeds x sleep seeds {s, 1} x {baseline, asm} = 24 lives,
                                   interleaved per trunk (baseline, then asm) so a cut hits both arms of a life alike.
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
SEEDS = (42, 43, 44, 100, 101, 102)
OUT = "_scratch_cf/test3u/lives"
NAMES = {"asm": "_lw6_t3asm_ss{ss}_s{s}", "base": "_lw6_t3base_ss{ss}_s{s}"}


def kw_of(arm, ss):
    return {"sleep_seed": ss, "recall_assembly_tie": True} if arm == "asm" else {"sleep_seed": ss}


def q_line(cmd: str) -> str:
    return f"{Q} {shlex.quote(f'cd {WT} && {MEM} {PY} -u {cmd}')}"


def life(seed, ss, arm):
    name = NAMES[arm].format(s=seed, ss=ss)
    return q_line(f"-m brain.eval.life_weekly --device cuda --seed {seed} --model 1.5b --split test3u "
                  f"--homes brain_data/{name} --out {OUT}/{name} --brain-kw {shlex.quote(json.dumps(kw_of(arm, ss)))}")


def lines():
    L = ["# asm TEST3U (brain/research/2026-12-20-asm-test3u-prereg.md section 6): gpu_queue add lines, in order.",
         "# Queue only AFTER the commit that froze life_weekly_bank_test3u.py (test3u lives refuse a dirty brain/ tree",
         "# and an unfrozen update bank). Outputs: _scratch_cf/test3u/lives/. Run:",
         "#   grep -v '^#' _scratch_cf/s0/test3u_jobs.txt | bash        (each line is one tools/gpu_queue.sh add)",
         "# 24 lives = 6 seeds x sleep seeds {s, 1} x {baseline (default stack), asm (+ recall_assembly_tie)}; same device.",
         "# ETA on the 3090: ~11-12 min a life (c6/CONFIRM lives 618-649 s, + sibling rows and the lived day-3 re-asks),",
         "# 24 lives ~4.6 h. Then:  python _scratch_cf/s0/test3u_eval.py   (bars declared in the prereg, before data)"]
    for s in SEEDS:
        for ss in (s, 1):
            for arm in ("base", "asm"):
                L.append(life(s, ss, arm))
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
        assert isinstance(kw, dict) and "sleep_seed" in kw, ln
        assert kw.get("recall_assembly_tie") is (True if "t3asm" in name else None), ln
        assert f"_ss{kw['sleep_seed']}_s{inner[inner.index('--seed') + 1]}" in name, ln
        n += 1
    return n


def main():
    L = lines()
    n = check(L)
    print("jobs", n)
    if "--check-only" not in sys.argv:
        with open(os.path.join(HERE, "test3u_jobs.txt"), "w") as fh:
            fh.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
