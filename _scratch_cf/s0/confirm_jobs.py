"""Writes the asm CONFIRM job lists (brain/research/2026-12-19-asm-confirm-prereg.md section 7) and checks every
--brain-kw parses as JSON. CPU, no model:  python _scratch_cf/s0/confirm_jobs.py [--check-only]

  _scratch_cf/s0/confirm_local.txt     gpu_queue add lines (the plan: everything on the workstation 3090)
  _scratch_cf/s0/confirm_aws_jobs.txt  tools/aws_brain_batch.sh jobs (FALLBACK only, workstation unavailable): test2
  _scratch_cf/s0/confirm_aws_jobs_b.txt  the asm lives AND fresh AWS baseline lives (a device confound otherwise), split
                                       over two g5.xlarge instances (seeds 42/43/44 | 100/101/102)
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
B0_SEEDS = (42, 102)   # B0 replicates per split (s, ss = s): amended 12-19, prereg section 9
STACK = {"recall_choice": "hwq_led", "recall_led_gain": 0.5,
         "inner_recollection": {"mode": "blend", "lam": 1.0, "gain": 0.5, "gate": "bstar"}}
OUT = "_scratch_cf/confirm"
AWS_MODEL = "../models/rwkv7-g1l-1.5b-20261031-ctx34304.pth"


def kwj(d, compact=False):
    return json.dumps(d, separators=(",", ":")) if compact else json.dumps(d)


def q_line(cmd: str) -> str:
    return f"{Q} {shlex.quote(f'cd {WT} && {MEM} {PY} -u {cmd}')}"


def life(seed, ss, split, name, kw):
    sp = " --split test2" if split == "test2" else ""
    return q_line(f"-m brain.eval.life_weekly --device cuda --seed {seed} --model 1.5b{sp} --homes brain_data/{name} "
                  f"--out {OUT}/lives/{name} --brain-kw {shlex.quote(kwj(kw))}")


def pre(split):
    return "_lw5_t2" if split == "test2" else "_lw5_"


def asm_name(seed, ss, split):
    return f"{pre(split)}asm_ss{ss}_s{seed}"


def base_name(seed, ss, split):
    return f"{pre(split)}base_ss{ss}_s{seed}"


def lesion(seed, ss, split):
    n = asm_name(seed, ss, split)
    sp = " --split test2" if split == "test2" else ""
    kw = {"sleep_seed": ss, **STACK}   # the explicit stack WITHOUT the switch: repro = the lesion; asm = the probe rebuild
    return q_line(f"-m brain.experiments.lw_probe --device cuda --model 1.5b --seed {seed}{sp} --trunk brain_data/{n}/trunk "
                  f"--arms repro,asm --brain-kw {shlex.quote(kwj(kw))} --out {OUT}/lesion/{n}")


def local_lines():
    L = ["# asm CONFIRM (brain/research/2026-12-19-asm-confirm-prereg.md section 7): gpu_queue add lines, in order.",
         "# Queue AFTER the commit that carries the switch (test2 lives refuse a dirty brain/ tree). Outputs: _scratch_cf/confirm/.",
         "# Run:  grep -v '^#' _scratch_cf/s0/confirm_local.txt | bash     (each line is one tools/gpu_queue.sh add)",
         "# ETA on the 3090: parity ~4 min; B0 4 lives ~44 min; 24 asm lives ~4.4 h (c6: 618-649 s each); E1 ~3 min; 24 lesion",
         "# probes ~1 h; weekly x2 ~20 min. Total ~6.9 GPU-h.",
         "# Amended 12-19 before data (prereg section 9): E0 and E1 PAUSE THE QUEUE THEMSELVES on FAIL (gpu_queue.sh pause);",
         "# E1 runs right after the first dev asm life, before the other 23; B0 has 2 replicates per split.",
         "#",
         "# --- E0 engineering parity (GATES the rest: on FAIL the script pauses the queue itself and prints FAIL)",
         q_line("_scratch_cf/s0/parity_brain_vs_probe.py --trunk brain_data/_lw4_on_ss42_s42/trunk --seed 42 "
                "--sleep-seed 42 --banked _scratch_cf/s0/runs_0c/_lw4_on_ss42_s42.json "
                "--out _scratch_cf/s0/parity_brain_vs_probe_ss42_s42.json"),
         "# --- B0 baseline-reproduction check at HEAD (default stack resolved, no switch) vs the banked c6 lives"]
    for split in ("dev", "test2"):
        for s in B0_SEEDS:
            L.append(life(s, s, split, base_name(s, s, split), {"sleep_seed": s}))
    first = asm_name(42, 42, "dev")
    L.append("# --- dev asm lives (six seeds x sleep seeds {s, 1}); the FIRST life, then the E1 night-table gate, then the other 23")
    L.append(life(42, 42, "dev", first, {"sleep_seed": 42, "recall_assembly_tie": True}))
    L.append("# --- E1 gate (after the first dev asm life; on FAIL it pauses the queue itself)")
    L.append(q_line(f"_scratch_cf/s0/e1_gate.py --life {OUT}/lives/{first}.json --trunk brain_data/{first}/trunk "
                    f"--out {OUT}/e1_gate.json"))
    L.append("# --- the other 11 dev asm lives")
    for s in SEEDS:
        for ss in (s, 1):
            if (s, ss) == (42, 42):
                continue
            L.append(life(s, ss, "dev", asm_name(s, ss, "dev"), {"sleep_seed": ss, "recall_assembly_tie": True}))
    L.append("# --- test2 asm lives")
    for s in SEEDS:
        for ss in (s, 1):
            L.append(life(s, ss, "test2", asm_name(s, ss, "test2"), {"sleep_seed": ss, "recall_assembly_tie": True}))
    L.append("# --- reply lesion on every asm trunk (repro = the switch off on the same lived trunk; asm = probe rebuild)")
    for split in ("dev", "test2"):
        for s in SEEDS:
            for ss in (s, 1):
                L.append(lesion(s, ss, split))
    L.append("# --- weekly transcript, switch on / off (seed 42, shared sleep)")
    for tag, flag in (("asm", " --recall-assembly-tie"), ("off", "")):
        L.append(q_line(f"-m brain.eval.weekly --model 1.5b --device cuda --shared-sleep --seed 42 "
                        f"--homes brain_data/_wk5_{tag} --out {OUT}/weekly_{tag}_s42.md{flag}"))
    L.append("# --- B0 FAIL ONLY (fresh baseline lives at HEAD; uncomment by removing the leading '#FRESH ')")
    for split in ("dev", "test2"):
        for s in SEEDS:
            for ss in (s, 1):
                if ss == s and s in B0_SEEDS:   # the B0 lives are already part of the fresh baseline
                    continue
                L.append("#FRESH " + life(s, ss, split, base_name(s, ss, split), {"sleep_seed": ss}))
    return L


def aws_line(seed, ss, name, kw):
    # brain_batch_run.sh word-splits the args unquoted: the JSON must hold no spaces (compact), and is passed literally
    return (f"{name} brain.eval.life_weekly --seed {seed} --model {AWS_MODEL} --split test2 --homes ../work/{name} "
            f"--brain-kw {kwj(kw, compact=True)}")


def aws_lines(seeds, part):
    L = ["# asm CONFIRM test2 on AWS: FALLBACK ONLY, when the workstation cannot run the test2 section of confirm_local.txt",
         "# (brain/research/2026-12-19-asm-confirm-prereg.md section 7). The banked c6 test2 baseline was lived on the 3090,",
         "# so an AWS asm life is compared ONLY with the AWS baseline life of the same (seed, sleep seed) below.",
         f"# Part {part} of 2 (seeds {'/'.join(map(str, seeds))}); one g5.xlarge per part, run in parallel:",
         "#   AWS_BRAIN_STATE=research/queue/.aws_brain_asm" + part.lower() + " AWS_BRAIN_MAX_MIN=420 \\",
         "#   AWS_BRAIN_ENV=\"BRAIN_CODE_COMMIT=$(git rev-parse HEAD) BRAIN_CODE_CLEAN=1\" AWS_BRAIN_AMI_RECORD=1 \\",
         "#   bash tools/aws_brain_batch.sh launch _scratch_cf/s0/" + ("confirm_aws_jobs.txt" if part == "A" else "confirm_aws_jobs_b.txt"),
         "# ETA: an A10G night ~2.5x the 3090's (~620 s), so ~25 min a life, 12 lives ~5 h, ~$5 per part (~$10 both).",
         "# Pairs are interleaved (asm, then its baseline) so a dead-man cut hits both arms of a life alike."]
    for s in seeds:
        for ss in (s, 1):
            L.append(aws_line(s, ss, asm_name(s, ss, "test2"), {"sleep_seed": ss, "recall_assembly_tie": True}))
            L.append(aws_line(s, ss, base_name(s, ss, "test2"), {"sleep_seed": ss}))
    return L


def brain_kw_of(tokens):
    i = tokens.index("--brain-kw")
    return json.loads(tokens[i + 1])


def check_local(lines):
    n = 0
    for ln in lines:
        if ln.startswith("#FRESH "):
            ln = ln[len("#FRESH "):]
        elif ln.startswith("#") or not ln.strip():
            continue
        outer = shlex.split(ln)
        assert outer[:3] == ["bash", "/home/dant123/Projects/sim/tools/gpu_queue.sh", "add"] and len(outer) == 4, ln
        inner = shlex.split(outer[3])
        if "--brain-kw" in inner:
            kw = brain_kw_of(inner)
            assert isinstance(kw, dict) and "sleep_seed" in kw, ln
        n += 1
    return n


def check_aws(lines):
    n = 0
    for ln in lines:
        if ln.startswith("#") or not ln.strip():
            continue
        name, *args = ln.split()          # brain_batch_run.sh: `read -r name args`, then unquoted $args
        assert args[0] == "brain.eval.life_weekly" and "--out" not in args, ln
        kw = brain_kw_of(args)
        assert isinstance(kw, dict) and "sleep_seed" in kw, ln
        n += 1
    return n


def main():
    loc = local_lines()
    a, b = aws_lines(SEEDS[:3], "A"), aws_lines(SEEDS[3:], "B")
    print("local jobs", check_local(loc), "| aws jobs", check_aws(a), "+", check_aws(b))
    if "--check-only" in sys.argv:
        return
    for name, L in (("confirm_local.txt", loc), ("confirm_aws_jobs.txt", a), ("confirm_aws_jobs_b.txt", b)):
        with open(os.path.join(HERE, name), "w") as fh:
            fh.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
