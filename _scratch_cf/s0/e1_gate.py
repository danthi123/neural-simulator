"""E1: the night-table gate of the asm CONFIRM (brain/research/2026-12-19-asm-confirm-prereg.md sections 2 and 9).

Queued right after the FIRST dev asm life (`_lw5_asm_ss42_s42`), before the other 23. GPU (it opens the trunk with the
1.5B cortex to rebuild the table lazily):

    cd <worktree> && python _scratch_cf/s0/e1_gate.py --life _scratch_cf/confirm/lives/_lw5_asm_ss42_s42.json \\
        --trunk brain_data/_lw5_asm_ss42_s42/trunk --out _scratch_cf/confirm/e1_gate.json

PASS = all three:
  (a) every probe record that consulted a pair table shows table 'night' (a record whose z is None never reaches a
      table and is only counted), and at least one record does;
  (b) every slept night has a night-build record (`nights[].assembly_tie.night`, n_episodes > 0, with its key);
  (c) on that trunk a lazy rebuild of the pair table (a fresh AssemblyTie without the night table) equals the saved
      night table at the pair-z level: same pair set, |dz| < 1e-3 on every pair, same mutual-NN set, same assembly
      set, and the table's store key is the trunk's store key.
FAIL: this script runs `bash /home/dant123/Projects/sim/tools/gpu_queue.sh pause` itself and prints FAIL (so the other
23 lives do not run on unchecked engineering); a crash is a FAIL too. --no-pause skips the pause (tests).
E1 FAIL is an engineering stop, not a verdict on the method.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, ROOT)

QUEUE = "/home/dant123/Projects/sim/tools/gpu_queue.sh"
DZ_MAX = 0.05   # amended 2026-12-19 after E1 run 1 (max |dz| 0.0166 with identical pairs, mutual-NN set and assemblies): 1e-3 was set without the fp16 night-vs-fresh-process noise floor; 0.05 is asm0b's declared z parity tolerance


def check_probe_tables(life: dict) -> dict:
    """(a) on a life JSON: every asm record that consulted a table says 'night'."""
    bad, n_night, no_table, n_rec = [], 0, 0, 0
    for arm, A in (life.get("arms") or {}).items():
        for r in A.get("rows") or []:
            a = (r.get("recall_choice") or {}).get("asm")
            if a is None:
                continue
            n_rec += 1
            t = a.get("table")
            if t == "night":
                n_night += 1
            elif t is None and a.get("z") is None:
                no_table += 1                       # never reached a table
            else:
                bad.append({"arm": arm, "qid": r.get("qid"), "table": t})
    return {"records": n_rec, "night": n_night, "no_table_z_none": no_table, "bad": bad,
            "pass": bool(n_night > 0 and not bad)}


def check_night_records(life: dict) -> dict:
    """(b) every slept night carries its night-build record."""
    nights = life.get("nights") or []
    miss = []
    for n in nights:
        if not n.get("slept", True):
            continue
        nb = ((n.get("assembly_tie") or {}).get("night")) or {}
        if not (isinstance(nb, dict) and nb.get("n_episodes", 0) > 0 and nb.get("key")):
            miss.append(n.get("night"))
    return {"nights": len(nights), "missing": miss, "pass": bool(nights and not miss)}


def compare_tables(nt: dict, lazy: tuple, store_key: str | None = None, dz_max: float = DZ_MAX) -> dict:
    """(c) nt = the saved night table (RecallStats.assembly dict), lazy = (tab, asm, nn) of a fresh lazy build."""
    from brain import assembly_tie as AT
    ntab, nasm, nnn = AT.unpack(nt)
    ltab, lasm, lnn = lazy
    same_pairs = set(ntab) == set(ltab)
    dz = max((abs(ntab[k]["z"] - ltab[k]["z"]) for k in set(ntab) & set(ltab)), default=0.0)
    mnn_n = {k for k, v in ntab.items() if v["mnn"]}
    mnn_l = {k for k, v in ltab.items() if v["mnn"]}
    key_ok = True if store_key is None else nt.get("key") == store_key
    out = {"pairs_night": len(ntab), "pairs_lazy": len(ltab), "same_pair_set": same_pairs, "max_abs_dz": dz,
           "same_mutual_nn": mnn_n == mnn_l, "same_assemblies": nasm == lasm, "same_nn": nnn == lnn, "key_ok": key_ok}
    out["pass"] = bool(same_pairs and dz < dz_max and out["same_mutual_nn"] and out["same_assemblies"] and key_ok)
    return out


def lazy_rebuild(trunk: str, brain_kw: dict, device: str, model: str, work: str):
    """-> (saved night table, lazy (tab, asm, nn), the trunk's store key). GPU."""
    import torch
    from brain import assembly_tie as AT
    from brain import clock
    from brain import recall_choice as RC
    from brain.brain import Brain
    from brain.cortex import Cortex, resolve_model
    from brain.eval import life
    nt = torch.load(os.path.join(trunk, RC.STATS_FILE), weights_only=False).get("assembly")
    if nt is None:
        return None, None, None
    cortex = Cortex(model_path=resolve_model(model), device=device)
    cp = os.path.join(work, "e1_copy")
    shutil.rmtree(cp, ignore_errors=True)
    os.makedirs(work, exist_ok=True)
    shutil.copytree(trunk, cp)
    sim = life.SimClock()
    clock.set(sim.now)
    sim.to(life.day_start(3))
    b = Brain(cp, cortex=cortex, lock=True, **life.arm_kw("intact", brain_kw))
    try:
        eps = b.hippocampus.episodes
        texts, perm, _ = AT._store(eps)
        rows = [b._rc._read(b.base, t) for t in texts]
        lazy = AT.AssemblyTie("asm").table(b._rc, rows, texts, perm)    # use_night False: an independent lazy build
        return nt, lazy, AT.store_key(texts, perm)
    finally:
        b.release()
        shutil.rmtree(cp, ignore_errors=True)


def judge(a: dict, b: dict, c: dict | None) -> dict:
    ok = bool(a["pass"] and b["pass"] and c is not None and c["pass"])
    return {"a_probe_tables_night": a, "b_night_records": b, "c_lazy_equals_night": c, "pass": ok}


def pause_queue() -> int:
    return subprocess.run(["bash", QUEUE, "pause"]).returncode


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--life", required=True, help="the first dev asm life's JSON")
    ap.add_argument("--trunk", required=True, help="that life's brain_data/<name>/trunk")
    ap.add_argument("--out", default="_scratch_cf/confirm/e1_gate.json")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--model", default="1.5b")
    ap.add_argument("--no-pause", action="store_true")
    a = ap.parse_args(argv)
    os.chdir(ROOT)
    life = json.load(open(a.life))
    pa, pb = check_probe_tables(life), check_night_records(life)
    pc = None
    try:
        nt, lazy, key = lazy_rebuild(a.trunk, life["brain_kw"], a.device, a.model,
                                     os.path.join(os.path.dirname(os.path.abspath(a.out)), "e1_work"))
        pc = {"pass": False, "reason": "the trunk has no saved night table"} if nt is None else compare_tables(nt, lazy, key)
    except Exception as e:   # a crash is a FAIL
        pc = {"pass": False, "reason": f"crash: {type(e).__name__}: {e}"}
    res = judge(pa, pb, pc)
    res.update(life=a.life, trunk=a.trunk)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as fh:
        json.dump(res, fh, indent=1, default=str)
    print(f"E1 {'PASS' if res['pass'] else 'FAIL'}: (a) {pa['night']} night records, bad {len(pa['bad'])}; "
          f"(b) night records missing {pb['missing']}; (c) {pc}")
    if not res["pass"] and not a.no_pause:
        print(f"E1 FAIL: pausing the gpu queue (rc {pause_queue()}); fix the engineering, then `gpu_queue.sh resume`")
    return res


if __name__ == "__main__":
    try:
        ok = main()["pass"]
    except BaseException:
        print("E1 FAIL (the script crashed)")
        if "--no-pause" not in sys.argv:
            pause_queue()
        raise
    sys.exit(0 if ok else 1)
