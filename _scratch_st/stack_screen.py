"""ST offline stack screen (STACK_DESIGN.md / STACK_BARS.md / AMENDMENTS.md): ONE life x all arms at cp14. No training.

    python -u _scratch_st/stack_screen.py --life L-dev-03 --seed 42 --device cuda

Arms: REF-MX, REF-<donor>, XFER-<donor>, STACK (a=1), STACK-h (a=.5), STACK-n (a=n_L); donor R (default) or D (fallback).
Writes _scratch_st/res/STACK_<life>_s42.json (all arms; donor D: STACK_D_...) and one proxy.py-shaped file per arm.
Probe homes are disk copies under brain_data/_st_*; source homes are never opened. No brain/ change.

One process per reader (the reader is merged into the Cortex in place): a child for REF-<donor>, then a child for the arms
on the MX home. The parent holds no model. Gates (STACK_DESIGN s3 "If S4 fails, the job stops after the REF arms"), per life:
REF-MX LL-R not the stored numbers -> stop; donor home asserts or REF-<donor> off by more than 1 -> no donor arms."""
import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "_scratch_st"))

LESIONS = ("intact", "hippocampus-off", "consolidated-off")
# per-life stored cp14 LL-R (STACK_BARS.md "Stored"): life -> (intact, hippocampus-off, consolidated-off)
STORED = {"MX": {"L-dev-03": (3, 1, 3), "L-dev-04": (3, 1, 3), "L-dev-05": (1, 1, 0)},
          "R": {"L-dev-03": (5, 2, 3), "L-dev-04": (5, 2, 3), "L-dev-05": (1, 1, 0)},
          "D": {"L-dev-03": (3, 1, 2), "L-dev-04": (6, 3, 2), "L-dev-05": (2, 0, 0)}}


def sources(life: str, seed: int, override: str | None) -> dict:
    """{"MX"|"R"|"D": {"home", "kw_from"}}; --sources (a JSON file) replaces it (CPU dry run on synthetic homes)."""
    if override:
        with open(override) as fh:
            return json.load(fh)
    tag = f"{life}_s{seed}"
    return {"MX": {"home": f"brain_data/_mx_{tag}/cp14", "kw_from": f"_scratch_dn/res_dr/MX_{tag}.json"},
            "R": {"home": f"brain_data/_d3b_R_{tag}/trunk", "kw_from": f"_scratch_tu/res_d3b/R_{tag}.json"},
            "D": {"home": f"brain_data/_d3b_D_{tag}/trunk", "kw_from": f"_scratch_tu/res_d3b/D_{tag}.json"}}


def brain_kw(src: dict) -> dict:
    if "kw" in src:
        return dict(src["kw"])
    with open(src["kw_from"]) as fh:
        return dict(json.load(fh)["brain_kw"])


def home_counts(home: str) -> dict:
    with open(os.path.join(home, "meta.json")) as fh:
        meta = json.load(fh)
    with open(os.path.join(home, "episodes.json")) as fh:
        eps = json.load(fh)
    eps = eps if isinstance(eps, list) else eps.get("episodes", eps)
    return {"sleeps": meta.get("sleeps"), "episodes": len(eps)}


def paths(a) -> dict:
    tag = "STACK" if a.donor == "R" else "STACK_D"
    return {"combined": os.path.join(a.out_dir, f"{tag}_{a.life}_s{a.seed}.json"),
            "logits": os.path.join(a.out_dir, "logits")}


def read_doc(a) -> dict:
    with open(paths(a)["combined"]) as fh:
        return json.load(fh)


def write_json(path: str, doc: dict):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path + ".tmp", "w") as fh:
        json.dump(doc, fh, indent=1, default=str)
    os.replace(path + ".tmp", path)


def llr(doc: dict, arm: str) -> tuple:
    """(intact, hippocampus-off, consolidated-off) LL-R counts of an arm; None for a pass not run."""
    v = doc["arms"][arm]["cp"]["14"]["arms"]
    return tuple(v[x]["summary"]["LL_R"] if x in v else None for x in LESIONS)


def gate_mx(doc: dict, life: str) -> str | None:
    want = STORED["MX"].get(life)
    got = llr(doc, "REF-MX")
    return None if want is None or got == want else f"S4a: REF-MX LL-R {got} != stored {want}"


def gate_donor(doc: dict, life: str, donor: str) -> str | None:
    arm = f"REF-{donor}"
    if doc.get("home_asserts", {}).get("ok") is False:
        return f"{donor} home asserts failed: {doc['home_asserts']}"
    if arm not in doc["arms"]:
        return f"{arm} not run"
    want = STORED[donor].get(life)
    got = llr(doc, arm)[:2]
    if want is not None and any(abs(g - w) > 1 for g, w in zip(got, want[:2])):
        return f"S4b: {arm} LL-R {got} not within 1 of stored {want[:2]}"
    return None


# ---------------------------------------------------------------------------------------------- worker (holds the model)
def probe(a, trunk, cortex, lesion, L, U, kw, sim, work, uu: bool):
    """One LL-R pass (and the UU pass) of one lesion, as brain/eval/life_long.py's checkpoint loop does it at day 14."""
    from brain.eval import life_long as LL, life_weekly as LW
    qs = LL.questions(L, 14, a.seed)
    ctx = LL.probe_ctx(L, qs, 14)
    qmap = {q["qid"]: q for q in qs}
    parm, pkw = LL._probe_target(lesion, kw)
    v = LW.probe_arm(trunk, cortex, parm, qs, ctx, LL._CpSim(sim, 14), a.seed, pkw, work)
    rows = []
    for r in v["rows"]:
        q = qmap[r["qid"]]
        nr = LL.score_q(q, r["brain"], r["recalled"], ctx)
        nr.update({k: x for k, x in r.items() if k not in nr})
        rows.append(nr)
    v["rows"], v["summary"], v["arm"] = rows, LL.score_summary(rows), lesion
    uv = None
    if uu:
        uqs = LL.uu_questions(L, U, 14, a.seed)
        uv = LW.probe_arm(trunk, cortex, parm, uqs, LL.probe_ctx(L, [], 14), LL._CpSim(sim, 14), a.seed, pkw, work)
        uv["rows"] = LL.uu_rows(L, uv["rows"], uqs, 14)
        uv.pop("summary", None)
        uv["arm"] = lesion
    return v, uv


def engage(a, trunk, cortex, kw, q, sim, work, logit_path) -> dict:
    """S3b / S3c on a fresh copy: the live plastic rank and tensors against the home's blob, and the last-position logits
    of the life's first uu question, hippocampus off (one forward pass; nothing is stored or saved)."""
    import torch
    import stack_blob as SB
    from brain.brain import Brain
    from brain.eval import life, life_long as LL, life_weekly as LW
    cp = os.path.join(work, "engage")
    shutil.rmtree(cp, ignore_errors=True)
    shutil.copytree(trunk, cp)
    blob = SB.load(cp)
    LL._CpSim(sim, 14).to(None)
    b = Brain(cp, cortex=cortex, lock=True, **life.arm_kw("hippocampus-off", kw))
    try:
        b.set_lesions(hippocampus_off=True, consolidated_off=False)
        p = b.cortex.plastic
        if p is None:
            raise RuntimeError(f"{trunk}: no adapters loaded")
        live = p.state_dict()
        if set(live) != set(blob["adapters"]):
            raise RuntimeError(f"{trunk}: live adapter keys differ from the blob's")
        diff = max(float((live[k].detach().cpu().float() - blob["adapters"][k].float()).abs().max()) for k in live)
        LW._fresh(b)
        LW._reseed_q(a.seed, q["qid"])
        with torch.no_grad():
            logits, _ = b.cortex.read(f"User: {q['text']}\n\nAssistant:", [s.clone() for s in b.base])
        os.makedirs(os.path.dirname(logit_path), exist_ok=True)
        torch.save(logits.detach().float().cpu(), logit_path)
        return {"live_rank": int(p.rank), "blob_rank": int(blob["rank"]), "live_max_abs_diff": diff,
                "active": bool(b.cortex.active), "qid": q["qid"], "logits": os.path.relpath(logit_path, a.out_dir)}
    finally:
        b.release()
        p = live = None                    # the PlasticCortex copy (about 6 GB): no local reference may outlive the Brain
        del b
        shutil.rmtree(cp, ignore_errors=True)
        LW.free_gpu()


def run_arm(a, arm, cortex, L, U, sim, src) -> dict:
    """arm -> its record. REF-* probe the source home as it is (probe_arm copies it); XFER / STACK* probe a copy of the MX
    home whose only changed file is cortex_adapters.pt."""
    import stack_blob as SB
    from brain.eval import life_long as LL, life_weekly as LW
    t0 = time.time()
    donor = a.donor
    stage = os.path.join(a.data_root, f"_st_{arm}_{a.life}_s{a.seed}")
    shutil.rmtree(stage, ignore_errors=True)
    os.makedirs(stage)
    work = os.path.join(stage, "probes")
    rec = {"arm": arm, "a": None, "host": socket.gethostname(), "life_id": a.life, "seed": a.seed}
    eng = {}
    try:
        if arm.startswith("REF-"):
            s = src[arm[4:]]
            trunk, kw = s["home"], brain_kw(s)
            eng["norms"] = SB.norms(SB.load(trunk))
        else:
            kw = brain_kw(src["MX"])
            trunk = os.path.join(stage, "home")
            shutil.copytree(src["MX"]["home"], trunk)
            dream, replay = SB.load(src["MX"]["home"]), SB.load(src[donor]["home"])
            nd, nr = SB.norms(dream), SB.norms(replay)
            eng.update({"norms_dream": nd, "norms_replay": nr, "n_L": nd["all"] / nr["all"]})
            if arm.startswith("XFER-"):
                SB.save(replay, trunk)
            else:
                scale = {"STACK": 1.0, "STACK-h": 0.5, "STACK-n": eng["n_L"]}[arm]
                blob = SB.stack(dream, replay, scale)
                rec["a"] = scale
                eng["s3a"] = SB.check_s3a(blob, dream, replay, scale)
                SB.save(blob, trunk)
        rec.update({"home": trunk, "brain_kw": kw, "model": getattr(cortex, "model_name", None)})
        first_uu = LL.uu_questions(L, U, 14, a.seed)[0]
        eng.update(engage(a, trunk, cortex, kw, first_uu, sim, work,
                          os.path.join(paths(a)["logits"], f"{arm}_{donor}_{a.life}_s{a.seed}.pt")))
        LW.free_gpu()                      # drop the engagement Brain before the first probe builds the next one
        cons = arm.startswith("REF-") or (arm == "STACK" and a.life == "L-dev-03")   # S3d
        arms, uus, timing = {}, {}, {}
        for lesion in LESIONS:
            if lesion == "consolidated-off" and not cons:
                continue
            t1 = time.time()
            v, uv = probe(a, trunk, cortex, lesion, L, U, kw, sim, work, uu=lesion != "consolidated-off")
            arms[lesion] = v
            if uv is not None:
                uus[lesion] = uv
            timing[lesion] = round(time.time() - t1, 1)
            print(f"[st {a.life}] {arm} {lesion}: LL-R {v['summary']['LL_R']}/{v['summary']['LL_R_n']} ({timing[lesion]} s)", flush=True)
        rec["headline"] = {"LL_R": {k: f"{v['summary']['LL_R']}/{v['summary']['LL_R_n']}" for k, v in arms.items()}}
        rec["cp"] = {"14": {"arms": arms, "uu": uus}}
        rec["engage"] = eng
        rec["timing"] = {**timing, "total_s": round(time.time() - t0, 1)}
        return rec
    finally:
        shutil.rmtree(stage, ignore_errors=True)


def worker(a):
    from brain import clock
    from brain.cortex import Cortex, resolve_model
    from brain.eval import life, life_long as LL
    doc = read_doc(a)
    src = sources(a.life, a.seed, a.sources)
    L = LL.load_life(a.life_file)
    U = LL.load_uu(LL.uu_path("auto", a.life_file, L), L)
    cortex = Cortex(model_path=resolve_model(a.model), device=a.device, cuda_precision="fp16")
    doc["provenance"][a.worker] = life.provenance(cortex, a.device)
    sim = life.SimClock()
    clock.set(sim.now)
    names = [f"REF-{a.donor}"] if a.worker == "donor" else ["REF-MX", f"XFER-{a.donor}", "STACK", "STACK-h", "STACK-n"]
    try:
        for arm in names:
            if time.time() > a.deadline_at:
                doc["not_run"][arm] = "hard stop (wall)"
                write_json(paths(a)["combined"], doc)
                continue
            if arm.startswith(("XFER-", "STACK")):
                why = gate_mx(doc, a.life) or gate_donor(doc, a.life, a.donor)
                if why and not a.no_gate:
                    doc["not_run"][arm] = why
                    write_json(paths(a)["combined"], doc)
                    continue
            doc["arms"][arm] = run_arm(a, arm, cortex, L, U, sim, src)
            write_json(paths(a)["combined"], doc)
            write_json(os.path.join(a.out_dir, "arms", f"{a.donor}_{arm}_{a.life}_s{a.seed}.json"), doc["arms"][arm])
    finally:
        clock.set(None)


# ---------------------------------------------------------------------------------------------------------------- parent
def logit_diffs(a, doc: dict) -> dict:
    """S3c: max |difference| of the saved last-position logits, per pair."""
    import torch
    got = {arm: torch.load(os.path.join(a.out_dir, r["engage"]["logits"]), weights_only=True)
           for arm, r in doc["arms"].items()}
    x = f"XFER-{a.donor}"
    pairs = [(s, o) for s in ("STACK", "STACK-h", "STACK-n") for o in ("REF-MX", x)] + [(x, "REF-MX")]
    return {f"{p} vs {q}": float((got[p] - got[q]).abs().max()) for p, q in pairs if p in got and q in got}


def parser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--life", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--donor", default="R", choices=["R", "D"])
    ap.add_argument("--model", default="1.5b")
    ap.add_argument("--life-file", default=None)
    ap.add_argument("--data-root", default="brain_data")
    ap.add_argument("--out-dir", default="_scratch_st/res")
    ap.add_argument("--deadline-s", type=float, default=1800.0, help="per life wall stop (A2: raised from 900 for L-dev-05 probe times)")
    ap.add_argument("--deadline-at", type=float, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--sources", default=None, help="JSON file replacing the source homes (dry run)")
    ap.add_argument("--no-gate", action="store_true", help="dry run only: run every arm whatever the REF numbers say")
    ap.add_argument("--worker", default=None, choices=["donor", "mx"], help=argparse.SUPPRESS)
    return ap


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    a = parser().parse_args(argv)
    os.chdir(ROOT)
    a.life_file = a.life_file or f"_scratch_data/lives/{a.life}.json"
    a.out_dir = os.path.abspath(a.out_dir)
    if a.worker:
        return worker(a)
    t0 = time.time()
    src = sources(a.life, a.seed, a.sources)
    mx, don = home_counts(src["MX"]["home"]), home_counts(src[a.donor]["home"])
    doc = {"test": "st-stack-screen", "life_id": a.life, "seed": a.seed, "donor": a.donor, "device": a.device,
           "host": socket.gethostname(), "sources": src, "home_asserts": {"MX": mx, a.donor: don, "ok": mx == don},
           "provenance": {}, "arms": {}, "not_run": {}, "s3c": {}, "exit": {}}
    write_json(paths(a)["combined"], doc)
    deadline = time.time() + a.deadline_s
    rc_all = 0
    for group in ("donor", "mx"):
        if group == "donor" and not doc["home_asserts"]["ok"]:
            continue
        rc = subprocess.run([sys.executable, "-u", os.path.abspath(__file__), *argv, "--worker", group,
                             "--deadline-at", str(deadline)]).returncode
        doc = read_doc(a)
        doc["exit"][group] = rc
        write_json(paths(a)["combined"], doc)
        rc_all = rc_all or rc
    doc = read_doc(a)
    doc["s3c"] = logit_diffs(a, doc)
    doc["wall_s"] = round(time.time() - t0, 1)
    write_json(paths(a)["combined"], doc)
    print(f"[st {a.life}] wrote {paths(a)['combined']}: arms {list(doc['arms'])}, not run {doc['not_run']}, "
          f"wall {doc['wall_s']} s", flush=True)
    return rc_all


if __name__ == "__main__":
    sys.exit(main())
