"""A1-SRC Step 0 (12-24). Definitions: _scratch_mn/R2_SRC.md + R2_DESIGN.md (fixed before this was run). READ-ONLY on disk copies.
For each trunk (d1 old files + '?' appended, d1b fixed files) and each truncation D in 7/14/21/28/40: the store is truncated in memory,
the night's links are rebuilt by the brain's own night code (recall_schema.night_links), and every question is chosen twice from the
SAME rows and statistics: default (chooser.schema False) and SRC (chooser.schema True through HwqChooser.choose).
No reply is generated. Plus the identity cue "What's your name?" at every truncation."""
import json, os, shutil, socket, subprocess, sys, time
import torch
from brain import clock, recall_schema as RS
from brain.brain import Brain
from brain.eval import life, life_long as LL

LIFE = "_scratch_data/lives/L-dev-04.json"
SMOKE = os.environ.get("SRC_SMOKE")
TRUNKS = {"d1": "brain_data/_d1_L-dev-04_on_s42/trunk", "d1b": "brain_data/_d1b_L-dev-04_on_s42/trunk"}
if SMOKE:
    TRUNKS = {"smoke": SMOKE}
WORK = "_scratch_mn/work/src_step0"
OUT = os.environ.get("SRC_OUT", "_scratch_mn/r2_src_step0.json")
SEED, CP = 42, 40
IDENT = "What's your name?"


def run_trunk(name, trunk, cortex, L, res):
    cp = os.path.join(WORK, name)
    shutil.rmtree(cp, ignore_errors=True)
    shutil.copytree(trunk, cp)
    qs = LL.questions(L, CP, SEED, 0)
    ctx = LL.probe_ctx(L, qs, CP)
    sim = life.SimClock(); clock.set(sim.now); sim.to(life.day_start(CP) + 5 * 3600)
    b = Brain(cp, cortex=cortex, lock=True, **life.arm_kw("intact", {"sleep_seed": SEED, **({"recall_choice": "hwq_led", "recall_led_gain": 0.5} if SMOKE else {})}))
    hip, ch = b.hippocampus, b.hippocampus.choice
    full = list(hip.episodes)
    texts = [e.text for e in full]
    gold = {}
    for q in qs:
        it = ctx["cat"].get(q["item"]) if q["item"] else None
        tl = getattr(it, "telling", None) if it else None
        gold[q["qid"]] = [i for i, t in enumerate(texts) if tl and (t.strip() == f"User: {tl}".strip() or tl in t)]
    day_of = lambda t: int((t - life.day_start(1)) // 86400) + 1
    T = {"n_episodes": len(full), "ep_days": [day_of(e.created) for e in full], "ep_permanent": [bool(e.permanent) for e in full],
         "ep_text": texts, "gold": gold, "D": {}}
    cues = [(q["qid"], q["kind"], q["text"] if q["text"].strip().endswith("?") else q["text"] + "?") for q in qs] + [("IDENT", "identity", IDENT)]
    for D in (7, 14, 21, 28, 40):
        keep = [i for i, e in enumerate(full) if day_of(e.created) <= D]
        hip.episodes = [full[i] for i in keep]
        t0 = time.time()
        ch.schema, ch.stats.schema = False, None
        night = RS.night_links(ch, hip, b.base, D)               # the brain's own night code on this store
        nbi = RS.neighbours(ch.stats.schema, hip.episodes)       # {local idx: [local idx]}
        lived_loc = [k for k, e in enumerate(hip.episodes) if not e.permanent]
        rows = []
        for qid, kind, cue in cues:
            ch.schema = False
            j0, i0 = ch.choose(hip, b.base, cue, "User", ())
            ch.schema = True
            j1, i1 = ch.choose(hip, b.base, cue, "User", ())
            rec = ch._schema_last
            g = [keep.index(i) for i in gold.get(qid, []) if i in keep]   # gold as local indices
            rows.append({"qid": qid, "kind": kind, "text": cue, "gold": [keep[k] for k in g],
                         "def": None if j0 is None else keep[j0], "src": None if j1 is None else keep[j1],
                         "def_perm": None if j0 is None else bool(hip.episodes[j0].permanent),
                         "src_perm": None if j1 is None else bool(hip.episodes[j1].permanent),
                         "argmax": None if i0.get("argmax") is None else keep[i0["argmax"]],
                         "G": [keep[k] for k in (i0.get("near_idx") or [])], "z": i0.get("z"), "why": i0.get("why"),
                         "engaged": bool(rec and rec["engaged"]), "stage_why": rec and rec["why"], "n_links": rec and rec["n_links"],
                         "S": rec and rec["S"], "C": rec and rec["C"], "moved": bool(rec and rec["moved"]),
                         "S_idx": [keep[k] for k in (nbi.get(i0["argmax"], []) + [i0["argmax"]])] if i0.get("argmax") is not None and nbi.get(i0["argmax"]) else [],
                         "src_near": rec and rec.get("near")})
        ch.schema, ch.stats.schema = False, None
        T["D"][f"D{D}"] = {"n_ep": len(keep), "n_lived": len(lived_loc), "night": night, "rows": rows, "seconds": round(time.time() - t0, 1)}
        print(name, f"D{D}", "ep", len(keep), "links", night.get("n_with_link"), "/", len(lived_loc),
              "moved", sum(r["moved"] for r in rows), f"{time.time() - t0:.0f}s", flush=True)
        res["trunks"][name] = T
        json.dump(res, open(OUT, "w"), indent=1, default=str)
    hip.episodes = full
    b.release(); shutil.rmtree(cp, ignore_errors=True)


def main():
    os.makedirs(WORK, exist_ok=True)
    from brain.cortex import Cortex, resolve_model
    cortex = Cortex(model_path=resolve_model("0.1b"), device="cpu") if SMOKE else Cortex(model_path=resolve_model("1.5b"), device="cuda", cuda_precision="fp16")
    L = LL.load_life(LIFE)
    res = {"host": socket.gethostname(), "gpu": "cpu-smoke" if SMOKE else torch.cuda.get_device_name(0),
           "git": subprocess.getoutput("git rev-parse HEAD"), "life_sha256": L.get("_sha256"), "trunks": {}}
    for name, trunk in TRUNKS.items():
        run_trunk(name, trunk, cortex, L, res)
    ref = {} if SMOKE else {r["qid"]: r["recall_choice"]["chosen"] for r in
           [x for x in json.load(open("_scratch_mn/probe_collapse.json"))["variants"] if x["name"] == "V1"][0]["rows"]}
    if "d1" in res["trunks"]:
        rows = res["trunks"]["d1"]["D"]["D40"]["rows"]
        mm = [(r["qid"], r["def"], ref.get(r["qid"])) for r in rows if r["qid"] != "IDENT" and r["def"] != ref.get(r["qid"])]
        res["parity"] = {"match": 50 - len(mm), "n": 50, "mismatch": mm}
        print("parity", res["parity"]["match"], "/ 50", flush=True)
    json.dump(res, open(OUT, "w"), indent=1, default=str)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
