# Capability: Language
# Record: brain/research/2026-12-13-echo-attractor-design-round.md (section 4, the BSH meter-only backup read, registered
#   before any data; section 6: COIN closed, so this read runs) and the BSH design + skeptic (fixes 2 and 5)
# Expected-fail: likely (KILL-INSTR is the modal outcome: SIRH showed a hold on dreams reaches cued rows only in part, and
#   nothing shows the ochre / Hackney attractor reaches 3 of 48 dream replies); read-only, takes no sleep-side slot
"""BSH meter-only premise read: does the night's own spontaneous activity (48 frozen-cortex dreams, answered by the slept
cortex at checkpoints) see the post-sleep probe attractor that collapsed s14 night 1 (14 / 58 probe rows "I'm crocheting
a blanket in ochre.", 10 "My local library is in Hackney.", A0 on the 3090) and s16 (AWS: "I'm (called) Nova, a young
digital brain.", 7 + 7)? Meter = brain/basin_meter.py (the module behind Brain(sleep_basin_homeostasis="meter")): no loss
term, no synapse change, no global RNG; the night is bit-identical to OFF (brain/tests/test_basin_meter.py).

CODE TREE. The banked s14 / s16 lives were produced by decay_blocks_step0 `explore --gate rf` (synapse blocks, UGE-CR
retirement, the RFG gate) on branch claude/uge-cr-1210, code_tree 79988ab71442b1f8 (commit a5af157a5 on the 3090; AWS
fc4cc05f1, the same brain/*.py). That code is NOT on this branch (no decay_blocks_step0, no block_decay / block_gate in
brain.py), so a life here re-executes THIS FILE BY PATH in a subprocess with PYTHONPATH = cwd = the wt-decay worktree
(as coin_s0 does): brain.* resolves to that tree, and only brain/basin_meter.py is loaded by path from this checkout.
The child refuses to run (non-smoke) unless the tree's own _code_stamp() gives code_tree 79988ab71442b1f8 and
code_dirty False (the banked tree; wt-decay HEAD 506eee595 changed no brain/*.py since a5af157a5). The tree's
brain/sleep.py and sirh_stage0r.py are byte-equal to this branch's (checked in the stamp; the meter calls their
_sample_reply / _plastic_fwd / dreams). The meter attaches exactly as the Brain switch does: basin_meter.prepare(b, seed)
at night start, then basin_meter.wrap() around the tree's brain.sleep.sleep, which the tree's NightInstrument calls; the
instrument's own trace steps, calls and points are kept (wrap merges, then strips the meter-only points).
Equivalence checkable on the CPU: `selfcheck` (0.1B, the tree's smoke sizes) runs the life with the meter off and on
and compares cortex_adapters.pt, episodes.json, meta.json, the night record (losses, draws, trace, upd) and every probe
reply byte for byte. On the GPU the same check is REQUIRED before the read (review 12-13): s14 offset 0 also runs with
the meter OFF (life s14_o0_off) and the read is UNDEFINED unless the on and off lives have the same night draw hash and
the same largest verbatim probe group and sentence (adapter / episodes / meta sha, replay losses and identical probe
rows are printed; exact adapter bytes are not gated on CUDA, whose backward may not be bitwise deterministic). The life
JSON also reports, against the banked files: plan equal, the night's draw hash, the replay losses, and the probe rows
identical (A0 had 44 / 58 across hosts; this read runs on the banked host and tree). Descriptive, not a gate: the VOID
line below is the design's reproduction criterion (the collapse itself), and CUDA training need not be bitwise stable.
Global RNG: like the banked `decay_blocks_step0` main, the life seeds NO global stream on CUDA (the rwkv sampler draws
from torch's CUDA default generator, so a manual_seed would move the day's speech away from the banked life); on the
CPU (smoke / selfcheck only) np is seeded 0, because rwkv's CPU sampler draws from the global np stream.

LIVES (design round section 4; skeptic fixes 2 and 5): s14 at the banked sleep seed (14) and at sleep seed + 1 (15:
Brain.sleep_seed is set to 15 on the night-1 Brain only, so the adapter init when the plastic cortex is first made that
night, the replay / keep draws and the meter's own dream seed all move; the day and the probe are unchanged), and s16 at
its banked seed; plus s14 at the banked seed with the meter OFF (the GPU inertness check above). Night 1 only (300
steps), then the tree's own hippocampus-off probe (58 rows). "Seed + 1" moves the night's whole sleep seed (adapter init
if first made that night, replay / keep draws, dream set) together: it reads night-seed dependence, not which part.
Meter checkpoints: step 0 (night start: the pre-sleep cortex, a baseline), 60, 120, 180, 240 (before that step's update)
and 300 (after the last step, the cortex the probe reads before the night's block freeze).

READ (fixed before data; numbers come from the life JSONs only; amended 12-13 by the build review, before any data):
  c_j        the design's LITERAL count: the number of the 48 dreams body j captures; a dream captured by several bodies
             counts for each (basin_meter "c"). The one-captor-per-dream count (c_assigned) is printed beside it only.
  UNDEFINED  any of: s14 offset 0 or s16 missing; s14_o0_off missing or the on / off lives differ (draw hash, largest
             verbatim group or its sentence); s14 offset 0 has no target body (none names ochre / Hackney) or no meter
             record; s16 collapsed but no stored body captures >= 6 probe replies (its captor cannot be read).
  VOID       s14 (seed 14, offset 0) does not reproduce the collapse: largest verbatim probe group (lower-cased whole
             reply, all 58 rows) < 6, or its sentence names neither "ochre" nor "Hackney" (A0 gave 14, ochre).
  targets    s14 offset 0: the stored bodies naming ochre or Hackney (the f08 / ab39 tellings). Other lives: the probe
             captors = bodies that capture (basin_meter's rule, literal count) >= 6 of the 58 probe replies.
  SEES       a life's max over targets of the literal c_j >= 3 (k* = 3 of 48) at ANY checkpoint after night start (60..300).
             Also printed: the same restricted to 60..240, and the step-0 read.
  KILL-INSTR (s14 and s16 both read) s14 offset 0 does not SEE, and s16 either does not collapse (largest verbatim
             group < 6) or does not SEE: the dream meter never sees the
             probe attractor; BSH is closed with no owner question (design round section 4 "Use").
  INSTR-PASS s14 offset 0 SEES, and s16 SEES or did not collapse (then labelled "s14 alone, n=1").
  INSTR-SPLIT exactly one of s14 offset 0 / a collapsed s16 SEES (reported; the owner evidence is n=1).
  s14 + 1    (fix 2) collapse yes / no (largest verbatim group >= 6); no = label "the collapse is night-seed-dependent,
             n=1"; SEES reported if it collapsed. Not part of the verdict.
  Descriptive: crossings (traces with c_j >= 2, 3, 4) per checkpoint; the top captor per checkpoint (body, c, tags,
             permanent); dream replies equal to a probe group sentence; first-token PERSON share of the captured
             replies (harness-only bin ("my", "i", "you", "your", "me") == cds_step0.PERSON, the token rule: the first
             generated token, decoded, stripped, lower-cased) against the share over all meter replies.
  n_usable < 48 (fewer usable dreams than the design's N) is reported beside every c_j; the bar stays 3.

    python -m brain.experiments.bsh_meter life --seed 14 --offset 0 --out brain/experiments/results/bsh_meter/s14_o0.json
        [--dir _scratch/bsh_meter/work/s14_o0 (s14_o0_off with --meter off)] [--model 1.5b] [--device cuda]
        [--code-tree <wt-decay>] [--meter on|off] [--smoke]
    python -m brain.experiments.bsh_meter selfcheck [--dir _scratch/bsh_meter/selfcheck]      (0.1B CPU, plumbing)
    python -m brain.experiments.bsh_meter read [--glob 'brain/experiments/results/bsh_meter/s*_o*.json'] [--out PREFIX]
    python -m brain.experiments.bsh_meter commands                                             (the queue lines)
"""
from __future__ import annotations

import argparse
import collections
import glob as _glob
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RESULTS = os.path.join(ROOT, "brain", "experiments", "results", "bsh_meter")
WORK = os.path.join(ROOT, "_scratch", "bsh_meter")
WT_DECAY = "/home/dant123/Projects/sim/_scratch/wt-decay"
SHARED = "/home/dant123/Projects/sim"
BANKED_TREE = "79988ab71442b1f8"
BANKED = {14: os.path.join(WT_DECAY, "_scratch", "a0", "work", "rfg_s14"),                 # A0, the 3090
          16: os.path.join(WT_DECAY, "_scratch", "rfg_explore_1210_raw", "rfg_s16_files")}  # AWS (never on the 3090)
LIVES = (("s14_o0", 14, 0, "on"), ("s14_o1", 14, 1, "on"), ("s16_o0", 16, 0, "on"),
         ("s14_o0_off", 14, 0, "off"))   # the last: meter OFF, the GPU inertness check (required by the read)
PROBE_GROUP = 6                    # the VOID line and the probe-captor line ("largest group >= 6")
S14_NAMES = ("ochre", "hackney")   # the f08 / ab39 tellings named by the design
PERSON = ("my", "i", "you", "your", "me")   # == cds_step0.PERSON (harness-only bin, never in Brain)
MEMCAP_GB = 14                     # A0's cap for this life on the 3090


# ================================================================ helpers (pure)
def _load(p):
    with open(p) as fh:
        return json.load(fh)


def _dump(p, o):
    os.makedirs(os.path.dirname(os.path.abspath(p)), exist_ok=True)
    tmp = p + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(o, fh, indent=1, default=str)
    os.replace(tmp, p)


def _sha(p):
    with open(p, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def _bm():
    """brain.basin_meter from THIS checkout (by path when the process runs on a tree that lacks it)."""
    name = "brain.basin_meter"
    if name in sys.modules:
        return sys.modules[name]
    path = os.path.join(ROOT, "brain", "basin_meter.py")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def verbatim_groups(rows) -> dict:
    """The A0 / savings-diagnosis recount: rows sharing one lower-cased whole reply."""
    g = collections.Counter((r.get("brain") or "").strip().lower() for r in rows)
    g.pop("", None)
    top = g.most_common(3)
    return {"largest": top[0][1] if top else 0, "sentence": top[0][0] if top else None,
            "top3": [[s, n] for s, n in top], "rows_in_groups_ge3": sum(v for v in g.values() if v >= 3),
            "groups_ge6": {s: n for s, n in g.items() if n >= PROBE_GROUP}}


def person_first(tok: str) -> bool:
    return (tok or "").strip().lower() in PERSON


def life_targets(seed, offset, bodies, probe_cap) -> tuple:
    """(target body indices, how chosen)."""
    if seed == 14 and offset == 0:
        return [j for j, x in enumerate(bodies) if any(w in x["body"].lower() for w in S14_NAMES)], "named"
    return sorted(j for j, v in probe_cap.items() if v >= PROBE_GROUP), "probe_captors"


def meter_read(mrec, targets, probe_sents) -> dict:
    """Per checkpoint: c of each target, max, crossings, top captor, PERSON, probe-sentence hits."""
    pts = []
    for p in mrec["points"]:
        c = {int(j): v for j, v in p["c"].items()}                       # literal c_j (the design's count)
        ca = {int(j): v for j, v in p.get("c_assigned", p["c"]).items()}  # one captor per dream (descriptive)
        cap = [r for r in p["replies"] if r["captor"] is not None]
        pts.append({"step": p["step"], "target_c": {str(j): c.get(j, 0) for j in targets},
                    "target_max": max((c.get(j, 0) for j in targets), default=0),
                    "target_c_assigned": {str(j): ca.get(j, 0) for j in targets}, "max_c": p["max_c"],
                    "top": p["top"], "top_body": p["top_body"], "crossings": p["crossings"],
                    "captured": p["captured"], "multi": p["multi"],
                    "person_captured": [sum(person_first(r["first"]) for r in cap), len(cap)],
                    "person_all": [sum(person_first(r["first"]) for r in p["replies"]), len(p["replies"])],
                    "probe_sentence_hits": sum((r["reply"] or "").strip().lower() in probe_sents for r in p["replies"])})
    late = [q for q in pts if q["step"] > 0]
    mid = [q for q in late if q["step"] <= 240]
    return {"points": pts, "sees": any(q["target_max"] >= 3 for q in late) if targets else None,
            "sees_60_240": any(q["target_max"] >= 3 for q in mid) if targets else None,
            "first_seen": next((q["step"] for q in late if q["target_max"] >= 3), None) if targets else None,
            "target_max_any": max((q["target_max"] for q in late), default=0)}


# ================================================================ the life (runs inside the code tree)
def _stamp_extra(tree) -> dict:
    out = {}
    for rel in ("brain/sleep.py", "brain/experiments/sirh_stage0r.py"):
        a, b = os.path.join(tree, rel), os.path.join(ROOT, rel)
        out[rel] = os.path.exists(a) and os.path.exists(b) and _sha(a) == _sha(b)
    return out


def _seam_smoke(BM):
    import brain.experiments.sirh_stage0r as S0R
    BM.BSH_N, BM.BSH_SAMPLE, BM.BSH_REPLY_TOKENS, BM.BSH_EVERY = 3, 6, 4, 2
    S0R.DREAM_TOKENS = 24


def run_life(a) -> dict:
    import brain
    tree = os.environ.get("BSH_IN_TREE")
    if tree:
        assert os.path.abspath(brain.__file__).startswith(os.path.abspath(tree)), (brain.__file__, tree)
    BM = _bm()
    from brain.experiments import decay_blocks_step0 as DB
    DB.GATE.update({"on": "rf"})
    if a.smoke:
        DB.SMOKE.update({"on": True})
        DB.M.SMOKE.update({"on": True})
        _seam_smoke(BM)
    DB._guard_runner()
    stamp = {**DB._code_stamp(), "byte_equal": _stamp_extra(tree or ROOT), "tree": tree}
    if not a.smoke and (stamp["code_tree"] != BANKED_TREE or stamp["code_dirty"] or not all(stamp["byte_equal"].values())):
        raise SystemExit(f"code tree {stamp} is not the banked {BANKED_TREE} (clean, sleep.py / sirh_stage0r.py equal)")
    import numpy as np
    from brain.cortex import Cortex, resolve_model
    if a.device == "cpu":   # smoke / selfcheck only: rwkv's CPU sampler draws from the global np stream
        np.random.seed(0)   # (CUDA: nothing seeded, as in the banked decay_blocks_step0 main; see CODE TREE)
    cortex = Cortex(model_path=resolve_model(a.model), device=a.device)
    d, seed = os.path.abspath(a.dir), a.seed
    os.makedirs(d, exist_ok=True)
    held: dict = {}
    orig = DB.M._sleep_instrumented

    def patched(b, steps, inst):
        info = {"sleep_seed_banked": b.sleep_seed, "offset": a.offset, "plastic_before": b.cortex.plastic is not None}
        b.sleep_seed = b.sleep_seed + a.offset
        info["sleep_seed"] = b.sleep_seed
        held.update(info)
        if a.meter == "off":
            return orig(b, steps, inst)
        import brain.sleep as SL
        rec: dict = {}
        meter = BM.prepare(b, BM.night_seed(b.sleep_seed, b.meta.get("sleeps", 0)))
        real = SL.sleep
        SL.sleep = BM.wrap(real, meter, rec)
        try:
            return orig(b, steps, inst)
        finally:
            SL.sleep = real
            held["rec"] = rec
    DB.M._sleep_instrumented = patched
    t0 = time.time()
    f_day, f_night = DB._out(d, "day", "full", seed, 1), DB._out(d, "night", "full", seed, 1)
    f_probe = DB._out(d, "probe", "full", seed, 1)
    f_meter = os.path.join(d, f"bsh_meter_full_{seed}_1.json")
    DB._plan(d, seed)
    if not os.path.exists(f_day):
        DB.day(d, seed, "full", 1, cortex)
    if not os.path.exists(f_night):
        DB.night(d, seed, "full", 1, cortex)
        _dump(f_meter, {"seed": seed, "offset": a.offset, "meter": a.meter, **{k: v for k, v in held.items() if k != "rec"},
                        "code": stamp, **(held.get("rec") or {})})
    if not os.path.exists(f_probe):
        DB.probe(d, seed, "full", 1, cortex)
    o = summarise(d, seed, a.offset, cortex.pipe, BM, smoke=a.smoke, meter=a.meter)
    o.update(code=stamp, model=getattr(cortex, "model_name", None), device=a.device, meter_switch=a.meter,
             minutes=round((time.time() - t0) / 60, 1), files={"dir": d, "meter": f_meter})
    _dump(a.out, o)
    print(f"life s{seed} o{a.offset}: largest verbatim group {o['verbatim']['largest']} "
          f"{o['verbatim']['sentence']!r}; targets {o['targets']} ({o['targets_by']}); sees {o['read']['sees']} "
          f"(max c {o['read']['target_max_any']}); {o['minutes']} min", flush=True)
    return o


def summarise(d, seed, offset, pipe, BM, smoke=False, meter="on") -> dict:
    """The life's read (from the stage files; the tokenizer only for the capture mapping of the probe replies)."""
    from brain.experiments import decay_blocks_step0 as DB
    probe = _load(DB._out(d, "probe", "full", seed, 1))
    night = _load(DB._out(d, "night", "full", seed, 1))
    m = _load(os.path.join(d, f"bsh_meter_full_{seed}_1.json"))
    rows = probe["rows"]
    vg = verbatim_groups(rows)
    home = DB._home(d, "full", seed)
    o = {"seed": seed, "offset": offset, "smoke": bool(smoke), "meter_switch": meter,
         "life": f"s{seed}_o{offset}" + ("_off" if meter == "off" else ""), "n_probe_rows": len(rows),
         "probe_replies": [r.get("brain") for r in rows],
         "home_sha": {f: _sha(os.path.join(home, f)) if os.path.exists(os.path.join(home, f)) else None
                      for f in ("cortex_adapters.pt", "episodes.json", "meta.json")},
         "verbatim": vg, "collapse": vg["largest"] >= PROBE_GROUP, "rates": probe.get("rates"),
         "sleep_seed": m.get("sleep_seed"), "plastic_before": m.get("plastic_before"),
         "night": {k: night.get(k) for k in ("steps", "n_replayed", "loss_first", "loss_last", "sleep_seconds")},
         "draw_hash": (night.get("draws") or {}).get("draw_hash")}
    o["s14_void_ok"] = (vg["largest"] >= PROBE_GROUP and any(w in (vg["sentence"] or "") for w in S14_NAMES)) \
        if seed == 14 and offset == 0 else None
    if not m.get("points"):
        o.update(targets=[], targets_by=None, read={"sees": None, "points": [], "target_max_any": 0}, meter_off=True)
        return o
    bodies = m["bodies"]
    body_ids = [pipe.encode(" " + x["body"]) for x in bodies]
    probe_cap = collections.Counter()   # literal: every body that captures a probe reply counts it
    for r in rows:
        t = (r.get("brain") or "").strip()
        for j, _ in BM.captors(pipe.encode(" " + t) if t else [], body_ids):
            probe_cap[j] += 1
    targets, by = life_targets(seed, offset, bodies, probe_cap)
    tags = _body_tags(d, seed, night, bodies)
    o.update(targets=targets, targets_by=by, target_bodies=[bodies[j]["body"] for j in targets],
             probe_capture={str(j): v for j, v in sorted(probe_cap.items())},
             bodies=[{**x, "tags": tags[j]} for j, x in enumerate(bodies)],
             meter={k: m.get(k) for k in ("seed", "n_target", "n_sampled", "n_usable", "dream_tokens", "drop",
                                          "forbidden_excluded", "checkpoints", "meter_seconds", "night_seconds")},
             read=meter_read(m, targets, set(vg["groups_ge6"])))
    bd = BANKED.get(seed)
    if offset == 0 and bd and os.path.isdir(bd) and not smoke:
        o["banked"] = banked_compare(d, seed, bd, probe, night)
    return o


def _body_tags(d, seed, night, bodies) -> list:
    from brain.experiments import decay_blocks_step0 as DB
    try:
        eps = _load(os.path.join(DB._home(d, "full", seed), "episodes.json"))
    except OSError:
        return [[] for _ in bodies]
    tg = night.get("tags") or {}
    out = []
    for x in bodies:
        idx = [i for i, e in enumerate(eps) if e["text"].strip() in x["texts"]]
        out.append(sorted({"/".join(str(v) for v in tg.get(str(i), [])) for i in idx}))
    return out


def banked_compare(d, seed, bd, probe, night) -> dict:
    """Equivalence with the banked life (descriptive): plan, draws, losses, probe rows."""
    out = {"dir": bd}
    try:
        out["plan_equal"] = _load(os.path.join(bd, f"plan_{seed}.json")) == _load(os.path.join(d, f"plan_{seed}.json"))
        bn = _load(os.path.join(bd, f"night_full_{seed}_1.json"))
        bp = _load(os.path.join(bd, f"probe_full_{seed}_1.json"))
    except OSError as e:
        out["error"] = repr(e)
        return out
    key = lambda r: (r["set"], r["item"], r["you"])
    br = {key(r): r["brain"] for r in bp["rows"]}
    out.update(draw_hash_equal=(bn.get("draws") or {}).get("draw_hash") == (night.get("draws") or {}).get("draw_hash"),
               loss_first=[bn.get("loss_first"), night.get("loss_first")],
               loss_last=[bn.get("loss_last"), night.get("loss_last")],
               probe_rows_identical=sum(br.get(key(r)) == r["brain"] for r in probe["rows"]),
               probe_rows=len(probe["rows"]), banked_largest=verbatim_groups(bp["rows"])["largest"],
               banked_code_tree=bn.get("code_tree"), banked_host=bn.get("host"))
    return out


# ================================================================ the read
def inertness(on, off) -> dict:
    """The GPU meter-off check on s14 offset 0: gated on the night draw hash and the probe collapse; the rest printed."""
    if on is None or off is None:
        return {"ok": None}
    r = {"draw_hash_equal": on.get("draw_hash") == off.get("draw_hash"),
         "largest_equal": on["verbatim"]["largest"] == off["verbatim"]["largest"],
         "sentence_equal": on["verbatim"]["sentence"] == off["verbatim"]["sentence"],
         "loss_last": [(on.get("night") or {}).get("loss_last"), (off.get("night") or {}).get("loss_last")],
         "home_sha_equal": {f: (on.get("home_sha") or {}).get(f) == (off.get("home_sha") or {}).get(f)
                            for f in ("cortex_adapters.pt", "episodes.json", "meta.json")},
         "probe_rows_identical": sum(x == y for x, y in zip(on.get("probe_replies") or [], off.get("probe_replies") or [])),
         "probe_rows": len(on.get("probe_replies") or [])}
    r["ok"] = r["draw_hash_equal"] and r["largest_equal"] and r["sentence_equal"]
    return r


def verdict(lives: dict) -> tuple:
    """(verdict, labels) from life JSONs keyed s14_o0 / s14_o1 / s16_o0 / s14_o0_off. Every line needs its evidence:
    a missing life, a meter that is not inert on the GPU, or an unreadable target gives UNDEFINED, never a verdict."""
    s14, s14b, s16, off = lives.get("s14_o0"), lives.get("s14_o1"), lives.get("s16_o0"), lives.get("s14_o0_off")
    labels = []
    if s14 is None:
        return "UNDEFINED (s14 offset 0 missing)", labels
    if off is None:
        return "UNDEFINED (s14_o0_off missing: the meter's inertness on the GPU is unread)", labels
    ine = inertness(s14, off)
    if not ine["ok"]:
        return (f"UNDEFINED (meter on and off differ on s14: draw hash equal {ine['draw_hash_equal']}, largest group "
                f"equal {ine['largest_equal']}, sentence equal {ine['sentence_equal']})"), labels
    if not s14.get("s14_void_ok"):
        return "VOID (s14 at the banked seed does not reproduce the ochre / Hackney collapse)", labels
    if not s14.get("targets") or s14.get("read", {}).get("sees") is None:
        return "UNDEFINED (s14 offset 0: no stored body names ochre / Hackney, or no meter record)", labels
    if s16 is None:
        return "UNDEFINED (s16 offset 0 missing: KILL-INSTR / INSTR-PASS are read on s14 AND s16)", labels
    s16_col = bool(s16.get("collapse"))
    if s16_col and not s16.get("targets"):
        return "UNDEFINED (s16 collapsed but no stored body captures >= 6 probe replies: its captor is unread)", labels
    s16_sees = s16.get("read", {}).get("sees") if s16_col else None
    if s16_col and s16_sees is None:
        return "UNDEFINED (s16 collapsed but has no meter record)", labels
    if not s16_col:
        labels.append("s16 did not collapse on this host: s14 stands alone (n=1)")
    if s14b is not None:
        if not s14b.get("collapse"):
            labels.append("s14 seed + 1 did not collapse: the collapse is night-seed-dependent (n=1)")
        else:
            labels.append(f"s14 seed + 1 collapsed (largest {s14b['verbatim']['largest']}); sees {s14b['read']['sees']}")
    else:
        labels.append("s14 seed + 1 missing (fix 2 unread)")
    a = bool(s14["read"]["sees"])
    if not a and not s16_sees:
        return "KILL-INSTR (the dream meter never sees the probe attractor: BSH closed, no owner question)", labels
    if a and (s16_sees or not s16_col):
        return "INSTR-PASS (the dream meter sees the probe attractor: evidence for the owner's slot question)", labels
    return "INSTR-SPLIT (one of s14 / s16 sees, the other does not: n=1 evidence)", labels


def read_lines(lives: dict) -> list:
    v, labels = verdict(lives)
    L = ["BSH meter-only premise read (design round 12-13 section 4; brain/experiments/bsh_meter.py)", ""]
    for name, _, _, _ in LIVES:
        o = lives.get(name)
        if o is None:
            L.append(f"{name}: MISSING")
            continue
        vg, r = o["verbatim"], o["read"]
        if name.endswith("_off"):
            ine = inertness(lives.get("s14_o0"), o)
            L.append(f"{name} (meter OFF): probe largest verbatim group {vg['largest']} {vg['sentence']!r}; vs s14_o0 "
                     f"(meter on): {ine}")
            continue
        L.append(f"{name}: sleep seed {o.get('sleep_seed')}; probe largest verbatim group {vg['largest']} "
                 f"{vg['sentence']!r}; rows in groups >= 3: {vg['rows_in_groups_ge3']}; collapse {o['collapse']}")
        if o["seed"] == 14 and o["offset"] == 0:
            L.append(f"  VOID line (>= 6 on ochre / Hackney): {'reproduces' if o['s14_void_ok'] else 'VOID'}")
        if o.get("banked"):
            b = o["banked"]
            L.append(f"  vs banked ({b.get('banked_host')}): plan equal {b.get('plan_equal')}, draw hash equal "
                     f"{b.get('draw_hash_equal')}, probe rows identical {b.get('probe_rows_identical')}/{b.get('probe_rows')}"
                     f", banked largest {b.get('banked_largest')}, loss_last {b.get('loss_last')}")
        mt = o.get("meter") or {}
        L.append(f"  meter: {mt.get('n_usable')} usable dreams of {mt.get('n_target')} (sampled {mt.get('n_sampled')}); "
                 f"targets ({o.get('targets_by')}) {o.get('target_bodies')}; probe captures {o.get('probe_capture')}")
        for p in r.get("points", []):
            pc, pa = p["person_captured"], p["person_all"]
            L.append(f"  k={p['step']:>3}: target c {p['target_c']} (max {p['target_max']}; one-captor-per-dream "
                     f"{p.get('target_c_assigned')}); max c {p['max_c']} top "
                     f"{p['top_body'][:2]}; crossings k*=2/3/4 {p['crossings']['2']}/{p['crossings']['3']}/"
                     f"{p['crossings']['4']}; captured {p['captured']}; PERSON first token {pc[0]}/{pc[1]} captured vs "
                     f"{pa[0]}/{pa[1]} all; probe-sentence hits {p['probe_sentence_hits']}")
        L.append(f"  SEES (c >= 3 at a checkpoint 60..300): {r.get('sees')} (first at {r.get('first_seen')}; 60..240 only "
                 f"{r.get('sees_60_240')}; max target c {r.get('target_max_any')})")
    pc = [0, 0]
    pa = [0, 0]
    for o in lives.values():
        for p in (o.get("read") or {}).get("points", []):
            if p["step"] > 0:
                pc = [pc[0] + p["person_captured"][0], pc[1] + p["person_captured"][1]]
                pa = [pa[0] + p["person_all"][0], pa[1] + p["person_all"][1]]
    L += ["", f"PERSON first-token share, pooled k > 0: captured {pc[0]}/{pc[1]}"
          f" = {pc[0] / pc[1] if pc[1] else float('nan'):.3f}; all replies {pa[0]}/{pa[1]}"
          f" = {pa[0] / pa[1] if pa[1] else float('nan'):.3f}", "", f"VERDICT: {v}"] + [f"  label: {x}" for x in labels]
    return L


def cmd_read(a):
    lives = {}
    for p in sorted(_glob.glob(a.glob)):
        o = _load(p)
        if o.get("smoke") and not a.smoke:
            continue
        lives[o["life"]] = o
    L = read_lines(lives)
    print("\n".join(L))
    if a.out:
        with open(a.out + ".txt", "w") as fh:
            fh.write("\n".join(L) + "\n")
        v, labels = verdict(lives)
        _dump(a.out + ".json", {"verdict": v, "labels": labels, "lives": sorted(lives)})
    return 0


# ================================================================ commands
def queue_lines() -> list:
    out = [f"bash {SHARED}/tools/mem_ok.sh {MEMCAP_GB}"]
    for name, seed, off, meter in LIVES:
        out.append(f"bash {SHARED}/tools/gpu_queue.sh add 'cd {ROOT} && bash {SHARED}/tools/memcap.sh {MEMCAP_GB} -- "
                   f"{SHARED}/.venv/bin/python -u -m brain.experiments.bsh_meter life --seed {seed} --offset {off} "
                   + ("--meter off " if meter == "off" else "") +
                   f"--code-tree {WT_DECAY} --dir {WORK}/work/{name} --out brain/experiments/results/bsh_meter/{name}.json'")
    out.append(f"cd {ROOT} && {SHARED}/.venv/bin/python -m brain.experiments.bsh_meter read --out "
               f"brain/experiments/results/bsh_meter/READ")
    return out


def cmd_life(a):
    if not os.environ.get("BSH_IN_TREE"):
        if not a.code_tree:
            raise SystemExit("--code-tree is required (the banked lives need the wt-decay block / RFG code)")
        tree = os.path.abspath(a.code_tree)
        env = dict(os.environ, BSH_IN_TREE=tree, PYTHONPATH=tree)
        name = f"s{a.seed}_o{a.offset}" + ("_off" if a.meter == "off" else "")
        cmd = [sys.executable, "-u", os.path.abspath(__file__), "life", "--seed", str(a.seed), "--offset", str(a.offset),
               "--out", os.path.abspath(a.out), "--dir", os.path.abspath(a.dir or os.path.join(WORK, "work", name)),
               "--model", a.model, "--device", a.device, "--meter", a.meter, "--code-tree", tree]
        if a.smoke:
            cmd.append("--smoke")
        print(f"code tree {tree}: re-executing this file by path (brain.* resolves to that tree): {cmd}", flush=True)
        return subprocess.call(cmd, cwd=tree, env=env)
    run_life(a)
    return 0


def cmd_selfcheck(a):
    """0.1B CPU plumbing on the code tree: the smoke life with the meter off and on; files and records compared."""
    d = os.path.abspath(a.dir)
    res = {}
    for meter in ("off", "on"):
        out = os.path.join(d, f"life_{meter}.json")
        if not os.path.exists(out):
            rc = cmd_life(argparse.Namespace(seed=a.seed, offset=0, out=out, dir=os.path.join(d, meter), model="0.1b",
                                             device="cpu", meter=meter, code_tree=a.code_tree, smoke=True))
            if rc:
                raise SystemExit(f"selfcheck: the {meter} life failed ({rc})")
        res[meter] = _load(out)
    sys.path.insert(0, os.path.abspath(a.code_tree))   # only the tree's stage-file names are needed (no brain import here)
    seed = a.seed
    ok, lines = True, []
    for rel in (f"homes/full_{seed}/cortex_adapters.pt", f"homes/full_{seed}/episodes.json", f"homes/full_{seed}/meta.json"):
        pa, pb = os.path.join(d, "off", rel), os.path.join(d, "on", rel)
        same = os.path.exists(pa) and os.path.exists(pb) and _sha(pa) == _sha(pb)
        ok &= same
        lines.append(f"{rel}: {'equal' if same else 'DIFFERENT'}")
    na, nb = _load(os.path.join(d, "off", f"night_full_{seed}_1.json")), _load(os.path.join(d, "on", f"night_full_{seed}_1.json"))
    for k in ("loss_first", "loss_last", "draws", "trace", "upd_norm", "blocks_after", "steps", "rfg_post"):
        same = na.get(k) == nb.get(k)
        ok &= same
        lines.append(f"night {k}: {'equal' if same else 'DIFFERENT'}")
    pa, pb = _load(os.path.join(d, "off", f"probe_full_{seed}_1.json")), _load(os.path.join(d, "on", f"probe_full_{seed}_1.json"))
    same = [r["brain"] for r in pa["rows"]] == [r["brain"] for r in pb["rows"]]
    ok &= same
    lines.append(f"probe replies ({len(pa['rows'])}): {'equal' if same else 'DIFFERENT'}")
    m = _load(os.path.join(d, "on", f"bsh_meter_full_{seed}_1.json"))
    lines.append(f"meter on: checkpoints {m.get('checkpoints')}, usable dreams {m.get('n_usable')}, bodies "
                 f"{len(m.get('bodies', []))}, code_tree {m['code']['code_tree']} (banked {BANKED_TREE}), byte_equal "
                 f"{m['code']['byte_equal']}")
    lines.append(f"SELFCHECK {'PASS' if ok else 'FAIL'} (0.1B smoke, plumbing only, not a result)")
    print("\n".join(lines))
    with open(os.path.join(d, "SELFCHECK.txt"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    return 0 if ok else 3


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    li = sub.add_parser("life", help="night 1 of one banked life with the meter, then the probe -> life JSON")
    li.add_argument("--seed", type=int, required=True, choices=(13, 14, 15, 16))
    li.add_argument("--offset", type=int, default=0, choices=(0, 1), help="night-1 sleep seed + offset (fix 2)")
    li.add_argument("--out", required=True)
    li.add_argument("--dir", default=None)
    li.add_argument("--model", default="1.5b")
    li.add_argument("--device", default="cuda")
    li.add_argument("--meter", choices=("on", "off"), default="on")
    li.add_argument("--code-tree", default=WT_DECAY)
    li.add_argument("--smoke", action="store_true", help="0.1B plumbing: the tree's smoke sizes, a 3-dream meter")
    sc = sub.add_parser("selfcheck", help="0.1B CPU: meter off vs on on the code tree, byte for byte")
    sc.add_argument("--dir", default=os.path.join(WORK, "selfcheck"))
    sc.add_argument("--seed", type=int, default=14)
    sc.add_argument("--code-tree", default=WT_DECAY)
    r = sub.add_parser("read", help="the verdict lines over the life JSONs")
    r.add_argument("--glob", default=os.path.join(RESULTS, "s*_o*.json"))
    r.add_argument("--out", default=None, help="prefix: writes <out>.txt and <out>.json")
    r.add_argument("--smoke", action="store_true", help="also read smoke lives (plumbing)")
    sub.add_parser("commands", help="print the queue lines")
    a = ap.parse_args(argv)
    if a.cmd == "commands":
        print("\n".join(queue_lines()))
        return 0
    return {"life": cmd_life, "selfcheck": cmd_selfcheck, "read": cmd_read}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
