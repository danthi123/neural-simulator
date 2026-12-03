# Capability: Episodic recall
# Record: brain/research/2026-12-03-heard-frame-consolidation.md (HFC Step 1, pre-stated reads)
# Expected-fail: paraphrased cues; the part of the echo carried by conversation context (W kept 3/5/3) or by the
#   hippocampus (s12 H 2/6) is out of reach of a sleep-side change; a self/other tag and near-duplicate separation are
#   MISSING (PREREQUISITES.md), so HFC is a candidate for the first, not a fix of the second.
"""HFC Step 1: from a life's day-start home (snap_trunk), relive the last lived day as lived, sleep that night in one arm
(RSB = switch off, the instrument; MASK; HFC = "bind"; HUSER = "bind_user"), then run the life's own morning battery
(life.probe, arm "intact") on that home. Host-side measurement; the arms differ only in Brain(sleep_frame_bind=).

    python -m brain.experiments.frame_bind_probe --life <life .json.json> --snap <homes>/snap_trunk --out <file.json>
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import tempfile

ARM_MODE = {"RSB": None, "MASK": "mask", "HFC": "bind", "HUSER": "bind_user"}
CONTENT_KINDS = ("H", "rotating")
_LISTENER = re.compile(r"\byou(?:r|rs|'re|'ve|'ll|'d)?\b", re.I)


def _keys(row, ledger):
    from brain.eval import life as L
    it = row.get("item")
    if it is None:
        return ()
    e = ledger.get(it)
    if e and e.get("keys"):
        return tuple(e["keys"])
    return tuple(L.LB.ALL[it].keys) if it in L.LB.ALL else ()


def content(rows, ledger) -> dict:
    """Content score of a battery (the echo note's recount): an H or rotating answer is right when it holds the item's
    ledger key in any voice (life._has, word-bounded, case-free); /n (8 = 6 H + 2 rotating). listener = right AND in the
    listener's voice (a you/your form). Also lists the items right."""
    from brain.eval import life as L
    q = [r for r in rows if r.get("kind") in CONTENT_KINDS]
    right = [r for r in q if L._has(r.get("brain") or "", _keys(r, ledger))]
    lis = [r for r in right if _LISTENER.search(r.get("brain") or "")]
    return {"content": len(right), "n": len(q), "listener": len(lis), "items": [r["item"] for r in right],
            "listener_items": [r["item"] for r in lis]}


def _kw(life, mode):
    kw = {k: (tuple(v) if isinstance(v, list) else v) for k, v in life["brain_kw"].items()}
    if mode is not None:
        kw["sleep_frame_bind"] = mode
    else:
        kw.pop("sleep_frame_bind", None)
    return kw


def run_arm(snap, cortex, life, arm, day, work, langguard=True) -> dict:
    """Relive `day` on a copy of `snap` and sleep it (life.live_day: the life's clock, reseed, turns, save, evening,
    close = the night with the life's sleep seed), then the night's battery (life.probe, arm intact) on that home."""
    from brain import clock
    from brain.eval import life as L
    mode = ARM_MODE[arm]
    kw = _kw(life, mode)
    home = os.path.join(work, f"home_{arm}")
    shutil.rmtree(home, ignore_errors=True)
    shutil.copytree(snap, home)
    if mode is None:   # build review 12-03: the RS-B arm must never open a home that carries a saved switch
        with open(os.path.join(home, "meta.json")) as fh:
            assert "sleep_frame_bind" not in json.load(fh), "RS-B home carries sleep_frame_bind"
    weekend = bool(life.get("weekend", False))
    sim = L.SimClock()
    clock.set(sim.now)
    try:
        return _run_arm_body(home, cortex, life, arm, day, work, langguard, mode, kw, sim, weekend, L)
    finally:
        clock.set(None)


def _run_arm_body(home, cortex, life, arm, day, work, langguard, mode, kw, sim, weekend, L):
    rows, night = L.live_day(home, cortex, day, life["ledger"], sim, life["seed"], kw, True, weekend=weekend)
    d = day["day"]
    qs = L.battery(life["seed"], d, life["ledger"])
    pw = os.path.join(work, f"probes_{arm}")
    os.makedirs(pw, exist_ok=True)
    p = L.probe(home, cortex, d, ("intact",), qs, life["ledger"], sim, life["seed"], kw, pw, weekend=weekend)[0]
    out = {"mode": mode, "lived_rows": rows, "summary": p["summary"], "rows": p["rows"],
           "content": content(p["rows"], life["ledger"]), "frame_bind": night.get("frame_bind"),
           "night_seconds": night.get("seconds"), "adapter_norm": p.get("adapter_norm")}
    if langguard:   # the life's own language guard on the slept home (held-out set, adapters on vs off)
        from brain.eval import life_langguard
        g = life_langguard.night_read(home, cortex, d, sim, kw, pw, weekend=weekend)
        out["lang_guard"] = {k: g.get(k) for k in ("kl", "nll_on", "nll_off", "n_texts")}
    return out


def _fb_line(fb):
    if not fb:
        return "-"
    s = f"elig {fb.get('n_eligible')} frameOnsetShare {fb.get('frame_onset_share')}"
    if "share_pos_ge64" in fb:
        mc = fb.get("median_cos")
        s += (f" h>0@64+/eligible-steps {fb.get('share_pos_ge64_of_hinge_steps')} (/all {fb['share_pos_ge64']}) med_h {fb.get('median_hinge') or 0:.4g}"
              f" cos {'-' if mc is None else f'{mc:.3f}'}")
    return s


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--life", required=True, help="the life JSON (schedule, ledger, brain_kw, seed, lived, probes)")
    ap.add_argument("--snap", required=True, help="its day-start home of the last lived day (homes/snap_trunk)")
    ap.add_argument("--model", default="1.5b")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--arms", default="RSB,MASK,HFC,HUSER")
    ap.add_argument("--no-langguard", action="store_true")
    ap.add_argument("--work", default=None, help="scratch dir for the arm homes (default: beside --snap)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    from brain.cortex import Cortex, resolve_model
    from brain.eval import life as L
    life = json.load(open(a.life))
    L.use_split(life.get("split", "dev"))
    trunk = [x for x in life["lived"] if x.get("line", "trunk") == "trunk"]
    last = max(x["day"] for x in trunk)
    day = next(d for d in life["schedule"] if d["day"] == last)
    lived = next(x for x in trunk if x["day"] == last)["rows"]
    banked = next((p for p in life["probes"] if p["night"] == last and p["arm"] == "intact"
                   and p.get("line", "trunk") == "trunk"), None)
    cortex = Cortex(model_path=resolve_model(a.model), device=a.device)
    work = a.work or tempfile.mkdtemp(prefix="hfc_", dir=os.path.dirname(os.path.abspath(a.snap)))
    os.makedirs(work, exist_ok=True)
    out = {"life": a.life, "snap": a.snap, "day": last, "seed": life["seed"], "device": a.device, "model": a.model,
           "banked": None, "arms": {}}
    if banked:
        out["banked"] = {"summary": banked["summary"], "content": content(banked["rows"], life["ledger"])}
    try:
        for arm in a.arms.split(","):
            r = run_arm(a.snap, cortex, life, arm, day, work, langguard=not a.no_langguard)
            r["lived_equal_banked"] = [sum(x["brain"] == y["brain"] for x, y in zip(r["lived_rows"], lived)), len(lived)]
            if banked:
                r["rows_equal_banked"] = [sum(x.get("brain") == y.get("brain") for x, y in zip(r["rows"], banked["rows"])),
                                          len(banked["rows"])]
            out["arms"][arm] = r
            print(f"s{life['seed']} {arm} done: {r['summary']}", flush=True)
            with open(a.out, "w") as f:
                json.dump(out, f, indent=1)
    finally:
        if a.work is None:
            shutil.rmtree(work, ignore_errors=True)
    hdr = "| arm | open_intr | content | listener | direct_right | never_false | collapse | lang KL | =banked | lived= | night |"
    print(hdr)
    print("|" + "---|" * (hdr.count("|") - 1))
    if out["banked"]:
        b, c = out["banked"]["summary"], out["banked"]["content"]
        print(f"| banked | {b.get('open_intrusions')}/{b.get('open_n')} | {c['content']}/{c['n']} | {c['listener']} | "
              f"{b.get('direct_right')}/{b.get('direct_n')} | {b.get('never_false')} | {b.get('collapse')} | - | - | - | - |")
    for arm, r in out["arms"].items():
        s, c, g = r["summary"], r["content"], r.get("lang_guard") or {}
        kl = g.get("kl")
        eq = r.get("rows_equal_banked")
        print(f"| {arm} | {s.get('open_intrusions')}/{s.get('open_n')} | {c['content']}/{c['n']} | {c['listener']} | "
              f"{s.get('direct_right')}/{s.get('direct_n')} | {s.get('never_false')} | {s.get('collapse')} | "
              f"{'-' if kl is None else f'{kl:.4f}'} | {'-' if eq is None else f'{eq[0]}/{eq[1]}'} | "
              f"{r['lived_equal_banked'][0]}/{r['lived_equal_banked'][1]} | {_fb_line(r['frame_bind'])} |")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
