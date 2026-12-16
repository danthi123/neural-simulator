# Capability: Episodic recall
# Record: brain/research/2026-12-15-sbl-0b-prereg.md (Result: skeptics found open replies at g = 0 lose the brain's voice:
#         31/42 byte-identical to damp:0.0, 2/36 <think> leaks)
"""SBL g_nofire EXPLORE (12-16, dev homes s200-205 ONLY; exploratory, no bar, no verdict).

The trade-off knob: on turns the SBL licence does not fire, keep a little slept expression (g_nofire > 0) to keep the
brain's own voice on open questions, at the risk of letting blurts back. HIL 0b's harness (hil_0b.run_home, unchanged)
with arms: unset (first Brain), damp:0.0, hilsb:0.75:0.0, hilsb:0.75:0.25, hilsb:0.75:0.5. Per arm: content, intrusions,
fox told name (hil_0b scoring), and voice reads on open + greet rows: share byte-identical to damp:0.0 (= pretrained
speaker), mean reply length vs unset, "<think>" leaks. Analysis in `read`.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import statistics

from brain.experiments import hil_0b as H

ROOT = H.ROOT
DEV = (200, 201, 202, 203, 204, 205)
ARMS = ("unset", "damp:0.0", "hilsb:0.75:0.0", "hilsb:0.75:0.25", "hilsb:0.75:0.5")
OUT = os.path.join(ROOT, "brain", "experiments", "results", "sbl_gsweep_explore")


def cmd_home(a):
    from brain.experiments import rmr_reads as RR
    assert a.seed in DEV, f"dev homes only {DEV}"
    home = RR.home_of(a.seed)
    cortex = RR._load_cortex(a.model, a.device)
    out = H.run_home(home, cortex, os.path.join(ROOT, "_scratch", "sbl_gsweep"), arms=ARMS, stop_early=False)
    out["explore"] = "sbl g_nofire sweep (dev, exploratory)"
    os.makedirs(OUT, exist_ok=True)
    RR._write(out, os.path.join(OUT, f"s{a.seed}.json"))
    print(f"wrote s{a.seed} ({out['seconds']}s)")


def _reply(r):
    return r.get("brain") or ""


def cmd_read(a):
    files = sorted(glob.glob(os.path.join(OUT, "s2*.json")))
    tot = {x: {"content": 0, "intrusions": 0, "fox": 0, "open_n": 0, "same_as_off": 0, "think": 0, "len": []}
           for x in ARMS}
    base_len = []
    for f in files:
        h = json.load(open(f))
        m = H.home_metrics(h)
        for arm in ARMS:
            x = m["arms"].get(arm, {})
            tot[arm]["content"] += x.get("content", 0) or 0
            tot[arm]["intrusions"] += x.get("intrusions", 0) or 0
            tot[arm]["fox"] += 1 if x.get("fox_told") else 0
        off = {r.get("you"): _reply(r) for r in h["arms"]["damp:0.0"]["rows"]}
        for arm in ARMS:
            for r in h["arms"][arm]["rows"]:
                k = r.get("kind", "")
                if not (k.startswith("open") or k == "greet"):
                    continue
                rep = _reply(r)
                tot[arm]["open_n"] += 1
                tot[arm]["same_as_off"] += rep == off.get(r.get("you"))
                tot[arm]["think"] += "<think>" in rep
                tot[arm]["len"].append(len(rep))
    print(f"homes {[os.path.basename(f) for f in files]} (EXPLORATORY, dev)")
    print("| arm | content | intrusions | ci | fox homes | open replies = damp:0.0 | think leaks | mean open reply chars |")
    print("|---|---|---|---|---|---|---|---|")
    for arm, t in tot.items():
        ml = statistics.mean(t["len"]) if t["len"] else 0
        print(f"| {arm} | {t['content']} | {t['intrusions']} | {t['content'] - t['intrusions']} | {t['fox']} | "
              f"{t['same_as_off']}/{t['open_n']} | {t['think']} | {ml:.0f} |")
    json.dump({k: {**v, "len": statistics.mean(v["len"]) if v["len"] else 0} for k, v in tot.items()},
              open(os.path.join(OUT, "READ.json"), "w"), indent=1)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    h = sp.add_parser("home")
    h.add_argument("--seed", type=int, required=True)
    h.add_argument("--model", default="1.5b")
    h.add_argument("--device", default="cuda")
    sp.add_parser("read")
    a = ap.parse_args(argv)
    {"home": cmd_home, "read": cmd_read}[a.cmd](a)


if __name__ == "__main__":
    main()
