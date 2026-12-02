# Capability: Sleep consolidation
# Record: brain/research/2026-12-01-qkey-read.md (explore_qlivebrain pre-stated read, amendment 1)
# Expected-fail: none declared; a read script
"""explore_qlivebrain pre-stated read (brain/research/2026-12-01-qkey-read.md, amendment 1), applied mechanically.
  PYTHONPATH=. python brain/experiments/results/explore_qlivebrain/read.py <dir with off_s*.json on_s*.json>"""
import json
import os
import sys

d = sys.argv[1]
seeds, lead, void = (10, 11, 12), True, []
for s in seeds:
    try:
        off, on = (json.load(open(os.path.join(d, f"{a}_s{s}.json"))) for a in ("off", "on"))
    except FileNotFoundError as e:
        void.append(f"s{s} missing ({e.filename})")
        continue
    stored = sum(r["stored"] == "answer" for r in on["day"]["rows"])
    if stored == 0 or on["night"]["sleeps"] != 1 or off["night"]["sleeps"] != 1:
        void.append(f"s{s}: answers stored {stored}, sleeps off {off['night']['sleeps']} on {on['night']['sleeps']}")
    ho, hn = off["routes"]["h"]["summary"], on["routes"]["h"]["summary"]
    co, cn = off["routes"]["c"]["summary"], on["routes"]["c"]["summary"]
    do, dn = off["night"]["heldout_kl_dev"], on["night"]["heldout_kl_dev"]
    checks = {"asked_correct +2": hn["asked_correct"] >= ho["asked_correct"] + 2,
              "false_recall <=": hn["false_recall"] <= ho["false_recall"],
              "drift": dn <= do * 1.5 + 0.05,
              "user_voice +2": hn["user_voice"] <= ho["user_voice"] + 2,
              "stock +2": hn["stock"] <= ho["stock"] + 2}
    lead &= all(checks.values())
    print(f"s{s} stored {stored} | h off {ho} | h on {hn}")
    print(f"     c off {co} | c on {cn} | drift off {do:.3f} on {dn:.3f}")
    print(f"     fails: {[k for k, v in checks.items() if not v]}")
print("VERDICT:", "VOID " + "; ".join(void) if void else ("LEAD" if lead else "NO-LEAD"))
