"""Step 0 text sets (DESIGN.md section 5). Texts only; no outcomes."""
import json
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from brain.brain import _is_telling

B = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "_scratch_data", "lives")
DEV = ["L-dev-03", "L-dev-04", "L-dev-05", "pilot1", "pilot2"]
TEST = ["L-test-%02d" % i for i in range(1, 7)]


def _load(d, n):
    p = os.path.join(B, d, n + ".json")
    return json.load(open(p)) if os.path.exists(p) else None


def _uniq(xs):
    seen, out = set(), []
    for x in xs:
        x = x.strip()
        if x not in seen:
            seen.add(x); out.append(x)
    return out


def noq(names):   # S1: original probe questions without a typed '?'
    out = []
    for d in ("_orig_qmark2", "_orig_qmark"):
        for n in names:
            L = _load(d, n)
            if L:
                out += [q["question"] for q in L["ledger"]["probes"] if not q["question"].strip().endswith("?")]
    return _uniq(out)


def qmark(names):   # S2: fixed-file probes ending '?'
    out = []
    for n in names:
        L = _load("", n)
        if L:
            out += [q["question"] for q in L["ledger"]["probes"] if q["question"].strip().endswith("?")]
    return _uniq(out)


def _turns(L):
    return {t["id"]: t["text"] for s in L["sessions"] for t in s["turns"] if t["speaker"] == "user"}


def told(names):   # S3: ledger told turns the host stores today
    out = []
    for n in names:
        L = _load("", n)
        if not L:
            continue
        T = _turns(L)
        for f in L["ledger"]["facts"]:
            for t in f.get("told", []):
                if t["turn"] in T and _is_telling(T[t["turn"]]):
                    out.append(T[t["turn"]])
    return _uniq(out)


def other(names, exclude):   # S5: every other user turn, in-life probes included only if not already in S1/S2
    out = []
    ex = set(exclude)
    for n in names:
        L = _load("", n)
        if not L:
            continue
        T = _turns(L)
        told_ids = {t["turn"] for f in L["ledger"]["facts"] for t in f.get("told", [])}
        probe_ids = {q["placement"]["in_life"]["turn"] for q in L["ledger"]["probes"] if q.get("placement", {}).get("in_life")}
        out += [x for i, x in T.items() if i not in told_ids and i not in probe_ids]
    return [x for x in _uniq(out) if x not in ex]


def generic():
    d = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "probes_generic.json")))
    return d["probes"]


if __name__ == "__main__":
    print("S1", len(noq(DEV)), "S1t", len(noq(TEST)), "S2", len(qmark(DEV)), "S3", len(told(DEV)), "S3t", len(told(TEST)),
          "S5", len(other(DEV, [])))
