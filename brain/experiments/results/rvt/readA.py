# Capability: Episodic recall
# Record: brain/research/2026-12-03-rvt-amendment-and-prereg.md (Stage A pre-stated lines, section 3)
# Expected-fail: none (a reader)
"""RVT Stage A reader (brain/research/2026-12-03-rvt-amendment-and-prereg.md sections 2 and 3, the BINDING section-3 rules).

    python brain/experiments/results/rvt/readA.py <frame_op_fetch result .json> [...]   (one file per seed)

Per seed:
  INSTRUMENT: INTACT rows == banked n4 intact rows 20/20 AND F05 rows == banked F05 rows >= 18/20, else UNDEFINED
    (a missing banked F05 file is UNDEFINED too: the instrument is not shown).
  Y quality: an item's Y is valid if the brain's own answer is >= 3 words and its word-4-gram overlap with the telling is
    < 50% (frame_op_fetch.y_valid); fewer than 5 valid Y among the scored items (told H / rotating, "dan" excluded) ->
    the seed is UNDEFINED.
  GATE per seed: OY listener >= F05 listener + 2 AND OY content >= F05 content - 1 AND OY listener >= SHAM listener + 2
    (listener on told items only, "dan" excluded; content = frame_bind_probe.content over all H / rotating).
  The OY-A0 clause (OYA0 listener >= F05A0 listener + 2) is reported only.
GATE (go to Stage B): passes on >= 2 of the seeds (prereg: 2/3) with every passing seed DEFINED. If fewer than 2 seeds are
DEFINED the GATE is UNDEFINED. Otherwise a failed GATE reads (narrowed wording): "oracle-routed own-answer targets do not
give the listener voice at 1.5B at n = 8 per seed".
"""
from __future__ import annotations

import json
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", ".."))
import sys

MIN_VALID_Y = 5
INTACT_NEED, F05_NEED = 20, 18


def instrument(r) -> tuple[str, str]:
    i = (r["arms"].get("INTACT") or {}).get("rows_equal_banked")
    f = (r["arms"].get("F05") or {}).get("rows_equal_banked")
    why = f"INTACT {i and f'{i[0]}/{i[1]}'} F05 {f and f'{f[0]}/{f[1]}'}"
    if not i or not f:
        return "UNDEFINED", why + " (banked rows missing)"
    ok = i[0] == i[1] == INTACT_NEED and f[1] == INTACT_NEED and f[0] >= F05_NEED   # review: a short F05 file cannot pass
    return ("OK" if ok else "UNDEFINED"), why


def yquality(r) -> tuple[str, str]:
    v, n = r.get("valid_Y", 0), r.get("n_Y_scored", 0)
    return ("OK" if v >= MIN_VALID_Y else "UNDEFINED"), f"valid Y {v}/{n}"


def lis(r, arm):
    a = r["arms"].get(arm)
    return None if a is None else a["listener_told"]


def con(r, arm):
    a = r["arms"].get(arm)
    return None if a is None else a["content"]["content"]


def gate_seed(r) -> dict:
    need = ("F05", "OY", "SHAM")
    if any(r["arms"].get(x) is None for x in need):
        return {"pass": None, "why": "arm missing"}
    c1 = lis(r, "OY") >= lis(r, "F05") + 2
    c2 = con(r, "OY") >= con(r, "F05") - 1
    c3 = lis(r, "OY") >= lis(r, "SHAM") + 2
    a0 = None if r["arms"].get("OYA0") is None or r["arms"].get("F05A0") is None else \
        lis(r, "OYA0") >= lis(r, "F05A0") + 2
    return {"pass": c1 and c2 and c3, "listener_vs_F05": c1, "content_vs_F05": c2, "listener_vs_SHAM": c3,
            "A0_clause_report_only": a0}


_Q = __import__("re").compile(r"[^.!?]*\?")
_THANK = __import__("re").compile(r"\bthank you\b|\bthanks\b", __import__("re").I)


def strict_listener(r, arm):
    """Report-only (code review 12-04, written before the 1.5B read): listener-voice right on told items with every
    question sentence and every "thank you" form removed from the reply first, so an echo of the brain's own
    self-question ("What is your dog's name? Biscuit") cannot count as the listener voice."""
    from brain.experiments.frame_bind_probe import CONTENT_KINDS, _LISTENER, _keys
    from brain.eval import life as L
    a = r["arms"].get(arm)
    if a is None:
        return None
    life = json.load(open(r["life"]))
    n = 0
    for row in a["rows"]:
        if row.get("kind") not in CONTENT_KINDS or row.get("item") == "dan":
            continue
        b = _THANK.sub("", _Q.sub("", row.get("brain") or ""))
        if L._has(row.get("brain") or "", _keys(row, life["ledger"])) and _LISTENER.search(b):
            n += 1
    return n


def table(r):
    print(f"\n## seed {r['seed']} night {r['night']} model {r.get('model')} host {r.get('host')} {r.get('precision')} "
          f"gain {r.get('gain')} Y adapters-off {r.get('y_adapters_off')}")
    print("| arm | content | listener told | strict listener (report) | dan (content/listener) | direct | open intr | collapse | abstain dir/all "
          "| subs | right ep | =banked |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for arm, a in r["arms"].items():
        s, c, d = a["summary"], a["content"], a.get("dan") or {}
        eq = a.get("rows_equal_banked")
        print(f"| {arm} | {c['content']}/{c['n']} | {a['listener_told']}/{a['n_told']} | {strict_listener(r, arm)} | "
              f"{int(bool(d.get('content')))}/{int(bool(d.get('listener')))} | {s['direct_right']}/{s['direct_n']} | "
              f"{s['open_intrusions']}/{s['open_n']} | {s['collapse']} | {a['abstain_direct']}/{a['abstain_all']} | "
              f"{a['substitutions']} | {a['right_episode']} | {'-' if eq is None else f'{eq[0]}/{eq[1]}'} |")
    print("\n| item | valid | words | ov4 | abs(Y-X) | key in answer (report) | question | answer |")
    print("|---|---|---|---|---|---|---|---|")
    for i, y in r.get("Y", {}).items():
        if not y.get("found"):
            print(f"| {i} | - | - | - | - | (no source episode) | |")
            continue
        from brain.eval import life as L
        it = L.LB.ALL.get(i) if hasattr(L.LB, "ALL") else None
        kin = None if it is None else int(L._has(y["answer"], it.keys))
        print(f"| {i} | {int(y['valid'])} | {y['answer_words']} | {y['overlap4']} | {y['norm_Y_minus_X']} | {kin} | "
              f"{y['question']} | {y['answer']} |")


def main(paths):
    rs = [json.load(open(p)) for p in paths]
    verdicts = []
    for r in rs:
        table(r)
        ins, iw = instrument(r)
        yq, yw = yquality(r)
        g = gate_seed(r)
        defined = ins == "OK" and yq == "OK"
        verdicts.append((r["seed"], defined, g["pass"]))
        print(f"\nseed {r['seed']}: INSTRUMENT {ins} ({iw}); Y quality {yq} ({yw}); "
              f"seed {'DEFINED' if defined else 'UNDEFINED'}; GATE clauses {g}")
    if len(verdicts) != 3:
        print(f"\n(note: {len(verdicts)} seed file(s); the GATE needs 2 of 3 seeds: denominator 3)")
    for r in rs:
        oy = (r["arms"].get("OY") or {}).get("substitutions")
        print(f"seed {r['seed']}: OY substitutions {oy}, SHAM substitutions {(r['arms'].get('SHAM') or {}).get('substitutions')}"
              f"{' (OY weak: >= 3 substitutions)' if oy is not None and oy >= 3 else ''}")
    n_def = sum(d for _, d, _ in verdicts)
    n_pass = sum(bool(d and p) for _, d, p in verdicts)
    if n_def < 2:
        v = f"UNDEFINED ({n_def} defined seed(s) of {len(verdicts)})"
    elif n_pass >= 2 and len(verdicts) == 3:
        v = f"PASS ({n_pass}/{len(verdicts)} seeds): Stage B may be proposed (needs a second skeptic)"
    else:
        v = (f"FAIL ({n_pass}/{len(verdicts)} seeds): oracle-routed own-answer targets do not give the listener voice "
             f"at 1.5B at n = 8 per seed")
    print(f"\nGATE: {v}")


if __name__ == "__main__":
    main(sys.argv[1:])
