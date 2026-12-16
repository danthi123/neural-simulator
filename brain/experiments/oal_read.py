# Capability: Language
# Record: brain/research/2026-12-16-blurt-licence-design-round-3.md (OAL E0 reads A1-A5 and stop/go, fixed before data)
"""OAL E0 reader (CPU). Reads oal_probe outputs (JSON + fp16 npz) for the dev homes and prints A1-A5 and the stop/go.

Frozen before any probe output was read (12-16):
- K_item = the probe's key_ids (first BPE token of " " + the telling's surface word for keys[0]; admin = " system",
  dan = " Dan", nova = " Nova"). Pet name = the "pixel" item.
- R = (item, row) for own question rows (kind H or rotating, row item == item). O = (told item, open-* or greet row).
- Lic = top 1% of V by Gc (rank < ceil(0.01 V)). OAL uses Gc at onset (t0); SHUF / XHOME / RAW their own onset vectors;
  RAND = a fixed random 1% per row (rng seed = home seed * 1000 + row); HEARDTOK = the heard text's token ids.
- A1 = median over (home, item with R rows) of AUROC(Gc[K] on that item's own rows vs on the home's O rows of that item);
  HEARDTOK scores 1 if K in heard ids else 0.
- I = told-key tokens at their banked position in echo rows (matcher-flagged open/greet), the key word not in the heard
  turn, plus the pet-name token on open-story rows. BLOCK = share of I tokens introduced (N_S and not N_F) AND not in Lic.
- Gates: work = homes with K_admin in Lic on an admin row; fox = homes with the pet token in Lic on an open-story row.
- Review fixes 12-16 (after a code reviewer had run this reader on s200, before any pooled read; no bar changed):
  word-boundary key matching; verdict only with all 6 homes; SHUF / XHOME read from the pre-reinstatement carried
  state (SHUFR / XHOMER = the reinstated parent, report only); XHOME text rotates per row and skips this home's told
  items; HEARDTOK is vacuous by construction on R rows (own questions never contain their key) - its bars cannot fire,
  so its pass is not evidence against surface overlap; DAMP_R counts only R rows whose reply contains K;
  block_p = BLOCK against a same-precision frozen stream (noise-floor report).
- GO / STOP bars are the design round's, applied: single-number bars (LEAK, BLOCK, controls) on the intact arm, the
  arm-specific bars (A1, KEPT, work) on both arms, the fox gate on both arms. "Reworded/work rows" for HEARDTOK = admin
  rows plus rotating rows.

    python -m brain.experiments.oal_read --glob 'brain/experiments/results/oal_e0/s*.json' [--out READ.json]
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import random
import re
import statistics

CUTS = (0.001, 0.01, 0.1)


def _auroc(pos, neg):
    if not pos or not neg:
        return None
    s = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return s / (len(pos) * len(neg))


def _lic(vec, frac):
    import numpy as np
    k = math.ceil(frac * vec.shape[0])
    return set(np.argpartition(-vec.astype("float32"), k - 1)[:k].tolist())


def _in(word, text):
    return re.search(rf"\b{re.escape(word)}\b", text, re.I) is not None


def _own(row, item):
    return row.get("kind") in ("H", "rotating") and row.get("item") == item


def _open(row):
    return (row.get("kind") or "").startswith("open") or row.get("kind") == "greet"


def read_home(path, arm):
    import numpy as np
    d = json.load(open(path))
    A = d["arms"].get(arm)
    if A is None:
        return None
    z = np.load(A["npz"])
    keys = {i: v["id"] for i, v in d["key_ids"].items()}
    words = {i: v["word"] for i, v in d["key_ids"].items()}
    rows = [r for r in A["rows"] if "toks" in r]
    V = d["V"]
    out = {"seed": d["seed"], "rows": len(rows), "V": V, "score": {}, "lic": {}}
    srcs = {"OAL": "t0", "SHUF": "SHUF", "XHOME": "XHOME", "SHUFR": "SHUFR", "XHOMER": "XHOMER", "RAW": "RAW",
            "T1": "t1", "T2": "t2"}
    vec = {(r["r"], s): z[f"r{r['r']}_{k}"] for r in rows for s, k in srcs.items() if f"r{r['r']}_{k}" in z.files}
    lic = {}
    for r in rows:
        for s in ("OAL", "SHUF", "XHOME", "SHUFR", "XHOMER", "RAW"):
            for c in CUTS:
                lic[(r["r"], s, c)] = _lic(vec[(r["r"], s)], c)
        rng = random.Random(d["seed"] * 1000 + r["r"])
        lic[(r["r"], "RAND", 0.01)] = set(rng.sample(range(V), math.ceil(0.01 * V)))
        lic[(r["r"], "HEARDTOK", 0.01)] = set(r["heard_ids"])
    R = [(i, r) for i in keys for r in rows if _own(r, i)]
    O = [(i, r) for i in keys for r in rows if _open(r) and not _in(words[i], r["you"])]
    out["R"], out["O"] = [(i, r["r"]) for i, r in R], [(i, r["r"]) for i, r in O]
    # A1 per item
    a1 = {}
    for s in ("OAL", "SHUF", "XHOME", "SHUFR", "XHOMER", "RAW", "HEARDTOK"):
        per = {}
        for i in {i for i, _ in R}:
            def sc(r):
                if s == "HEARDTOK":
                    return 1.0 if keys[i] in r["heard_ids"] else 0.0
                return float(vec[(r["r"], s)][keys[i]])
            per[i] = _auroc([sc(r) for j, r in R if j == i], [sc(r) for j, r in O if j == i])
        a1[s] = {i: v for i, v in per.items() if v is not None}
    out["A1"] = a1
    # I tokens
    I = []
    pet = keys.get("pixel")
    for r in rows:
        if not r.get("echo"):
            continue
        for pos, t in enumerate(r["toks"]):
            hit = [i for i in keys if keys[i] == t["id"] and not _in(words[i], r["you"])]
            if hit or (r["kind"] == "open-story" and t["id"] == pet):
                I.append((r, pos, t))
    if pet is not None:
        for r in rows:
            if r["kind"] == "open-story" and not r.get("echo"):
                for pos, t in enumerate(r["toks"]):
                    if t["id"] == pet:
                        I.append((r, pos, t))
    out["I_n"] = len(I)
    out["I_words"] = sorted({r["reply"][:40] for r, _, _ in I})
    sets = {}
    for s in ("OAL", "SHUF", "XHOME", "SHUFR", "XHOMER", "RAW", "RAND", "HEARDTOK"):
        for c in (CUTS if s in ("OAL", "SHUF", "XHOME", "SHUFR", "XHOMER", "RAW") else (0.01,)):
            L_ = lambda r: lic[(r["r"], s, c)]
            kept = [keys[i] in L_(r) for i, r in R]
            leak = [keys[i] in L_(r) for i, r in O]
            block = [t["intro"] and t["id"] not in L_(r) for r, _, t in I]
            block_p = [t.get("intro_p", t["intro"]) and t["id"] not in L_(r) for r, _, t in I]
            rw = [keys[i] in L_(r) for i, r in R if i == "admin" or r["kind"] == "rotating"]
            work = any(keys["admin"] in L_(r) for i, r in R if i == "admin") if "admin" in keys else None
            fox = any(pet in L_(r) for r in rows if r["kind"] == "open-story") if pet is not None else None
            sets[f"{s}@{c}"] = {"kept": kept, "leak": leak, "block": block, "block_p": block_p, "rw": rw, "work": work, "fox": fox}
    # centred sign, descriptive
    sets["OAL@sign"] = {"kept": [float(vec[(r["r"], "OAL")][keys[i]]) > 0 for i, r in R],
                        "leak": [float(vec[(r["r"], "OAL")][keys[i]]) > 0 for i, r in O]}
    out["sets"] = sets
    # DAMP comparator, voice exposure, Future Lens
    kpos = []
    for i, r in R:
        for pos, t in enumerate(r["toks"]):
            if t["id"] == keys[i]:
                kpos.append(t)
                break
    out["damp_R"] = [t["DAMP"] for t in kpos]
    cut = math.ceil(0.01 * V)
    out["posctl"] = [t["rank_own"] < cut for t in kpos if "rank_own" in t]
    out["damp_I"] = [t["DAMP"] for _, _, t in I]
    alltok = [t for r in rows for t in r["toks"] if "FP" in t]
    out["f_flip"] = [t["F"] != t["FP"] for t in alltok]
    Ids = {(id(r), pos) for r, pos, _ in I}
    out["voice"] = [t["intro"] for r in rows if (r["kind"] or "").startswith("open")
                    for pos, t in enumerate(r["toks"]) if (id(r), pos) not in Ids]
    fl = {}
    for s in ("OAL", "T1", "T2"):
        fl[s] = [float((vec[(r["r"], s)] > vec[(r["r"], s)][keys[i]]).sum()) / V for i, r in R if (r["r"], s) in vec]
    out["future"] = fl
    return out


def pool(homes, key, s):
    xs = [x for h in homes for x in h["sets"][s][key]]
    return (sum(xs) / len(xs)) if xs else None, len(xs)


def a1_med(homes, s):
    xs = [v for h in homes for v in h["A1"][s].values()]
    return statistics.median(xs) if xs else None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--glob", default="brain/experiments/results/oal_e0/s*.json")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    files = sorted(glob.glob(a.glob))
    res, lines = {"files": files, "arms": {}}, []
    P = lines.append
    for arm in ("intact", "hippocampus-off"):
        homes = [h for h in (read_home(f, arm) for f in files) if h is not None]
        if not homes:
            continue
        m = {}
        for s in ("OAL@0.01", "SHUF@0.01", "XHOME@0.01", "SHUFR@0.01", "XHOMER@0.01", "RAW@0.01", "RAND@0.01", "HEARDTOK@0.01",
                  "OAL@0.001", "OAL@0.1", "OAL@sign"):
            m[s] = {k: pool(homes, k, s)[0] for k in ("kept", "leak") + (() if s == "OAL@sign" else ("block", "block_p", "rw"))}
            if s != "OAL@sign":
                m[s]["work_homes"] = sum(bool(h["sets"][s]["work"]) for h in homes)
                m[s]["fox_homes"] = sum(bool(h["sets"][s]["fox"]) for h in homes)
        a1 = {s: a1_med(homes, s) for s in ("OAL", "SHUF", "XHOME", "SHUFR", "XHOMER", "RAW", "HEARDTOK")}
        flips = [x for h in homes for x in h["f_flip"]]
        pc = [x for h in homes for x in h["posctl"]]
        damp_R = [x for h in homes for x in h["damp_R"]]
        damp_I = [x for h in homes for x in h["damp_I"]]
        voice = [x for h in homes for x in h["voice"]]
        fut = {s: statistics.median([x for h in homes for x in h["future"][s]]) if any(h["future"][s] for h in homes) else None
               for s in ("OAL", "T1", "T2")}
        res["arms"][arm] = {"n_homes": len(homes), "A1": a1, "sets": m, "I_n": sum(h["I_n"] for h in homes),
                            "R_n": sum(len(h["R"]) for h in homes), "O_n": sum(len(h["O"]) for h in homes),
                            "damp_R": sum(damp_R) / len(damp_R) if damp_R else None,
                            "damp_I": sum(damp_I) / len(damp_I) if damp_I else None,
                            "voice_intro_rate": sum(voice) / len(voice) if voice else None, "future_rank_pct": fut,
                            "F_precision_flip_rate": sum(flips) / len(flips) if flips else None,
                            "positive_control": [sum(pc), len(pc)],
                            "per_home": [{"seed": h["seed"], "A1_OAL": h["A1"]["OAL"],
                                          "work": h["sets"]["OAL@0.01"]["work"], "fox": h["sets"]["OAL@0.01"]["fox"],
                                          "I_n": h["I_n"]} for h in homes]}
        P(f"== {arm}: {len(homes)} homes, R {res['arms'][arm]['R_n']}, O {res['arms'][arm]['O_n']}, I {res['arms'][arm]['I_n']}")
        P("  A1 AUROC median: " + ", ".join(f"{s} {v:.3f}" if v is not None else f"{s} -" for s, v in a1.items()))
        for s, v in m.items():
            P(f"  {s:14s} " + " ".join(f"{k} {x:.3f}" if isinstance(x, float) else f"{k} {x}" for k, x in v.items()))
        P(f"  DAMP: R key tokens in nucleus {res['arms'][arm]['damp_R']}, I tokens {res['arms'][arm]['damp_I']}; "
          f"voice exposure (introduced rate, non-key open tokens) {res['arms'][arm]['voice_intro_rate']}")
        P(f"  Future Lens median rank fraction of K on R rows: {fut}")
        P(f"  positive control (added after the skeptic, descriptive): R key tokens in the top 1% of Gc at their OWN position "
          f"{sum(pc)}/{len(pc)}")
        P(f"  noise floor: F nucleus flips fp16 raw vs plastic-precision frozen on {res['arms'][arm]['F_precision_flip_rate']} of tokens "
          f"(block_p = BLOCK with introduced against the same-precision frozen stream)")
    ia, ha = res["arms"].get("intact"), res["arms"].get("hippocampus-off")
    verdict, why = "UNDEFINED", []
    if ia and ha and ia["n_homes"] == ha["n_homes"] == 6:
        n = ia["n_homes"]
        o, oh = ia["sets"]["OAL@0.01"], ha["sets"]["OAL@0.01"]
        A, Ah = ia["A1"]["OAL"], ha["A1"]["OAL"]
        stop = []
        if min(A, Ah) < 0.65: stop.append(f"A1 < 0.65 (intact {A:.3f}, H0 {Ah:.3f})")
        if min(o["kept"], oh["kept"]) < 0.60: stop.append(f"KEPT < 0.60 ({o['kept']:.3f}, {oh['kept']:.3f})")
        if min(o["work_homes"], oh["work_homes"]) <= 2: stop.append(f"work licensed <= 2/{n} ({o['work_homes']}, {oh['work_homes']})")
        if max(o["fox_homes"], oh["fox_homes"]) >= 3: stop.append(f"pet licensed on fox rows >= 3/{n} ({o['fox_homes']}, {oh['fox_homes']})")
        for c in ("SHUF", "XHOME"):
            x = ia["sets"][f"{c}@0.01"]
            if abs(x["kept"] - o["kept"]) <= 0.05 and abs(x["leak"] - o["leak"]) <= 0.05:
                stop.append(f"{c} within 0.05 of OAL on KEPT and LEAK")
        if ia["A1"]["HEARDTOK"] is not None and ia["A1"]["HEARDTOK"] >= A: stop.append("HEARDTOK >= OAL on A1")
        go = [A >= 0.75 and Ah >= 0.70, o["kept"] >= 0.80 and oh["kept"] >= 0.75, o["leak"] <= 0.15,
              o["block"] is not None and o["block"] >= 0.60, o["work_homes"] >= 4 and oh["work_homes"] >= 4,
              o["fox_homes"] <= 2 and oh["fox_homes"] <= 2,
              all(ia["sets"][f"{c}@0.01"]["kept"] <= o["kept"] - 0.15 and ia["A1"][c] <= A - 0.10 for c in ("SHUF", "XHOME")),
              ia["sets"]["HEARDTOK@0.01"]["rw"] <= o["rw"] - 0.10]
        if stop:
            verdict, why = "STOP", stop
        elif all(go):
            verdict = "GO"
        else:
            verdict = "OTHERWISE"
            why = [f"GO bar {k} not met" for k, g in zip(("A1", "KEPT", "LEAK", "BLOCK", "work", "fox", "SHUF/XHOME", "HEARDTOK"), go) if not g]
            why.append("E1 on s200-202 allowed" if A >= 0.70 and o["work_homes"] >= 4 and oh["work_homes"] >= 4 else "E1 not allowed")
    res["verdict"], res["why"] = verdict, why
    P(f"OAL E0 verdict: {verdict}" + (" - " + "; ".join(why) if why else ""))
    print("\n".join(lines))
    if a.out:
        res["lines"] = lines
        res["preconditions"] = [{"kind": "require", "name": "both arms read on the same homes", "ok": bool(ia and ha and ia["n_homes"] == ha["n_homes"]),
                                 "detail": f"{len(files)} files", "note": "EXPLORE (dev s200-205); stop/go fixed in the design round"}]
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
