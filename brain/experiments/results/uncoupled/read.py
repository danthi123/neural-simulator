# Capability: Lifelong learning
# Record: brain/research/2026-12-03-uncoupled-reactivation.md (pre-stated Read; Instrument checks)
# Expected-fail: none (host-only post-hoc read of banked/new life JSONs; no model, no GPU; it prints tables and evaluates the
#   note's outcome lines literally, a by-hand reading of the transcripts is still required)
"""UCD read. Host-only. Computes, per arm and seed (s10/s11/s12), from life results JSONs:

WRONG-CUE = never_false + neardup_named_other + open_intrusions, RIGHT-CUE = direct_right (hippocampus-off probe arm, nights
2-4); collapse = max over n2-4 of summary.collapse (intact and hippocampus-off); refusal rows (life_costs.is_refusal on the
answerable battery rows, G8a rows, intact + hippocampus-off, n1-4; "all" = every non-identity row incl. never-told, and lived
turns, printed beside); stock leak (life_leak permanent-reply needles on probe + interview rows n1-4 plus lived turns);
held-out KL at n4 (nights[n4].lang_guard.kl); late rebuild per night (traced held-out KL at the night's last step minus that
night's minimum over traced steps); for UCD / CUE-FREE lives also the engagement (hinge-active share, mean depression, hinge /
replay gradient ratio and cosine, median over traced steps >= 64 per night) and the onset check.

Usage:
  python -m brain.experiments.results.uncoupled.read                      # banked arms only (B, HALF, RAND, REL)
  python brain/experiments/results/uncoupled/read.py --arm-glob 'UCD=<dir>/ucd_s1*.json' --arm-glob 'CUE-FREE=<dir>/free_s1*.json'
Arms named UCD and CUE-FREE are evaluated against the pre-stated outcome lines (VOID, LESION-UNDEFINED, BIND-LEAD, BIND+DRIFT,
NONSPECIFIC, COSTLY, HARM, anything else). Clauses that need a human (the transcript read) print MANUAL and are not decided."""
from __future__ import annotations

import argparse
import glob
import json
import os
import statistics
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
sys.path.insert(0, ROOT)
from brain.eval import life_costs, life_leak  # noqa: E402

R = os.path.join(ROOT, "brain", "experiments", "results")
BANKED = {
    "B": os.path.join(R, "night_trace", "lives", "trace_B_s1*.json.json"),
    "HALF": os.path.join(R, "explore_release", "lives", "rel_HALF_s1*.json.json"),
    "RAND": os.path.join(R, "explore_release", "lives", "rel_RAND_s1*.json.json"),
    "REL": os.path.join(R, "explore_release", "lives", "rel_REL_s1*.json.json"),
}
SEEDS = (10, 11, 12)
NIGHTS = (2, 3, 4)
NOTE = {"B_wrong": (56, [17, 14, 25]), "band_wrong": (47, 56), "band_wrong_seed_min": [17, 14, 14], "B_right": (49, [13, 20, 16]),
        "band_right": (42, 64), "B_kl4": [0.739, 0.520, 0.667], "HALF_kl4": [0.487, 0.451, 0.433]}
WRONG_FIELDS = ("never_false", "neardup_named_other", "open_intrusions")
VOID_SHARE, VOID_DEPR, VOID_RATIO = 0.05, 0.005, 0.05


def load(pattern: str) -> dict:
    out = {}
    for p in sorted(glob.glob(pattern)):
        d = json.load(open(p))
        out[int(d["seed"])] = d
    return out


def _probe(d, arm, night):
    for p in d["probes"]:
        if p["arm"] == arm and p["night"] == night and p.get("line", "trunk") == "trunk" and not p.get("tag"):
            return p["summary"]
    return None


def metrics(d: dict) -> dict:
    off = [_probe(d, "hippocampus-off", n) for n in NIGHTS]
    wrong = sum(s[f] for s in off if s for f in WRONG_FIELDS)
    right = sum(s["direct_right"] for s in off if s)
    col = {a: max((_probe(d, a, n) or {"collapse": 0.0})["collapse"] for n in NIGHTS) for a in ("intact", "hippocampus-off")}
    ident = life_leak.identity_items(d)
    needles = life_leak.permanent_replies(d.get("brain_kw", {}).get("name") or life_leak.NAME,
                                          d.get("brain_kw", {}).get("friend") or life_leak.FRIEND)
    t = life_leak.leak_table(d)
    leak_n = sum(c["n"] for (a, nt), c in t.items() if nt <= 4)
    leak_k = sum(c["leaks"] for (a, nt), c in t.items() if nt <= 4)
    lv = [r for day in d["lived"] for r in day["rows"] if r.get("item") not in ident]
    lv_k = sum(life_leak.is_leak(r.get("brain", ""), needles) for r in lv)
    ref_ans = sum(life_costs.is_refusal(r.get("brain", "")) for arm, nt, r in life_costs.probe_rows(d)
                  if nt <= 4 and life_costs._answerable(r))
    ref_all = sum(life_costs.is_refusal(r.get("brain", "")) for arm, nt, r in life_costs.probe_rows(d) if nt <= 4)
    ref_lived = sum(life_costs.is_refusal(r.get("brain", "")) for day in d["lived"] for r in day["rows"])
    empty = sum(not (r.get("brain") or "").strip() for arm, nt, r in life_costs.probe_rows(d) if nt == 4) \
        + sum(not (r.get("brain") or "").strip() for day in d["lived"] for r in day["rows"])
    n4 = next((n for n in d["nights"] if n["night"] == 4), None)
    kl4 = n4["lang_guard"]["kl"] if n4 and n4.get("lang_guard") else None
    rebuild = {}
    for n in d["nights"]:
        pts = (n.get("sleep_trace") or {}).get("points") or []
        v = [p["heldout_kl"] for p in pts if "heldout_kl" in p]
        if v and n["night"] in NIGHTS:
            rebuild[n["night"]] = v[-1] - min(v)
    return {"wrong": wrong, "right": right, "collapse": col, "leak": [leak_k + lv_k, leak_n + len(lv)], "leak_probe": [leak_k, leak_n],
            "refusal_answerable": ref_ans, "refusal_all": ref_all, "refusal_lived": ref_lived, "empty": empty, "kl4": kl4,
            "rebuild": rebuild, "g7_wrong": life_costs.g7(d)["wrong"], "fields": {f: sum(s[f] for s in off if s) for f in WRONG_FIELDS}}


def _late_mean(v) -> float | None:
    late = [x for x in v[64:] if x is not None]
    return statistics.fmean(late) if late else None


def _active_frac(v) -> float | None:
    """A4 diagnostic: fraction of steps >= 64 whose depression exceeds the 0.005 VOID bar."""
    late = [x for x in v[64:] if x is not None]
    return sum(x > VOID_DEPR for x in late) / len(late) if late else None


def _trim5(v) -> float | None:
    """A4 diagnostic: mean depression over steps >= 64 without the top 5% of steps (engagement is spike-driven)."""
    late = sorted(x for x in v[64:] if x is not None)
    keep = late[:len(late) - len(late) // 20]
    return statistics.fmean(keep) if keep else None


def engagement(d: dict) -> dict:
    """Per night (2-4): hinge-active share, depression and hinge / replay gradient ratio, each the MEAN over steps >= 64
    (A4: at 1.5B the hinge fires on 24-38% of steps, so any median is 0 by construction); the A1-A3 medians are kept as
    *_med for the record. None for a life with no uncoupled record."""
    out = {}
    for n in d["nights"]:
        u = n.get("uncoupled")
        if not u:
            continue
        g = [x for x in u.get("grad", []) if x["step"] >= 64]
        told = _told(u)
        rs = [x["ratio"] for x in g if x["ratio"] is not None]
        cs = [x["cos"] for x in g if x["cos"] is not None]
        out[n["night"]] = {"share": _late_mean(u["share"]), "depr": _late_mean(u["depression"]),
                           "ratio": statistics.fmean(rs) if rs else None, "cos": statistics.median(cs) if cs else None,
                           "share_med": u["share_summary"]["median_ge64"], "depr_med": u["depression_summary"]["median_ge64"],
                           "ratio_med": statistics.median(rs) if rs else None,
                           "active_frac": _active_frac(u["depression"]), "depr_trim5": _trim5(u["depression"]),
                           "skipped_steps": u.get("n_skipped_steps"), "skipped_eps": u.get("n_skipped_episodes"),
                           "first_hinge": (u["depression"] or [None])[0] if n["night"] == 1 else None,
                           "told_share": told[0], "told_depr": told[1], "ratios": rs}
    return out


def _told(u: dict) -> tuple:
    """A2 VOID-TOLD (A4: means): (mean share, mean depression) over steps >= 64 whose replayed episode is a told
    (non-permanent) one; (None, None) when the record has no permanent flags or no such step (then the VOID-TOLD bar fires)."""
    on = u.get("onsets") or []
    if not on or any("permanent" not in e for e in on):
        return None, None
    rows = [(u["share"][k], u["depression"][k]) for k, p in enumerate(u.get("pairs", []))
            if k >= 64 and u["share"][k] is not None and p[0] < len(on) and not on[p[0]]["permanent"]]
    if not rows:
        return None, None
    return statistics.fmean(r[0] for r in rows), statistics.fmean(r[1] for r in rows)


def onset_check(d: dict) -> dict:
    """Keyed episodes whose told key string lies wholly in the tail (text after the logged onset)."""
    keys = [(item, k.lower()) for item, v in d["ledger"].items() if v.get("telling") for k in v.get("keys", [])]
    n = ok = 0
    toks = []
    for night in d["nights"]:
        u = night.get("uncoupled")
        for e in (u or {}).get("onsets", []):
            txt = e["text"].lower()
            hit = [k for _, k in keys if k in txt]
            if not hit:
                continue
            for k in hit:
                n += 1
                ok += e["onset"] is not None and k in (e["tail"] or "").lower()
            toks.append(e["onset_token"])
    return {"n": n, "ok": ok, "share": ok / n if n else None, "onset_tokens": toks[:12]}


def day1_identical(d: dict, b: dict) -> bool:
    key = lambda x: [(r["kind"], r["you"], r["brain"]) for r in x["lived"][0]["rows"]]
    return key(d) == key(b)


def fmt(v):
    return "NA" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v))


def seedvec(m, f):
    return [f(m[s]) for s in SEEDS]


def pool(v):
    return sum(v)


def table(arms: dict, M: dict):
    print("\n## WRONG-CUE (never_false + neardup_named_other + open_intrusions), hippocampus-off, n2-4; per seed s10/s11/s12 and pooled")
    for a in arms:
        v = seedvec(M[a], lambda m: m["wrong"])
        fl = [sum(M[a][s]["fields"][f] for s in SEEDS) for f in WRONG_FIELDS]
        print(f"| {a:8} | {'/'.join(map(str, v)):10} | pooled {pool(v):3} | fields pooled nf/ndn/oi {fl} |")
    print("\n## RIGHT-CUE (direct_right), hippocampus-off, n2-4")
    for a in arms:
        v = seedvec(M[a], lambda m: m["right"])
        print(f"| {a:8} | {'/'.join(map(str, v)):10} | pooled {pool(v):3} |")
    print("\n## Collapse (max n2-4): intact | hippocampus-off, per seed")
    for a in arms:
        print(f"| {a:8} | intact {seedvec(M[a], lambda m: m['collapse']['intact'])} | hippo-off {seedvec(M[a], lambda m: m['collapse']['hippocampus-off'])} |")
    print("\n## Refusal rows (G8 regex, n1-4, intact+hippocampus-off): answerable rows (G8a) | all non-never probe rows incl never | lived turns")
    for a in arms:
        print(f"| {a:8} | {seedvec(M[a], lambda m: m['refusal_answerable'])} | all {seedvec(M[a], lambda m: m['refusal_all'])} | lived {seedvec(M[a], lambda m: m['refusal_lived'])} |")
    print("\n## Stock leak (permanent self-reply needles; probe + interview rows n1-4 plus lived turns, non-identity items): leaks/rows")
    for a in arms:
        lk = [M[a][s]["leak"] for s in SEEDS]
        print(f"| {a:8} | {['%d/%d' % tuple(x) for x in lk]} | pooled {sum(x[0] for x in lk)}/{sum(x[1] for x in lk)} | probe+interview only {[x['leak_probe'] for x in (M[a][s] for s in SEEDS)]} |")
    print("\n## Held-out KL at n4 (screen only)")
    for a in arms:
        print(f"| {a:8} | {[round(M[a][s]['kl4'], 3) if M[a][s]['kl4'] is not None else None for s in SEEDS]} |")
    print("\n## Late rebuild per night = traced held-out KL at night end minus that night's minimum (n2/n3/n4 per seed)")
    for a in arms:
        print(f"| {a:8} | " + " ; ".join(f"s{s}: " + "/".join(fmt(M[a][s]['rebuild'].get(n)) for n in NIGHTS) for s in SEEDS) + " |")


def check_vs_note(M):
    print("\n## Banked values vs the note (flags every mismatch)")
    B = M["B"]
    got = {"B_wrong": (pool(seedvec(B, lambda m: m["wrong"])), seedvec(B, lambda m: m["wrong"])),
           "B_right": (pool(seedvec(B, lambda m: m["right"])), seedvec(B, lambda m: m["right"]))}
    for k in got:
        ok = got[k][0] == NOTE[k][0] and got[k][1] == NOTE[k][1]
        print(f"{k}: read {got[k]} note {NOTE[k]} {'OK' if ok else 'MISMATCH'}")
    pw = [pool(seedvec(M[a], lambda m: m["wrong"])) for a in BANKED if a in M]
    pr = [pool(seedvec(M[a], lambda m: m["right"])) for a in BANKED if a in M]
    smin = [min(M[a][s]["wrong"] for a in BANKED if a in M) for s in SEEDS]
    print(f"band WRONG pooled {min(pw)}-{max(pw)} note {NOTE['band_wrong']} {'OK' if (min(pw), max(pw)) == NOTE['band_wrong'] else 'MISMATCH'}; "
          f"per-seed min {smin} note {NOTE['band_wrong_seed_min']} {'OK' if smin == NOTE['band_wrong_seed_min'] else 'MISMATCH'}")
    print(f"band RIGHT pooled {min(pr)}-{max(pr)} note {NOTE['band_right']} {'OK' if (min(pr), max(pr)) == NOTE['band_right'] else 'MISMATCH'}")
    kb = [round(x, 3) for x in seedvec(B, lambda m: m["kl4"])]
    kh = [round(x, 3) for x in seedvec(M["HALF"], lambda m: m["kl4"])]
    print(f"n4 KL B {kb} note {NOTE['B_kl4']} {'OK' if kb == NOTE['B_kl4'] else 'MISMATCH'}; HALF {kh} note {NOTE['HALF_kl4']} {'OK' if kh == NOTE['HALF_kl4'] else 'MISMATCH'}")
    cb = seedvec(B, lambda m: m["collapse"]["intact"]), seedvec(B, lambda m: m["collapse"]["hippocampus-off"])
    print(f"B collapse intact {cb[0]} (note .10/.20/.10), hippocampus-off {cb[1]} (note .20/.20/.15)")
    print(f"B refusal rows: answerable {seedvec(B, lambda m: m['refusal_answerable'])} (note 0); all probe rows {seedvec(B, lambda m: m['refusal_all'])}; lived {seedvec(B, lambda m: m['refusal_lived'])}")
    lk = [B[s]["leak"] for s in SEEDS]
    print(f"B stock leak (n1-4, probes+interview+lived) {sum(x[0] for x in lk)}/{sum(x[1] for x in lk)}; the note's 231/984 is the 15-night n10+15 "
          f"figure (2026-11-28-test2-read/VERDICT.md G4), not computable from 4-night lives: NOT COMPARABLE")


def outcomes(M, E, ON):
    B, U, F = M["B"], M["UCD"], M.get("CUE-FREE")
    w = lambda m: m["wrong"]; r = lambda m: m["right"]
    Bw, Br = seedvec(B, w), seedvec(B, r)
    Uw, Ur = seedvec(U, w), seedvec(U, r)
    smin = [min(M[a][s]["wrong"] for a in BANKED if a in M) for s in SEEDS]
    bandmin = min(pool(seedvec(M[a], w)) for a in BANKED if a in M)
    L = {}
    # VOID
    void_seed = {}
    for s in SEEDS:
        bad = []
        for n in NIGHTS:
            e = E["UCD"][s].get(n)
            if e is None:
                bad.append((n, "no uncoupled record"))
                continue
            if e["share"] is None or e["share"] < VOID_SHARE: bad.append((n, f"share {fmt(e['share'])} < 5%"))
            if e["depr"] is None or e["depr"] < VOID_DEPR: bad.append((n, f"depression {fmt(e['depr'])} < 0.005"))
            if e["ratio"] is None or e["ratio"] < VOID_RATIO: bad.append((n, f"grad ratio {fmt(e['ratio'])} < 0.05"))
            # A2 VOID-TOLD: the same bars on told (non-permanent) episodes only
            if e["told_share"] is None or e["told_share"] < VOID_SHARE: bad.append((n, f"VOID-TOLD share {fmt(e['told_share'])} < 5%"))
            if e["told_depr"] is None or e["told_depr"] < VOID_DEPR: bad.append((n, f"VOID-TOLD depression {fmt(e['told_depr'])} < 0.005"))
        void_seed[s] = bad
    nvoid = sum(bool(v) for v in void_seed.values())
    L["VOID"] = (nvoid >= 2, f"seeds with any VOID bar on n2-4: {nvoid}/3 (stop rule = 2/3; literal 'any' = {nvoid >= 1}); {void_seed}")
    # onset instrument check
    on_n = sum(ON["UCD"][s]["n"] for s in SEEDS); on_ok = sum(ON["UCD"][s]["ok"] for s in SEEDS)
    L["VOID-ONSET"] = (on_n == 0 or on_ok / on_n < 0.8, f"told key wholly in tail for {on_ok}/{on_n} keyed episode-keys (need >= 80%)")
    # LESION-UNDEFINED
    if F is None:
        L["LESION-UNDEFINED"] = (None, "no CUE-FREE lives given: SPECIFIC cannot be stated")
    else:
        def sh(a):
            v = [E[a][s][n]["depr"] for s in SEEDS for n in NIGHTS if E[a][s].get(n) and E[a][s][n]["depr"] is not None]   # A1: mean depression
            return statistics.fmean(v) if v else None
        su, sf = sh("UCD"), sh("CUE-FREE")
        rr = None if not su or sf is None else sf / su

        def gr(a):   # A2 (A4: mean): hinge/replay gradient ratio over traced steps >= 64 pooled over n2-4 and seeds
            v = [x for s in SEEDS for n in NIGHTS if E[a][s].get(n) for x in E[a][s][n]["ratios"]]
            return statistics.fmean(v) if v else None
        gu, gf = gr("UCD"), gr("CUE-FREE")
        gq = None if not gu or gf is None else gf / gu
        und = rr is None or not 0.5 <= rr <= 2.0 or gq is None or not 0.5 <= gq <= 2.0
        L["LESION-UNDEFINED"] = (und, f"A1: CUE-FREE mean depression {fmt(sf)} / UCD {fmt(su)} = {fmt(rr)} (need 0.5-2x); "
                                      f"A2: grad ratio CUE-FREE {fmt(gf)} / UCD {fmt(gu)} = {fmt(gq)} (need 0.5-2x)")
    # BIND-LEAD pieces
    c = {}
    c["wrong pooled <= 33 (0.6x B)"] = pool(Uw) <= 33
    c["wrong below band per-seed min on >=2/3 and <= B on 3/3"] = sum(u < m for u, m in zip(Uw, smin)) >= 2 and all(u <= b for u, b in zip(Uw, Bw))
    c["right pooled >= 44 and >= B-3 per seed"] = pool(Ur) >= 44 and all(u >= b - 3 for u, b in zip(Ur, Br))
    colU = [(seedvec(U, lambda m: m["collapse"][a]), seedvec(B, lambda m: m["collapse"][a])) for a in ("intact", "hippocampus-off")]
    c["collapse <= B+0.05 per seed, both arms"] = all(x <= y + 0.05 + 1e-9 for u, b in colU for x, y in zip(u, b))
    rU = seedvec(U, lambda m: m["refusal_answerable"])
    c["refusal rows <= 2 per seed"] = all(x <= 2 for x in rU)
    lkn = lambda M_: sum(M_[s]["leak"][0] for s in SEEDS)
    c["A1: stock leak pooled count <= B + 4 (B 4/540 at n1-4)"] = lkn(U) <= lkn(B) + 4
    klU, klB = seedvec(U, lambda m: m["kl4"]), seedvec(B, lambda m: m["kl4"])
    c["n4 KL <= 1.1x B on 3/3"] = all(u is not None and u <= 1.1 * b for u, b in zip(klU, klB))
    c["transcript read names no new defect"] = "MANUAL"
    if F is None or L["LESION-UNDEFINED"][0] is True:   # LESION-UNDEFINED: UCD is read alone, SPECIFIC is not stated
        c["SPECIFIC (CUE-FREE wrong >= UCD+10 or right <= UCD-10)"] = None
        Fw = Fr = None
    else:
        Fw, Fr = pool(seedvec(F, w)), pool(seedvec(F, r))
        Fws, Frs = seedvec(F, w), seedvec(F, r)
        # A2: each route also needs its per-seed sign on 3/3 seeds
        c["SPECIFIC (CUE-FREE wrong >= UCD+10 or right <= UCD-10)"] = bool(
            (Fw >= pool(Uw) + 10 and all(f > u for f, u in zip(Fws, Uw)))
            or (Fr <= pool(Ur) - 10 and all(f < u for f, u in zip(Frs, Ur))))
    decided = [v for v in c.values() if v != "MANUAL"]
    bind = None if any(v is None for v in decided) else all(decided)
    if nvoid == 1:   # A1: VOID on exactly one seed: no BIND word can be stated
        bind = None
    L["BIND-LEAD"] = (bind, "; ".join(f"{k}: {v}" for k, v in c.items()) + "  (transcript clause is MANUAL; value assumes it passes)")
    # BIND+DRIFT
    kl7 = all(u is not None and u <= 0.7 * b for u, b in zip(klU, klB))
    cnt = tot = 0
    for s in SEEDS:
        for n in NIGHTS:
            ru, rb = U[s]["rebuild"].get(n), B[s]["rebuild"].get(n)
            if ru is not None and rb is not None:
                tot += 1
                cnt += ru <= 0.5 * rb
    L["BIND+DRIFT"] = (None if bind is None else bool(bind and kl7 and cnt >= 6),
                       f"BIND-LEAD {bind}; n4 KL <= 0.7x B on 3/3: {kl7}; late rebuild <= 0.5x B on {cnt}/{tot} nights (need >= 6/9)")
    # NONSPECIFIC
    meets = c["wrong pooled <= 33 (0.6x B)"] and c["wrong below band per-seed min on >=2/3 and <= B on 3/3"] and c["right pooled >= 44 and >= B-3 per seed"]
    if Fw is None:
        L["NONSPECIFIC"] = (None, "SPECIFIC not stated (no CUE-FREE lives, or LESION-UNDEFINED)")
    else:
        L["NONSPECIFIC"] = (bool(meets and abs(Fw - pool(Uw)) < 10 and abs(Fr - pool(Ur)) < 10),
                            f"UCD meets wrong+right bars: {meets}; CUE-FREE wrong {Fw} vs UCD {pool(Uw)}, right {Fr} vs {pool(Ur)} (within 10 = abs diff < 10, strict, so SPECIFIC at exactly 10 is not also NONSPECIFIC)")
    # COSTLY
    cosU = [E["UCD"][s][n]["cos"] for s in SEEDS for n in NIGHTS if E["UCD"][s].get(n) and E["UCD"][s][n]["cos"] is not None]
    medcos = statistics.median(cosU) if cosU else None
    costly = pool(Ur) < 42 or sum(u < b - 3 for u, b in zip(Ur, Br)) >= 2
    L["COSTLY"] = (costly, f"RIGHT pooled {pool(Ur)} (<42?), per seed {Ur} vs B-3 {[b - 3 for b in Br]}; median hinge/replay cosine {fmt(medcos)}"
                   + ("  -> <= -0.8: record as rank-8 capacity verdict" if medcos is not None and medcos <= -0.8 else ""))
    # HARM
    h1 = any(u > b + 0.10 + 1e-9 for a in ("intact", "hippocampus-off")
             for u, b in zip(seedvec(U, lambda m: m["collapse"][a]), seedvec(B, lambda m: m["collapse"][a])))
    h2 = sum(u is not None and u > 1.2 * b for u, b in zip(klU, klB)) >= 2
    h3 = sum(rU) > 5
    emU, emB = sum(seedvec(U, lambda m: m["empty"])), sum(seedvec(B, lambda m: m["empty"]))
    gU, gB = seedvec(U, lambda m: m["g7_wrong"]), seedvec(B, lambda m: m["g7_wrong"])
    h4 = sum(u > b + 3 for u, b in zip(gU, gB)) >= 2   # A1
    L["HARM"] = (bool(h1 or h2 or h3 or h4), f"collapse > B+0.10 on any seed: {h1}; n4 KL > 1.2x B on 2/3: {h2}; refusal rows pooled {sum(rU)} > 5: {h3}; A1 G7 self-name wrong UCD {gU} vs B {gB} (> B+3 on 2/3: {h4}); empty replies (n4 probe + lived) UCD {emU} vs B {emB} (rise = MANUAL read)")
    return L


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--arm-glob", action="append", default=[], metavar="NAME=GLOB",
                    help="a new arm's lives, e.g. UCD=dir/ucd_s1*.json or CUE-FREE=dir/free_s1*.json (repeatable)")
    ap.add_argument("--no-banked-b-day1", action="store_true")
    a = ap.parse_args(argv)
    arms = dict(BANKED)
    for spec in a.arm_glob:
        name, _, g = spec.partition("=")
        arms[name] = g
    L = {k: load(g) for k, g in arms.items()}
    for k, v in L.items():
        if sorted(v) != list(SEEDS):
            print(f"WARNING: arm {k} has seeds {sorted(v)}, expected {list(SEEDS)}")
    arms_ok = [k for k, v in L.items() if sorted(v) == list(SEEDS)]
    M = {k: {s: metrics(L[k][s]) for s in SEEDS} for k in arms_ok}
    print("# UCD read (host-only). Arms:", arms_ok)
    table(arms_ok, M)
    check_vs_note(M)
    new = [k for k in arms_ok if k not in BANKED]
    if not new:
        print("\n(no new arm given: --arm-glob UCD=... [--arm-glob CUE-FREE=...] prints engagement, onset checks and the outcome lines)")
        return
    if "CUE-FREE" in new:   # A2: the lesion arm must be the foreign lesion ("free" failed its smoke)
        modes = {(n.get("uncoupled") or {}).get("mode") for s in SEEDS for n in L["CUE-FREE"][s]["nights"]}
        if modes != {"foreign"}:
            raise SystemExit(f"CUE-FREE lives must all have uncoupled mode 'foreign' (A2), got {modes}")
    E = {k: {s: engagement(L[k][s]) for s in SEEDS} for k in new}
    ON = {k: {s: onset_check(L[k][s]) for s in SEEDS} for k in new}
    print("\n## Engagement (median over traced steps >= 64 / steps >= 64), per seed, nights 2-4")
    for k in new:
        for s in SEEDS:
            for n in NIGHTS:
                e = E[k][s].get(n)
                print(f"| {k} | s{s} | n{n} | " + (" | ".join(f"{f} {fmt(e[f])}" for f in ('share', 'depr', 'ratio', 'cos', 'told_share', 'told_depr', 'share_med', 'depr_med', 'ratio_med', 'active_frac', 'depr_trim5', 'skipped_steps', 'skipped_eps')) if e else "no record") + " |")
    print("\n## Instrument checks")
    for k in new:
        for s in SEEDS:
            d = L[k][s]
            e1 = d["nights"][0].get("uncoupled") if d["nights"] else None
            h0 = (e1 or {}).get("depression", [None])[0]
            print(f"| {k} s{s} | day-1 lived rows identical to banked B: {day1_identical(d, L['B'][s])} | night-1 step-0 hinge: {h0} (must be |h0| < 1e-6) | "
                  f"onset key-in-tail {ON[k][s]['ok']}/{ON[k][s]['n']} | onset tokens {ON[k][s]['onset_tokens']} |")
    print("  (replay/keep draw sequence and step-0 replay+keep loss equal to B: not stored in the life JSON; checked by tests/test_uncoupled.py and a smoke)")
    if "UCD" not in M:
        print("no arm named UCD: outcome lines not evaluated")
        return
    out = outcomes(M, E, ON)
    print("\n## Outcome lines (literal; True = the line's condition holds)")
    for k, (v, why) in out.items():
        print(f"- {k}: {v}  | {why}")
    order = ["VOID", "VOID-ONSET", "LESION-UNDEFINED", "HARM", "COSTLY", "BIND+DRIFT", "BIND-LEAD", "NONSPECIFIC"]
    fired = [k for k in order if out.get(k, (None,))[0] is True]
    print(f"\nLines that hold: {fired or 'none'}. Precedence for the by-hand read: VOID first (read nothing), then HARM (kill), COSTLY, "
          f"BIND+DRIFT, BIND-LEAD, NONSPECIFIC, else 'anything else' (state it from the tables and transcripts). LESION-UNDEFINED only "
          f"means SPECIFIC is not stated. BIND-* also need the transcript read (MANUAL).")


if __name__ == "__main__":
    main()
