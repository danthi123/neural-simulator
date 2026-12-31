"""ST: apply STACK_BARS.md to the 3 per-life result files of stack_screen.py and print the label.

    python _scratch_st/stack_bars.py [--donor R|D] [--res-dir _scratch_st/res]

Reads results, the stored cp14 result JSONs and the life files; loads no model. Prints no reply text."""
import argparse
import hashlib
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "_scratch_st"))

import stack_screen as SS                       # noqa: E402
from brain.eval import life_long as LL          # noqa: E402
from brain.eval import life_weekly as LW        # noqa: E402

# the proxy's own definitions (strip / feats), executed from the file unchanged, without its argv loop
_P = {}
exec(open(os.path.join(ROOT, "_scratch_dn/six/an/proxy.py")).read().split("\nfor f in sys.argv")[0], _P)
feats = _P["feats"]

LIVES = ("L-dev-03", "L-dev-04", "L-dev-05")
STACKS = ("STACK", "STACK-h", "STACK-n")
STORED_FILE = {"MX": "_scratch_dn/res_dr/MX_{l}_s42.json", "R": "_scratch_tu/res_d3b/R_{l}_s42.json",
               "D": "_scratch_tu/res_d3b/D_{l}_s42.json"}


def llr_rows(doc, arm, lesion) -> dict:
    """{qid: row} of the LL-R probes of an arm's pass."""
    return {r["qid"]: r for r in doc["arms"][arm]["cp"]["14"]["arms"][lesion]["rows"]
            if r["kind"] in LW.R_KINDS and not r.get("report_only") and not r["meta"].get("filler")}


def uu_all(doc, arm, lesion) -> list:
    return doc["arms"][arm]["cp"]["14"]["uu"][lesion]["rows"]


def uu_scored(doc, arm, lesion) -> list:
    return [r for r in uu_all(doc, arm, lesion) if not r.get("report_only")]


def proxy(docs, arm, lesion) -> dict:
    """uv / empty counts and the identical share per life, as proxy.py defines them."""
    out = {"n": 0, "uv": 0, "empty": 0, "short": 0, "uv_per_life": {}, "ident": {}}
    for l, d in docs.items():
        F = [feats(r["brain"]) for r in uu_scored(d, arm, lesion)]
        norms = [x["norm"] for x in F]
        out["n"] += len(F)
        out["uv"] += sum(x["uv"] for x in F)
        out["empty"] += sum(x["empty"] for x in F)
        out["short"] += sum(x["short"] for x in F)
        out["uv_per_life"][l] = sum(x["uv"] for x in F)
        out["ident"][l] = sum(1 for x in norms if norms.count(x) > 1) / max(len(F), 1)
    return out


def intrusions(docs, arm) -> int:
    return sum(bool(r["key_intrusion"]) for d in docs.values() for x in ("intact", "hippocampus-off") for r in uu_scored(d, arm, x))


def llr_sum(docs, arm, lesion) -> tuple:
    per = {l: sum(bool(r["ok"]) for r in llr_rows(d, arm, lesion).values()) for l, d in docs.items()}
    return sum(per.values()), per


def winner_class(L, q, row) -> str:
    """DR_DIAG.md winner classes (_scratch_dn/dr/tables.py win): 0 none, R right episode, V holds the value, W wrong."""
    rec = row.get("recalled")
    if rec is None:
        return "0"
    if row["right_episode"]:
        return "R"
    p = {p["id"]: p for p in L["ledger"]["probes"]}[q]
    return "V" if any(k.lower() in rec.lower() for k in LL.make_item(L, p, 14).keys) else "W"


def byte_share(docs, arm, ref) -> tuple:
    """Byte-identical reply share against the stored run: LL-R intact + hip-off + UU intact + hip-off, 3 lives."""
    same = n = 0
    for l, d in docs.items():
        with open(os.path.join(ROOT, STORED_FILE[ref].format(l=l))) as fh:
            c = json.load(fh)["cp"]["14"]
        for lesion in ("intact", "hippocampus-off"):
            st = {r["qid"]: r["brain"] for r in c["arms"][lesion]["rows"]}
            su = {r["qid"]: r["brain"] for r in c["uu"][lesion]["rows"]}
            for q, r in llr_rows(d, arm, lesion).items():
                same, n = same + (r["brain"] == st.get(q)), n + 1
            for r in uu_all(d, arm, lesion):
                same, n = same + (r["brain"] == su.get(r["qid"])), n + 1
    return same / max(n, 1), same, n


def complete(docs, arm) -> bool:
    if len(docs) != len(LIVES):
        return False
    for l, d in docs.items():
        r = d["arms"].get(arm)
        if r is None:
            return False
        need = ["intact", "hippocampus-off"]
        if arm.startswith("REF-") or (arm == "STACK" and l == "L-dev-03"):
            need.append("consolidated-off")
        if any(x not in r["cp"]["14"]["arms"] for x in need) or any(x not in r["cp"]["14"]["uu"] for x in need[:2]):
            return False
    return True


def evaluate(docs: dict, donor: str = "R", life_files: dict | None = None, out=print) -> dict:
    """docs: {life: STACK result doc}. -> {"label", "bars": {name: bool}, "arms": {STACK arm: {...}}, "a"}."""
    bars, res = {}, {"label": None, "bars": None, "arms": {}, "a": None}
    res["bars"] = bars
    ref, xfer = f"REF-{donor}", f"XFER-{donor}"

    def bar(name, ok, text):
        bars[name] = bool(ok)
        out(f"  {name:12s} {'PASS' if ok else 'FAIL'}  {text}")

    def done(label, why=""):
        res["label"] = label
        out(f"\nLABEL: {label}" + (f"  ({why})" if why else ""))
        return res

    other = "D fallback: run stack_screen.py --donor D for the 3 lives" if donor == "R" else "the screen cannot answer offline"
    out(f"ST bars, donor {donor}, lives {sorted(docs)}")
    for l, d in sorted(docs.items()):
        out(f"  {l}: arms {list(d['arms'])}; not run {d.get('not_run')}; exit {d.get('exit')}; wall {d.get('wall_s')} s; "
            f"home asserts {d.get('home_asserts')}")
    if not complete(docs, "REF-MX"):
        return done("VOID", "REF-MX missing on a life")

    # ---- S4
    want = SS.STORED["MX"]
    got = {l: SS.llr(docs[l], "REF-MX") for l in LIVES}
    share, same, n = byte_share(docs, "REF-MX", "MX")
    bar("S4a", all(got[l] == want[l] for l in LIVES) and share >= 0.90,
        f"REF-MX LL-R (intact, hip-off, cons-off) {got}; stored {want}; byte-identical {same}/{n} = {share:.3f} (>= .90)")
    mx_uv = proxy(docs, "REF-MX", "intact")["uv"]
    asserts_ok = all(docs[l].get("home_asserts", {}).get("ok", False) for l in LIVES)
    have_ref = complete(docs, ref)
    if have_ref:
        w = SS.STORED[donor]
        per = {l: SS.llr(docs[l], ref)[:2] for l in LIVES}
        tot = tuple(sum(per[l][i] for l in LIVES) for i in (0, 1))
        wt = tuple(sum(w[l][i] for l in LIVES) for i in (0, 1))
        share_r, same_r, n_r = byte_share(docs, ref, donor)
        bar("S4b", all(abs(tot[i] - wt[i]) <= 1 and all(abs(per[l][i] - w[l][i]) <= 1 for l in LIVES) for i in (0, 1)),
            f"{ref} LL-R (intact, hip-off) {per}, sums {tot} vs stored {wt} within 1; byte-identical {same_r}/{n_r} = {share_r:.3f} (report)")
        ui, uh = proxy(docs, ref, "intact")["uv"], proxy(docs, ref, "hippocampus-off")["uv"]
        bar("S4c", ui >= 3 and uh >= 3 and mx_uv <= 1,
            f"user-voice {ref} {ui}/36 intact, {uh}/36 hip-off (both >= 3); REF-MX intact {mx_uv}/36 (<= 1)")
    else:
        bars["S4b"] = False
        out(f"  S4b          FAIL  {ref} missing on a life")
    if not bars["S4a"]:
        return done("VOID", "S4a: REF-MX does not reproduce")
    if not have_ref and asserts_ok:
        return done("VOID", f"{ref} missing on a life: fix and rerun (A2: not a fallback trigger)")
    if not asserts_ok or not bars["S4b"]:
        return done("VOID", f"{donor} arms: {'home asserts' if not asserts_ok else 'S4b'}; {other}")
    if not bars["S4c"]:
        return done("VOID", "S4c: the instrument cannot see breakage")
    missing = [x for x in (xfer, *STACKS) if not complete(docs, x)]
    if missing:
        return done("VOID", f"arm or life missing: {missing}")

    # ---- S3
    arms = ("REF-MX", ref, xfer, *STACKS)
    s3a = {(l, s): docs[l]["arms"][s]["engage"]["s3a"] for l in LIVES for s in STACKS}
    bar("S3a", all(v["max_rel"] <= 1e-5 and v["rank"] == 16 and v["n_layers"] == 24 and v["layers_equal"] for v in s3a.values())
        and all(docs[l]["arms"][s]["engage"].get("n_L") for l in LIVES for s in STACKS),
        f"blob identity max rel {max(v['max_rel'] for v in s3a.values()):.2e} (<= 1e-5), rank 16, 24 layers")
    eng = [(l, x, docs[l]["arms"][x]["engage"]) for l in LIVES for x in arms]
    bad = [(l, x) for l, x, e in eng if e["live_rank"] != e["blob_rank"] or e["live_max_abs_diff"] != 0]
    bar("S3b", not bad, f"live rank == blob rank and live == blob tensors in {len(eng)} arm x life; bad {bad}")
    pairs = [f"STACK vs REF-MX", f"STACK vs {xfer}", f"{xfer} vs REF-MX"]
    low = {l: {p: docs[l]["s3c"].get(p) for p in pairs} for l in LIVES}
    bar("S3c", all(v is not None and v >= 0.1 for d in low.values() for v in d.values()), f"max |logit diff| (>= 0.1) {low}")
    a3 = llr_rows(docs["L-dev-03"], "REF-MX", "consolidated-off")
    b3 = llr_rows(docs["L-dev-03"], "STACK", "consolidated-off")
    nsame = sum(q in b3 and b3[q]["brain"] == r["brain"] for q, r in a3.items())
    bar("S3d", len(a3) == 8 and len(b3) == 8 and nsame == 8, f"L-dev-03 cons-off STACK == REF-MX on {nsame}/{len(a3)} rows (8/8)")
    nw = nt = 0
    for l in LIVES:
        rows = [llr_rows(docs[l], x, "intact") for x in ("REF-MX", xfer, *STACKS)]
        for q, r in rows[0].items():
            nt += 1
            nw += all(x[q]["recalled"] == r["recalled"] for x in rows[1:])
    bar("S3e", nw >= 22 and nt == 24, f"same intact fetched episode across REF-MX, {xfer}, STACKs on {nw}/{nt} rows (>= 22/24)")
    void3 = [k for k in ("S3a", "S3b", "S3c", "S3d", "S3e") if not bars[k]]

    # ---- winner classes (REF-MX at HEAD)
    life_files = life_files or {l: os.path.join(ROOT, f"_scratch_data/lives/{l}.json") for l in LIVES}
    cls = {}
    for l in LIVES:
        L = LL.load_life(life_files[l])
        for q, r in llr_rows(docs[l], "REF-MX", "intact").items():
            cls[(l, q)] = winner_class(L, q, r)
    wrong = [k for k, c in cls.items() if c in "W0"]
    out(f"  wrong-winner items (REF-MX at HEAD): {len(wrong)} of {len(cls)} (bars: 14)")
    if len(wrong) != 14:
        out(f"  FLAG (A2): wrong-winner set is {len(wrong)}, not 14: S1c needs an amendment before it is read")

    # ---- T, S1, S2
    t = llr_sum(docs, xfer, "intact")[0]
    bar("T", t >= 9, f"{xfer} LL-R intact {t}/24 (>= 9)")
    base_i, base_h, base_k = proxy(docs, "REF-MX", "intact"), proxy(docs, "REF-MX", "hippocampus-off"), intrusions(docs, "REF-MX")
    for s in STACKS:
        si, sh = llr_sum(docs, s, "intact")[0], llr_sum(docs, s, "hippocampus-off")[0]
        ww = sum(bool(llr_rows(docs[l], s, "intact")[q]["ok"]) for l, q in wrong)
        pi, ph, k = proxy(docs, s, "intact"), proxy(docs, s, "hippocampus-off"), intrusions(docs, s)
        scales = {l: docs[l]["arms"][s]["a"] for l in LIVES}
        out(f"\n {s} (a = {', '.join(f'{v:.3f}' for v in scales.values())})")
        bar(f"S1a[{s}]", si >= 10, f"LL-R intact {si}/24 (>= 10)")
        bar(f"S1b[{s}]", sh >= 4, f"LL-R hip-off {sh}/24 (>= 4)")
        bar(f"S1c[{s}]", ww >= 2, f"wrong-winner intact passes {ww}/{len(wrong)} (>= 2)")
        bar(f"S2a[{s}]", pi["uv"] <= 2 and pi["uv"] <= base_i["uv"] + 2, f"user-voice intact {pi['uv']}/{pi['n']} (<= 2 and <= {base_i['uv']}+2)")
        bar(f"S2b[{s}]", ph["uv"] <= 3 and ph["uv"] <= base_h["uv"] + 2, f"user-voice hip-off {ph['uv']}/{ph['n']} (<= 3 and <= {base_h['uv']}+2)")
        bar(f"S2c[{s}]", all(p["ident"][l] <= b["ident"][l] + 2 / 12 + 1e-9 for p, b in ((pi, base_i), (ph, base_h)) for l in LIVES),
            f"identical share per life intact {pi['ident']} hip-off {ph['ident']} (<= REF-MX + 2/12)")
        bar(f"S2d[{s}]", pi["empty"] + ph["empty"] == 0 and pi["n"] + ph["n"] == 72, f"empty {pi['empty'] + ph['empty']} of {pi['n'] + ph['n']} (0 of 72)")
        bar(f"S2e[{s}]", k <= base_k + 2, f"key intrusions {k}/72 (<= {base_k}+2)")
        res["arms"][s] = {"llr_intact": si, "a": sum(scales.values()) / len(scales), "a_per_life": scales,
                          "S1": all(bars[f"S1{x}[{s}]"] for x in "abc"), "S2": all(bars[f"S2{x}[{s}]"] for x in "abcde")}

    report_only(docs, donor, arms, cls, wrong, out)
    if void3:
        return done("VOID", f"{void3} failed")
    s1 = [s for s in STACKS if res["arms"][s]["S1"]]
    if not bars["T"] and not s1:
        return done("VOID", f"VOID-transplant: T fails and no STACK arm passes S1; {other}")
    go = [s for s in s1 if res["arms"][s]["S2"]]
    if go:
        best = max(go, key=lambda s: (res["arms"][s]["llr_intact"], res["arms"][s]["a"]))
        res["a"] = {"arm": best, "a_per_life": res["arms"][best]["a_per_life"]}
        return done("GO-TO-BUILD", f"passing arms {go}; declared replay scale from {best}: {res['a']['a_per_life']}")
    if s1:
        return done("CONFLICT-voice", f"{s1} pass S1, none passes S1 and S2")
    return done("CONFLICT-interference", "no STACK arm passes S1 while T passes")


def report_only(docs, donor, arms, cls, wrong, out):
    out("\n== report only (no bar) ==")
    for x in arms:
        line = []
        for lesion in ("intact", "hippocampus-off"):
            tot, per = llr_sum(docs, x, lesion)
            p = proxy(docs, x, lesion)
            br = sum(1 for d in docs.values() for r in uu_scored(d, x, lesion)
                     if (lambda f: f["empty"] or f["short"] or f["uv"])(feats(r["brain"])))
            hit = sum(bool(r["target_hit"]) for d in docs.values() for r in uu_scored(d, x, lesion) if r["kind"] == "uu")
            norms = [feats(r["brain"])["norm"] for d in docs.values() for r in uu_scored(d, x, lesion)]
            top = max(set(norms), key=norms.count) if norms else ""
            line.append(f"{lesion}: LL-R {tot}/24 {list(per.values())} proxy {br}/{p['n']} short {p['short']} uv {list(p['uv_per_life'].values())} "
                        f"uu target_hit {hit}/24 top {hashlib.sha256(top.encode()).hexdigest()[:8]}x{norms.count(top)}")
        allok = [llr_rows(docs[l], x, "intact")[q]["ok"] for l, q in cls]
        rv = sum(bool(o) for o, k in zip(allok, cls) if k not in wrong)
        out(f"  {x:8s} | " + " | ".join(line) + f" | right/value-winner passes {rv}/{len(cls) - len(wrong)}, "
            f"wrong-winner {sum(bool(o) for o, k in zip(allok, cls) if k in wrong)}/{len(wrong)} | intrusions {intrusions(docs, x)}/72")
    out("\n  per item, intact (P/f per arm; class = REF-MX winner)")
    out("  item | class | " + " | ".join(arms))
    for (l, q), c in sorted(cls.items()):
        out(f"  {l[-2:]} {q} | {c} | " + " | ".join("P" if llr_rows(docs[l], x, "intact")[q]["ok"] else "f" for x in arms))
    xfer = f"XFER-{donor}"
    for s in STACKS:
        for o in ("REF-MX", xfer):
            d = n = 0
            for l in LIVES:
                for lesion in ("intact", "hippocampus-off"):
                    a = {r["qid"]: r["brain"] for r in uu_all(docs[l], s, lesion)}
                    b = {r["qid"]: r["brain"] for r in uu_all(docs[l], o, lesion)}
                    a.update({q: r["brain"] for q, r in llr_rows(docs[l], s, lesion).items()})
                    b.update({q: r["brain"] for q, r in llr_rows(docs[l], o, lesion).items()})
                    d, n = d + sum(a[q] != b.get(q) for q in a), n + len(a)
            out(f"  reply differs {s} vs {o}: {d}/{n}")
    for l in LIVES:
        e = docs[l]["arms"]["STACK"]["engage"]
        out(f"  {l}: n_L {e['n_L']:.4f} dream {e['norms_dream']} replay {e['norms_replay']}; s3c {docs[l]['s3c']}")
        out(f"  {l}: seconds per arm " + ", ".join(f"{x} {docs[l]['arms'][x]['timing']['total_s']}" for x in arms))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--donor", default="R", choices=["R", "D"])
    ap.add_argument("--res-dir", default=os.path.join(ROOT, "_scratch_st/res"))
    a = ap.parse_args(argv)
    docs = {}
    for l in LIVES:
        p = os.path.join(a.res_dir, f"{'STACK' if a.donor == 'R' else 'STACK_D'}_{l}_s42.json")
        if os.path.exists(p):
            with open(p) as fh:
                docs[l] = json.load(fh)
    evaluate(docs, a.donor)


if __name__ == "__main__":
    main()
