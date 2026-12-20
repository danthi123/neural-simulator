# Capability: Episodic recall
# Record: brain/research/2026-12-20-dg-separation-design.md (Design 1, Step 0a; record check there: dg-ca3-sparse-index, PREREQUISITES D.12)
# DG separation design, Design 1 Step 0a (brain/research/2026-12-20-dg-separation-design.md section 4): insert each
# frozen lure-bank pair alone into each of the 6 dev c6 stores (in-memory copies of the asm0b reads; trunks untouched),
# read the pair table (committed brain/assembly_tie.py) with and without the lure gate, apply G1/G2/G3.
# CPU, no model (rows from lure0a_rows.py / read_rows.py). -> _scratch_cf/dg/lure0a_result.json
import json, os, sys, random, hashlib, collections, statistics
sys.path.insert(0, os.getcwd())
import torch, torch.nn.functional as F
from brain import assembly_tie as A

B = "_scratch_cf/dg/lure_bank.json"
BH = hashlib.sha256(open(B, "rb").read()).hexdigest()
FROZEN = open("_scratch_cf/dg/lure_bank.sha256").read().split()[0]
bank = json.load(open(B))
K = json.load(open("_scratch_cf/dg/lure_consts.json"))
TAU, LAM, Z0 = K["TAU"], K["LAM"], K["Z0"]
assert Z0 == A.Z0
SEEDS = K["seeds"]
RL = torch.load("_scratch_cf/dg/rows_lure.pt")
RD = torch.load("_scratch_cf/dg/rows_dev.pt")
REP = {int(k): v for k, v in json.load(open("_scratch_cf/dg/lure_replies.json")).items()}
D = json.load(open("_scratch_cf/s0/asm0b_dev_reads.json"))


def lure(rows, a, b, upto=(None, None)):
    """frame-centre over every stored episode (mu cancels), drop the 'User' ':' rows, larger duplicated share.
    upto: (n_a, n_b) row limits, used ONLY by the post-hoc user-turn diagnostic (None = the frozen read)."""
    mE = torch.cat(rows).mean(0)
    Ka, Kb = (F.normalize(rows[i][:n] - mE, dim=1)[2:] for i, n in zip((a, b), upto))
    C = Ka @ Kb.T
    return max(float((C.max(1).values >= TAU).float().mean()), float((C.max(0).values >= TAU).float().mean()))


# one trunk per store: the ss{s} trunk (the ss1 trunk has the identical store)
stores, parity = {}, {}
for s in SEEDS:
    t = D["trunks"][f"_lw4_on_ss{s}_s{s}"]; t1 = D["trunks"][f"_lw4_on_ss1_s{s}"]
    assert [e["text"] for e in t["eps"]] == [e["text"] for e in t1["eps"]]
    rows = [RD[e["text"]].float() for e in t["eps"]]
    M = A.trace_matrix(rows, torch.zeros(rows[0].shape[1]))
    E = len(M)
    parity[s] = max(abs(M[i][k] - t["M"][i][k]) for i in range(E) for k in range(E) if i != k)
    stores[s] = t

recs = []
for s in SEEDS:
    t = stores[s]; eps = t["eps"]
    base_texts = [e["text"] for e in eps]; perm0 = [e["permanent"] for e in eps]; cr0 = [e["created"] for e in eps]
    lived_idx = [i for i in range(len(eps)) if not perm0[i]]
    for f in bank["families"]:
        for fr in ("same", "new"):
            rng = random.Random(f"{s}|{f['id']}|{fr}")
            # seeded order: the two tellings take two seeded slots among the lived sequence, first telling first
            n = len(lived_idx)
            pa, pb = sorted(rng.sample(range(n + 2), 2))
            for fmt in ("plain", "lived"):
                ta, tb = f["a"], f["b"][fr]
                if fmt == "lived":
                    ta = f"{ta}\n\nAssistant: {REP[s]['reply']}"; tb = f"{tb}\n\nAssistant: {REP[s]['reply']}"
                seq = [base_texts[i] for i in lived_idx]
                seq.insert(pa, ta); seq.insert(pb, tb)
                texts = [base_texts[i] for i in range(len(eps)) if perm0[i]] + seq
                perm = [True] * sum(perm0) + [False] * len(seq)
                rows = [(RL[x] if x in RL else RD[x]).float() for x in texts]
                M = A.trace_matrix(rows, torch.zeros(rows[0].shape[1]))
                tab, asm, nn = A.pair_table(M, perm)
                ia, ib = texts.index(ta), texts.index(tb)
                key = frozenset((ia, ib)); p = tab[key]
                L = lure(rows, ia, ib)
                isasm = key in asm
                # POST-HOC diagnostic (not in the doc, not gated): lived format, lure on the user-turn rows only (the
                # lived text's first rows equal the plain telling's rows, causal read; checked |d| < 1e-5)
                Lu = lure(rows, ia, ib, (RL[f["a"]].shape[0], RL[f["b"][fr]].shape[0])) if fmt == "lived" else None
                recs.append({"seed": s, "family": f["id"], "cls": f["class"], "frame": fr, "fmt": fmt, "pos": [pa, pb],
                             "z": round(p["z"], 3), "mnn": p["mnn"], "assembly": isasm, "lure": round(L, 4), "lure_user_turn_diag": None if Lu is None else round(Lu, 4),
                             "gated_link": bool(isasm and L < LAM), "blocked_by_lure": bool(isasm and L >= LAM),
                             "nn_a": texts[nn[ia]][:60], "nn_b": texts[nn[ib]][:60],
                             "n_assemblies_store": len(asm)})


def sel(**kw):
    return [r for r in recs if all(r[k] == v for k, v in kw.items())]


P = dict(fmt="plain")
sf_sib = sel(cls="sibling", frame="same", **P); nf_upd = sel(cls="update", frame="new", **P)
sf_upd = sel(cls="update", frame="same", **P); nf_sib = sel(cls="sibling", frame="new", **P)
a_sfs = [r for r in sf_sib if r["assembly"]]
g1_rate = sum(r["blocked_by_lure"] for r in a_sfs) / len(a_sfs) if a_sfs else None
fam_block = {}
for fid in sorted({r["family"] for r in sf_sib}):
    rr = [r for r in sf_sib if r["family"] == fid]
    fam_block[fid] = {"no_gated_link_seeds": sum(not r["gated_link"] for r in rr),
                      "assembly_seeds": sum(r["assembly"] for r in rr),
                      "lure_blocked_seeds": sum(r["lure"] >= LAM for r in rr), "lures": [r["lure"] for r in rr]}
g1_fam = all(v["no_gated_link_seeds"] >= K["G1_family_seeds"] for v in fam_block.values())
G1 = g1_rate is not None and g1_rate >= K["G1_rate"] and g1_fam
a_nfu = [r for r in nf_upd if r["assembly"]]
g2_rate = sum(not r["blocked_by_lure"] for r in a_nfu) / len(a_nfu) if a_nfu else None
G2 = g2_rate is not None and g2_rate >= K["G2_rate"]

# G3: the dev reads' existing d2 fires (committed assembly_tie.pair_table / fire), one trunk per store, gate applied
g3 = []
for s in SEEDS:
    t = stores[s]; perm = [e["permanent"] for e in t["eps"]]; cr = [e["created"] for e in t["eps"]]
    tab, asm, _ = A.pair_table(t["M"], perm)
    rows = [RD[e["text"]].float() for e in t["eps"]]
    for r in t["rows"]:
        abst = r["z"] < Z0
        s_ep = {k: r["s"][k] for k in range(len(r["s"]))}
        fi = A.fire(abst, r["near_idx"], perm, cr, s_ep, tab, asm)
        if fi["d2"]:
            a, b = r["near_idx"]
            L = lure(rows, a, b)
            lab = r["lab"] or {}
            g3.append({"seed": s, "q": r["q"], "wall": lab.get("wall"), "winner": fi["newest"], "src": lab.get("src"),
                       "lure": round(L, 4), "lure_user_turn_diag": None if Lu is None else round(Lu, 4), "kept": L < LAM, "G": [t["eps"][a]["text"], t["eps"][b]["text"]]})
G3 = len(g3) == K["G3_keep"] and all(x["kept"] for x in g3)

if G1 and G2:
    verdict = "GO"; nxt = K["verdicts"]["G1&G2"]
elif not G1:
    verdict = "STOP"; nxt = K["verdicts"]["not G1"]
else:
    verdict = "NARROWED"; nxt = K["verdicts"]["G1 & not G2"]


def dist(rr):
    v = [r["lure"] for r in rr]
    return {"n": len(v), "min": min(v), "median": statistics.median(v), "max": max(v),
            "assemblies": sum(r["assembly"] for r in rr), "lure>=LAM": sum(x >= LAM for x in v)}


report = {
    "same_frame_updates": {"assemblies": sum(r["assembly"] for r in sf_upd), "blocked_by_lure": sum(r["blocked_by_lure"] for r in sf_upd),
                           "lure_dist": dist(sf_upd)},
    "new_frame_siblings": {"assemblies": sum(r["assembly"] for r in nf_sib), "passed_gate": sum(r["gated_link"] for r in nf_sib),
                           "lure_dist": dist(nf_sib)},
    "lived_format": {f"{c}/{fr}": dist(sel(cls=c, frame=fr, fmt="lived")) for c in ("update", "sibling") for fr in ("same", "new")},
    "plain_format": {f"{c}/{fr}": dist(sel(cls=c, frame=fr, fmt="plain")) for c in ("update", "sibling") for fr in ("same", "new")},
    "lived_user_turn_only_POSTHOC_diag": {f"{c}/{fr}": {"lures": sorted({r["lure_user_turn_diag"] for r in sel(cls=c, frame=fr, fmt="lived")}),
        "assemblies": sum(r["assembly"] for r in sel(cls=c, frame=fr, fmt="lived")),
        "gated_links": sum(r["assembly"] and r["lure_user_turn_diag"] < LAM for r in sel(cls=c, frame=fr, fmt="lived"))}
        for c in ("update", "sibling") for fr in ("same", "new")},
    "lived_gate_effect": {f"{c}/{fr}": {"assemblies": sum(r["assembly"] for r in sel(cls=c, frame=fr, fmt="lived")),
                                        "gated_links": sum(r["gated_link"] for r in sel(cls=c, frame=fr, fmt="lived"))}
                          for c in ("update", "sibling") for fr in ("same", "new")},
}
res = {"doc": "brain/research/2026-12-20-dg-separation-design.md, Design 1 Step 0a", "bank_sha256": BH, "bank_frozen_sha256": FROZEN,
       "bank_frozen_line": open("_scratch_cf/dg/lure_bank.sha256").read().strip().splitlines()[1],
       "consts": {"TAU": TAU, "LAM": LAM, "Z0": Z0}, "trace_parity_max_abs_dM": parity,
       "replies_lived_format": REP,
       "G1": {"same_frame_sibling_assemblies": len(a_sfs), "of": len(sf_sib), "blocked_rate": g1_rate,
              "bar": K["G1_rate"], "per_family": fam_block, "family_bar_seeds": K["G1_family_seeds"], "pass": G1},
       "G2": {"new_frame_update_assemblies": len(a_nfu), "of": len(nf_upd), "kept_rate": g2_rate, "bar": K["G2_rate"],
              "per_family": {fid: {"assembly_seeds": sum(r["assembly"] for r in nf_upd if r["family"] == fid),
                                   "lures": [r["lure"] for r in nf_upd if r["family"] == fid],
                                   "z": [r["z"] for r in nf_upd if r["family"] == fid]}
                             for fid in sorted({r["family"] for r in nf_upd})}, "pass": G2},
       "G3": {"fires": g3, "n": len(g3), "kept": sum(x["kept"] for x in g3), "pass": G3},
       "report_only": report, "verdict": verdict, "next": nxt, "records": recs}
json.dump(res, open("_scratch_cf/dg/lure0a_result.json", "w"), indent=1)
print("bank sha ok:", BH == FROZEN, "| trace parity:", {k: f"{v:.1e}" for k, v in parity.items()})
print(f"G1 same-frame sibling assemblies {len(a_sfs)}/{len(sf_sib)}, blocked {g1_rate}, per family:",
      {k: (v['no_gated_link_seeds'], v['assembly_seeds'], v['lures']) for k, v in fam_block.items()}, "PASS" if G1 else "FAIL")
print(f"G2 new-frame update assemblies {len(a_nfu)}/{len(nf_upd)}, kept {g2_rate}", res["G2"]["per_family"], "PASS" if G2 else "FAIL")
print(f"G3 fires {len(g3)} kept {sum(x['kept'] for x in g3)}", [(x['seed'], x['q'], x['lure']) for x in g3], "PASS" if G3 else "FAIL")
print("report:", json.dumps(report, indent=1))
print("VERDICT", verdict, "->", nxt)
for r in recs:
    if r["fmt"] == "plain":
        print(f"{r['seed']:4d} {r['family']:20s} {r['frame']:4s} z={r['z']:6.2f} mnn={r['mnn']!s:5s} asm={r['assembly']!s:5s} lure={r['lure']:.2f} link={r['gated_link']}")
